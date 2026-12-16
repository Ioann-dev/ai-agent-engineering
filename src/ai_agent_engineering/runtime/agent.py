"""Agent runtime: orchestrates provider calls, tool execution and limits."""

import asyncio
import time
from collections.abc import Awaitable, Callable
from uuid import uuid4

from ai_agent_engineering.domain import (
    AgentRequest,
    AgentResponse,
    ErrorCode,
    ErrorInfo,
    ExecutionReport,
    ExecutionStats,
    Message,
    TerminationReason,
    ToolCall,
    ToolResult,
)
from ai_agent_engineering.exceptions import ProviderError, ProviderTimeoutError
from ai_agent_engineering.llm import LLMProvider, LLMRequest, LLMResponse
from ai_agent_engineering.runtime.abort import ExecutionAborted
from ai_agent_engineering.runtime.budget import ExecutionBudget
from ai_agent_engineering.runtime.policy import ToolPolicy
from ai_agent_engineering.runtime.retry import RetryPolicy
from ai_agent_engineering.runtime.state import ExecutionState
from ai_agent_engineering.runtime.tool_executor import ToolExecutor
from ai_agent_engineering.runtime.tracer import ExecutionTracer
from ai_agent_engineering.tools import ToolRegistry
from ai_agent_engineering.tracing import EventSink, EventType, NullEventSink

_PROVIDER_FAILED = "The LLM provider failed to produce a response."
_PROVIDER_TIMED_OUT = "The LLM provider did not respond in time."


class AgentRuntime:
    """Runs agent requests to completion against an injected provider and tool registry.

    The runtime keeps no per-execution state: each ``execute`` call builds its
    own state, budget and tracer, so concurrent executions cannot interact.
    It satisfies the ``Agent`` protocol through ``run``.

    Cancellation: ``asyncio.CancelledError`` is recorded (state and trace) and
    re-raised. Cancellation is cooperative; it cannot stop blocking or
    cancellation-resistant code inside a provider or tool.
    """

    def __init__(
        self,
        provider: LLMProvider,
        tools: ToolRegistry,
        *,
        policy: ToolPolicy | None = None,
        retry_policy: RetryPolicy | None = None,
        event_sink: EventSink | None = None,
        tool_executor: ToolExecutor | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._provider = provider
        self._tools = tools
        self._executor = tool_executor or ToolExecutor(tools, policy)
        self._retry = retry_policy or RetryPolicy()
        self._sink = event_sink or NullEventSink()
        self._clock = clock
        self._sleep = sleep

    async def run(self, request: AgentRequest) -> AgentResponse:
        return (await self.execute(request)).response

    async def execute(self, request: AgentRequest) -> ExecutionReport:
        limits = request.context.limits
        budget = ExecutionBudget(limits, clock=self._clock)
        execution_id = uuid4().hex
        state = ExecutionState(execution_id, request.context.request_id, request.messages)
        tracer = ExecutionTracer(self._sink, execution_id, budget)
        tracer.emit(
            EventType.EXECUTION_STARTED,
            request_id=request.context.request_id,
            message_count=len(request.messages),
            tool_count=len(self._tools),
        )
        state.start()
        error: ErrorInfo | None = None
        try:
            await self._drive(state, budget, tracer)
            state.finish(TerminationReason.FINAL_RESPONSE)
        except ExecutionAborted as aborted:
            state.finish(aborted.reason)
            error = aborted.error
        except asyncio.CancelledError:
            state.finish(TerminationReason.CANCELLED)
            self._emit_finished(tracer, state)
            raise
        except Exception:
            state.finish(TerminationReason.INTERNAL_ERROR)
            error = ErrorInfo(code=ErrorCode.INTERNAL, message="The execution failed internally.")
        self._emit_finished(tracer, state)
        return self._build_report(state, budget, error)

    async def _drive(
        self, state: ExecutionState, budget: ExecutionBudget, tracer: ExecutionTracer
    ) -> None:
        while True:
            budget.start_step()
            response = await self._complete(state, budget, tracer)
            message = response.message
            state.append_message(message)
            if not message.tool_calls:
                return
            await self._run_tool_calls(message.tool_calls, state, budget, tracer)

    async def _complete(
        self, state: ExecutionState, budget: ExecutionBudget, tracer: ExecutionTracer
    ) -> LLMResponse:
        limits = budget.limits
        retries = 0
        while True:
            budget.start_provider_request()
            timeout = budget.timeout_for(limits.provider_timeout_seconds)
            request = LLMRequest(
                messages=state.messages,
                tools=self._tools.definitions(),
                timeout_seconds=max(timeout.seconds, 1e-6),
            )
            tracer.emit(
                EventType.PROVIDER_REQUESTED,
                attempt=retries + 1,
                message_count=len(request.messages),
            )
            failure = await self._attempt(request, timeout.seconds, timeout.is_deadline, budget)
            if isinstance(failure, LLMResponse):
                budget.record_usage(failure.usage)
                tracer.emit(
                    EventType.PROVIDER_RESPONDED,
                    tool_call_count=len(failure.message.tool_calls),
                    prompt_tokens=failure.usage.prompt_tokens,
                    completion_tokens=failure.usage.completion_tokens,
                )
                return failure
            tracer.emit(
                EventType.PROVIDER_FAILED,
                error_code=failure.code.value,
                retryable=failure.retryable,
            )
            if not failure.retryable or retries >= limits.max_provider_retries:
                raise ExecutionAborted(
                    TerminationReason.PROVIDER_FAILURE,
                    failure.code,
                    _PROVIDER_TIMED_OUT
                    if isinstance(failure, ProviderTimeoutError)
                    else _PROVIDER_FAILED,
                    retryable=failure.retryable,
                    details={"attempts": str(retries + 1)},
                )
            retries += 1
            budget.record_retry()
            delay = self._retry.delay_for(retries)
            tracer.emit(EventType.RETRY_SCHEDULED, retry=retries, delay_seconds=delay)
            if delay >= budget.remaining_time():
                raise budget.deadline_exceeded()
            await self._sleep(delay)

    async def _attempt(
        self, request: LLMRequest, seconds: float, is_deadline: bool, budget: ExecutionBudget
    ) -> LLMResponse | ProviderError:
        """One provider call. Returns the response, or the failure to act on."""
        try:
            async with asyncio.timeout(seconds) as scope:
                return await self._provider.complete(request)
        except TimeoutError:
            if scope.expired() and is_deadline:
                raise budget.deadline_exceeded() from None
            return ProviderTimeoutError(_PROVIDER_TIMED_OUT)
        except ProviderError as exc:
            return exc
        except Exception:
            raise ExecutionAborted(
                TerminationReason.PROVIDER_FAILURE, ErrorCode.PROVIDER, _PROVIDER_FAILED
            ) from None

    async def _run_tool_calls(
        self,
        calls: tuple[ToolCall, ...],
        state: ExecutionState,
        budget: ExecutionBudget,
        tracer: ExecutionTracer,
    ) -> None:
        if not state.claim_tool_call_ids(call.id for call in calls):
            raise ExecutionAborted(
                TerminationReason.INVALID_PROVIDER_RESPONSE,
                ErrorCode.DUPLICATE_TOOL_CALL,
                "The provider reused a tool call identifier.",
            )
        for call in calls:  # deterministic: the order the model produced
            budget.start_tool_call()
            result = await self._executor.execute(call, budget=budget, tracer=tracer)
            state.record_tool_result(result, _tool_message(result))

    def _emit_finished(self, tracer: ExecutionTracer, state: ExecutionState) -> None:
        reason = state.termination_reason
        tracer.emit(
            EventType.EXECUTION_FINISHED,
            status=state.status.value,
            reason=reason.value if reason else "",
        )

    def _build_report(
        self, state: ExecutionState, budget: ExecutionBudget, error: ErrorInfo | None
    ) -> ExecutionReport:
        reason = state.require_reason()
        transcript = state.messages
        results = state.tool_results
        failed = sum(1 for r in results if r.is_error)
        response = AgentResponse(
            request_id=state.request_id,
            status=state.status,
            message=transcript[-1] if error is None else None,
            usage=budget.usage,
            error=error,
        )
        stats = ExecutionStats(
            steps=budget.steps,
            provider_requests=budget.provider_requests,
            provider_retries=budget.provider_retries,
            tool_calls_attempted=budget.tool_calls,
            tool_calls_succeeded=len(results) - failed,
            tool_calls_failed=failed,
            tool_calls_denied=int(reason is TerminationReason.POLICY_DENIED),
            elapsed_seconds=budget.elapsed(),
        )
        return ExecutionReport(
            execution_id=state.execution_id,
            request_id=state.request_id,
            status=state.status,
            termination_reason=reason,
            response=response,
            stats=stats,
            usage=budget.usage,
            transcript=transcript,
            tool_results=results,
        )


def _tool_message(result: ToolResult) -> Message:
    content = result.model_dump_json(include={"output", "error"}, exclude_none=True)
    return Message.tool(result.call_id, content)
