"""Runs one agent definition: isolated context, its own tools, its own policy."""

import asyncio
import time
from collections.abc import Awaitable, Callable

from ai_agent_engineering.agents.definition import AgentDefinition, AgentResult, AgentTask
from ai_agent_engineering.agents.registry import AgentRegistry
from ai_agent_engineering.context import ContextManager
from ai_agent_engineering.domain import (
    AgentRequest,
    ExecutionContext,
    ExecutionLimits,
    ExecutionReport,
    Message,
)
from ai_agent_engineering.llm import LLMProvider
from ai_agent_engineering.memory import ConversationRunner, ConversationTurn, SessionStore
from ai_agent_engineering.metrics import Metrics
from ai_agent_engineering.runtime import (
    AgentRuntime,
    ApprovalHandler,
    ExecutionBudget,
    RetryPolicy,
    ToolPolicy,
)
from ai_agent_engineering.tracing import (
    EventSink,
    FanOutEventSink,
    LoggingEventSink,
    NullEventSink,
    StructuredLogger,
)

ProviderFactory = Callable[[AgentDefinition], LLMProvider]


def result_from_report(
    definition: AgentDefinition, report: ExecutionReport, correlation_id: str | None
) -> AgentResult:
    """Reduce a report to the public result: no transcript, tool results or provider state."""
    message = report.response.message
    return AgentResult(
        agent_id=definition.id,
        execution_id=report.execution_id,
        correlation_id=correlation_id,
        status=report.status,
        termination_reason=report.termination_reason,
        output=message.content if message is not None else None,
        error=report.response.error,
        usage=report.usage,
        stats=report.stats,
    )


class AgentExecutor:
    """Builds a fresh, isolated runtime for every invocation.

    Each invocation gets: a tool registry containing only the agent's allowed
    tools, a policy that allowlists exactly those tools, the agent's trusted
    system instructions, and its own message history. Nothing is shared between
    invocations except the stateless provider/tool objects. Approval of
    side-effecting tools comes only from the ``approval_handler`` given here by
    trusted code (default: deny all); a handoff never widens permissions.
    """

    def __init__(
        self,
        registry: AgentRegistry,
        provider_factory: ProviderFactory,
        *,
        approval_handler: ApprovalHandler | None = None,
        event_sink: EventSink | None = None,
        context_manager: ContextManager | None = None,
        retry_policy: RetryPolicy | None = None,
        logger: StructuredLogger | None = None,
        metrics: Metrics | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._registry = registry
        self._provider_factory = provider_factory
        self._approval_handler = approval_handler
        self._sink = event_sink or NullEventSink()
        self._context = context_manager
        self._retry = retry_policy
        self._logger = logger or StructuredLogger()
        self._metrics = metrics
        self._clock = clock
        self._sleep = sleep

    @property
    def registry(self) -> AgentRegistry:
        return self._registry

    def runtime_for(
        self, definition: AgentDefinition, *, context: dict[str, str] | None = None
    ) -> AgentRuntime:
        tools = self._registry.tools.restricted_to(definition.allowed_tools)
        policy = ToolPolicy(
            allowlist=definition.allowed_tools, approval_handler=self._approval_handler
        )
        sink = FanOutEventSink(
            self._sink,
            LoggingEventSink(self._logger, {"agent_id": definition.id, **(context or {})}),
        )
        return AgentRuntime(
            self._provider_factory(definition),
            tools,
            policy=policy,
            retry_policy=self._retry,
            event_sink=sink,
            context_manager=self._context,
            metrics=self._metrics,
            clock=self._clock,
            sleep=self._sleep,
        )

    async def run(
        self,
        agent_id: str,
        task: AgentTask,
        *,
        limits: ExecutionLimits | None = None,
        correlation_id: str | None = None,
        context: dict[str, str] | None = None,
        observer: Callable[[ExecutionBudget], None] | None = None,
    ) -> AgentResult:
        """Run one task without session memory. ``limits`` may only be set by trusted callers."""
        definition = self._registry.get(agent_id)
        tags = {**(context or {}), **({"correlation_id": correlation_id} if correlation_id else {})}
        runtime = self.runtime_for(definition, context=tags)
        request = AgentRequest(
            messages=(Message.system(definition.instructions), Message.user(task.task)),
            context=ExecutionContext(limits=limits or definition.limits),
        )
        report = await runtime.execute(request, observer=observer)
        return result_from_report(definition, report, correlation_id)

    async def run_in_session(
        self,
        agent_id: str,
        store: SessionStore,
        session_id: str,
        text: str,
        *,
        correlation_id: str | None = None,
    ) -> tuple[AgentResult, ConversationTurn]:
        """One conversational turn. Stored only if it succeeded; never retried on conflict."""
        definition = self._registry.get(agent_id)
        tags = {"correlation_id": correlation_id} if correlation_id else {}
        runner = ConversationRunner(
            self.runtime_for(definition, context=tags), store, system_prompt=definition.instructions
        )
        turn = await runner.send(session_id, text, limits=definition.limits)
        return result_from_report(definition, turn.report, correlation_id), turn
