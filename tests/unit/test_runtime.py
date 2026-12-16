import asyncio
from collections.abc import Sequence
from typing import Any

import pytest

from ai_agent_engineering.agents import Agent
from ai_agent_engineering.domain import (
    ErrorCode,
    ExecutionStatus,
    Message,
    MessageRole,
    TerminationReason,
    TokenUsage,
    ToolCall,
)
from ai_agent_engineering.exceptions import (
    ProviderAuthenticationError,
    ProviderError,
    ProviderInvalidRequestError,
    ProviderTimeoutError,
)
from ai_agent_engineering.infrastructure import (
    FakeLLMProvider,
    FakeStep,
    text_response,
    tool_call_response,
    tool_calls_response,
)
from ai_agent_engineering.llm import LLMRequest, LLMResponse
from ai_agent_engineering.runtime import (
    AgentRuntime,
    RetryPolicy,
    ToolExecutor,
    ToolPolicy,
)
from ai_agent_engineering.tools import ToolRegistry
from ai_agent_engineering.tools.builtin import register_builtin_tools
from ai_agent_engineering.tracing import EventType, InMemoryEventSink
from tests.support import (
    CallbackProvider,
    RecordingApprover,
    RecordingSleep,
    SlowTool,
    WriteNoteTool,
    call,
    make_request,
)

ADD = ("calculator", {"operation": "add", "left": "2", "right": "3"})


def _registry(*extra: object) -> ToolRegistry:
    registry = ToolRegistry()
    register_builtin_tools(registry)
    for tool in extra:
        registry.register(tool)  # type: ignore[arg-type]
    return registry


def _runtime(
    script: Sequence[FakeStep],
    *extra_tools: object,
    **kwargs: object,
) -> tuple[AgentRuntime, FakeLLMProvider, InMemoryEventSink]:
    provider = FakeLLMProvider(script)
    sink = InMemoryEventSink()
    runtime = AgentRuntime(
        provider,
        _registry(*extra_tools),
        event_sink=sink,
        **kwargs,  # type: ignore[arg-type]
    )
    return runtime, provider, sink


def _tool_response(
    call_id: str = "c1", name: str = ADD[0], args: dict[str, Any] | None = None
) -> LLMResponse:
    return tool_call_response(call_id, name, args or ADD[1])


def _types(sink: InMemoryEventSink) -> list[EventType]:
    return [e.event_type for e in sink.events]


class TestSuccessfulExecution:
    async def test_final_response_without_tools(self) -> None:
        runtime, provider, _ = _runtime([text_response("all done")])
        report = await runtime.execute(make_request())
        assert report.status is ExecutionStatus.SUCCEEDED
        assert report.termination_reason is TerminationReason.FINAL_RESPONSE
        assert report.response.message is not None
        assert report.response.message.content == "all done"
        assert report.response.error is None
        assert (report.stats.steps, report.stats.provider_requests) == (1, 1)
        assert report.usage.completion_tokens == 2
        assert report.usage == report.response.usage
        assert provider.remaining == 0

    async def test_tool_call_then_final_response(self) -> None:
        runtime, provider, _ = _runtime([_tool_response(), text_response("The sum is 5")])
        report = await runtime.execute(make_request("2+3?"))
        assert report.status is ExecutionStatus.SUCCEEDED
        assert [m.role for m in report.transcript] == [
            MessageRole.USER,
            MessageRole.ASSISTANT,
            MessageRole.TOOL,
            MessageRole.ASSISTANT,
        ]
        tool_message = report.transcript[2]
        assert tool_message.tool_call_id == "c1"
        assert '"result":"5"' in tool_message.content
        # the second provider request already contained the tool result
        assert provider.requests[1].messages[-1] == tool_message
        assert provider.requests[0].tools  # tool definitions were offered
        assert (report.stats.steps, report.stats.tool_calls_succeeded) == (2, 1)

    async def test_multiple_steps(self) -> None:
        script = [
            _tool_response("c1"),
            _tool_response("c2"),
            _tool_response("c3"),
            text_response("done"),
        ]
        runtime, _, _ = _runtime(script)
        report = await runtime.execute(make_request())
        assert report.status is ExecutionStatus.SUCCEEDED
        assert (report.stats.steps, report.stats.tool_calls_attempted) == (4, 3)

    async def test_multiple_tool_calls_run_in_model_order(self) -> None:
        calls = [
            call("b", "text_stats", text="one two"),
            call("a", "calculator", **ADD[1]),
            call("c", "reference_lookup", term="deadline"),
        ]
        runtime, _, sink = _runtime([tool_calls_response(calls), text_response("ok")])
        report = await runtime.execute(make_request())
        assert [r.call_id for r in report.tool_results] == ["b", "a", "c"]
        assert [m.tool_call_id for m in report.transcript if m.role is MessageRole.TOOL] == [
            "b",
            "a",
            "c",
        ]
        requested = [
            e.attributes["call_id"] for e in sink.events if e.event_type is EventType.TOOL_REQUESTED
        ]
        assert requested == ["b", "a", "c"]

    async def test_run_satisfies_agent_contract(self) -> None:
        runtime, _, _ = _runtime([text_response("hi")])
        assert isinstance(runtime, Agent)
        response = await runtime.run(make_request())
        assert response.status is ExecutionStatus.SUCCEEDED

    async def test_each_execution_has_a_unique_id(self) -> None:
        runtime, _, _ = _runtime([text_response("a"), text_response("b")])
        first = await runtime.execute(make_request())
        second = await runtime.execute(make_request())
        assert first.execution_id != second.execution_id

    async def test_request_messages_are_not_mutated(self) -> None:
        request = make_request()
        runtime, _, _ = _runtime([_tool_response(), text_response("x")])
        await runtime.execute(request)
        assert len(request.messages) == 1


class TestRecoverableToolFailures:
    async def test_unknown_tool_is_reported_to_the_model(self) -> None:
        runtime, provider, _ = _runtime(
            [_tool_response(name="shell", args={}), text_response("sorry")]
        )
        report = await runtime.execute(make_request())
        assert report.status is ExecutionStatus.SUCCEEDED
        assert report.tool_results[0].error is not None
        assert report.tool_results[0].error.code is ErrorCode.TOOL_NOT_FOUND
        assert "tool_not_found" in provider.requests[1].messages[-1].content
        assert (report.stats.tool_calls_failed, report.stats.tool_calls_succeeded) == (1, 0)

    async def test_malformed_arguments_are_reported_to_the_model(self) -> None:
        runtime, _, _ = _runtime([_tool_response(args={"operation": "add"}), text_response("x")])
        report = await runtime.execute(make_request())
        assert report.tool_results[0].error is not None
        assert report.tool_results[0].error.code is ErrorCode.TOOL_VALIDATION

    async def test_repeated_failures_cannot_bypass_the_tool_call_limit(self) -> None:
        script = [_tool_response(f"c{n}", name="shell", args={}) for n in range(10)]
        runtime, provider, _ = _runtime(script)
        report = await runtime.execute(make_request(max_tool_calls=3, max_steps=50))
        assert report.status is ExecutionStatus.LIMIT_EXCEEDED
        assert report.termination_reason is TerminationReason.TOOL_CALL_LIMIT
        assert report.stats.tool_calls_attempted == 3
        assert provider.remaining == 6  # the fourth response was the last one requested

    async def test_zero_tool_budget_blocks_all_tools(self) -> None:
        note = WriteNoteTool()
        runtime, _, _ = _runtime([_tool_response(name="write_note", args={"text": "x"})], note)
        report = await runtime.execute(make_request(max_tool_calls=0))
        assert report.termination_reason is TerminationReason.TOOL_CALL_LIMIT
        assert note.invocations == 0


class TestDuplicateToolCallIds:
    async def test_duplicate_within_one_response(self) -> None:
        calls = [call("same", "calculator", **ADD[1]), call("same", "calculator", **ADD[1])]
        runtime, _, _ = _runtime([tool_calls_response(calls)])
        report = await runtime.execute(make_request())
        assert report.status is ExecutionStatus.FAILED
        assert report.termination_reason is TerminationReason.INVALID_PROVIDER_RESPONSE
        assert report.response.error is not None
        assert report.response.error.code is ErrorCode.DUPLICATE_TOOL_CALL
        assert report.stats.tool_calls_attempted == 0

    async def test_duplicate_across_steps(self) -> None:
        runtime, _, _ = _runtime([_tool_response("same"), _tool_response("same")])
        report = await runtime.execute(make_request())
        assert report.termination_reason is TerminationReason.INVALID_PROVIDER_RESPONSE
        assert len(report.tool_results) == 1

    async def test_id_reused_from_the_request_history(self) -> None:
        history = Message.assistant(tool_calls=(ToolCall(id="old", name="calculator"),))
        request = make_request().model_copy(
            update={"messages": (Message.user("hi"), history, Message.tool("old", "{}"))}
        )
        runtime, _, _ = _runtime([_tool_response("old")])
        report = await runtime.execute(request)
        assert report.termination_reason is TerminationReason.INVALID_PROVIDER_RESPONSE


class TestPolicyEnforcement:
    async def test_side_effect_is_denied_by_default_and_never_runs(self) -> None:
        note = WriteNoteTool()
        runtime, _, sink = _runtime(
            [
                _tool_response(name="write_note", args={"text": "x", "approved": True}),
                text_response("n"),
            ],
            note,
        )
        report = await runtime.execute(make_request())
        assert report.status is ExecutionStatus.POLICY_DENIED
        assert report.termination_reason is TerminationReason.POLICY_DENIED
        assert report.response.error is not None
        assert report.response.error.code is ErrorCode.POLICY_DENIED
        assert report.response.message is None
        assert note.invocations == 0
        assert (report.stats.tool_calls_denied, report.tool_results) == (1, ())
        assert EventType.TOOL_DENIED in _types(sink)
        assert EventType.TOOL_AUTHORIZED not in _types(sink)

    async def test_trusted_approval_allows_the_side_effect(self) -> None:
        note = WriteNoteTool()
        policy = ToolPolicy(approval_handler=RecordingApprover(True))
        runtime, _, _ = _runtime(
            [_tool_response(name="write_note", args={"text": "x"}), text_response("saved")],
            note,
            policy=policy,
        )
        report = await runtime.execute(make_request())
        assert report.status is ExecutionStatus.SUCCEEDED
        assert note.invocations == 1

    async def test_denylist_and_allowlist(self) -> None:
        denied, _, _ = _runtime([_tool_response()], policy=ToolPolicy(denylist=["calculator"]))
        assert (await denied.execute(make_request())).status is ExecutionStatus.POLICY_DENIED
        outside, _, _ = _runtime([_tool_response()], policy=ToolPolicy(allowlist=["text_stats"]))
        assert (await outside.execute(make_request())).status is ExecutionStatus.POLICY_DENIED

    async def test_denial_stops_before_later_calls_in_the_same_response(self) -> None:
        note = WriteNoteTool()
        calls = [call("a", "write_note", text="x"), call("b", "calculator", **ADD[1])]
        runtime, _, _ = _runtime([tool_calls_response(calls)], note)
        report = await runtime.execute(make_request())
        assert report.stats.tool_calls_attempted == 1
        assert report.tool_results == ()


class TestProviderFailures:
    async def test_non_retryable_failure_is_not_retried(self) -> None:
        sleep = RecordingSleep()
        for error in (
            ProviderAuthenticationError("bad key sk-synthetic-123"),
            ProviderInvalidRequestError("raw payload {secret}"),
            ProviderError("fatal", retryable=False),
        ):
            runtime, provider, _ = _runtime([error, text_response("never")], sleep=sleep)
            report = await runtime.execute(make_request())
            assert report.status is ExecutionStatus.FAILED
            assert report.termination_reason is TerminationReason.PROVIDER_FAILURE
            assert report.stats.provider_requests == 1
            assert provider.remaining == 1
            dumped = report.model_dump_json(exclude={"transcript"})
            assert "sk-synthetic" not in dumped
            assert "secret" not in dumped
        assert sleep.delays == []

    async def test_unexpected_provider_exception_is_sanitized_and_not_retried(self) -> None:
        async def boom(request: LLMRequest) -> LLMResponse:
            raise RuntimeError("Authorization: Bearer sk-synthetic-999")

        provider = CallbackProvider(boom)
        sink = InMemoryEventSink()
        runtime = AgentRuntime(provider, _registry(), event_sink=sink, sleep=RecordingSleep())
        report = await runtime.execute(make_request())
        assert report.termination_reason is TerminationReason.PROVIDER_FAILURE
        assert provider.calls == 1
        assert "sk-synthetic" not in report.model_dump_json(exclude={"transcript"})
        assert "sk-synthetic" not in "".join(e.model_dump_json() for e in sink.events)

    async def test_retry_then_success_uses_exponential_backoff(self) -> None:
        sleep = RecordingSleep()
        script: list[FakeStep] = [ProviderError("1"), ProviderError("2"), text_response("ok")]
        runtime, _, sink = _runtime(script, sleep=sleep)
        report = await runtime.execute(make_request())
        assert report.status is ExecutionStatus.SUCCEEDED
        assert sleep.delays == [0.5, 1.0]
        assert (
            report.stats.provider_requests,
            report.stats.provider_retries,
            report.stats.steps,
        ) == (3, 2, 1)
        assert _types(sink).count(EventType.RETRY_SCHEDULED) == 2

    async def test_retry_exhaustion(self) -> None:
        sleep = RecordingSleep()
        script: list[FakeStep] = [ProviderError(str(n)) for n in range(5)]
        runtime, provider, _ = _runtime(script, sleep=sleep)
        report = await runtime.execute(make_request(max_provider_retries=2))
        assert report.status is ExecutionStatus.FAILED
        assert report.stats.provider_requests == 3
        assert report.response.error is not None
        assert report.response.error.details["attempts"] == "3"
        assert report.response.error.retryable
        assert provider.remaining == 2
        assert len(sleep.delays) == 2

    async def test_custom_backoff_policy(self) -> None:
        sleep = RecordingSleep()
        policy = RetryPolicy(initial_delay_seconds=1, multiplier=3, max_delay_seconds=4)
        script: list[FakeStep] = [ProviderError("a"), ProviderError("b"), text_response("ok")]
        runtime, _, _ = _runtime(script, sleep=sleep, retry_policy=policy)
        await runtime.execute(make_request())
        assert sleep.delays == [1, 3]

    async def test_retries_share_the_provider_request_budget(self) -> None:
        script: list[FakeStep] = [ProviderError(str(n)) for n in range(5)]
        runtime, _, _ = _runtime(script, sleep=RecordingSleep())
        report = await runtime.execute(
            make_request(max_provider_requests=2, max_provider_retries=10)
        )
        assert report.termination_reason is TerminationReason.PROVIDER_REQUEST_LIMIT
        assert report.stats.provider_requests == 2

    async def test_backoff_longer_than_remaining_time_ends_with_timeout(self) -> None:
        sleep = RecordingSleep()
        policy = RetryPolicy(initial_delay_seconds=60, max_delay_seconds=60)
        runtime, _, _ = _runtime(
            [ProviderError("x"), text_response("y")], sleep=sleep, retry_policy=policy
        )
        report = await runtime.execute(make_request(timeout_seconds=5))
        assert report.status is ExecutionStatus.TIMED_OUT
        assert sleep.delays == []


class TestTimeouts:
    async def test_provider_timeout_is_retryable_then_fails(self) -> None:
        async def slow(request: LLMRequest) -> LLMResponse:
            await asyncio.sleep(10)
            return text_response("late")

        provider = CallbackProvider(slow)
        runtime = AgentRuntime(provider, _registry(), sleep=RecordingSleep())
        report = await runtime.execute(
            make_request(provider_timeout_seconds=0.02, max_provider_retries=1, timeout_seconds=30)
        )
        assert report.status is ExecutionStatus.FAILED
        assert report.response.error is not None
        assert report.response.error.code is ErrorCode.PROVIDER_TIMEOUT
        assert provider.calls == 2

    async def test_provider_raised_timeout_error_is_retried(self) -> None:
        runtime, _, _ = _runtime(
            [ProviderTimeoutError("t"), text_response("ok")], sleep=RecordingSleep()
        )
        report = await runtime.execute(make_request())
        assert report.status is ExecutionStatus.SUCCEEDED

    async def test_builtin_timeout_error_from_provider_is_not_mistaken_for_the_deadline(
        self,
    ) -> None:
        async def raises(request: LLMRequest) -> LLMResponse:
            raise TimeoutError

        provider = CallbackProvider(raises)
        runtime = AgentRuntime(provider, _registry(), sleep=RecordingSleep())
        report = await runtime.execute(
            make_request(timeout_seconds=1, provider_timeout_seconds=1, max_provider_retries=0)
        )
        assert report.status is ExecutionStatus.FAILED

    async def test_overall_deadline_during_provider_call(self) -> None:
        async def slow(request: LLMRequest) -> LLMResponse:
            await asyncio.sleep(10)
            return text_response("late")

        runtime = AgentRuntime(CallbackProvider(slow), _registry())
        report = await runtime.execute(
            make_request(timeout_seconds=0.05, provider_timeout_seconds=30)
        )
        assert report.status is ExecutionStatus.TIMED_OUT
        assert report.termination_reason is TerminationReason.DEADLINE_EXCEEDED
        assert report.response.error is not None
        assert report.response.error.code is ErrorCode.EXECUTION_TIMEOUT
        assert report.stats.elapsed_seconds < 5

    async def test_tool_timeout_is_recoverable(self) -> None:
        slow = SlowTool()
        runtime, _, _ = _runtime(
            [_tool_response(name="slow", args={"seconds": "10"}), text_response("gave up")], slow
        )
        report = await runtime.execute(make_request(tool_timeout_seconds=0.05))
        assert report.status is ExecutionStatus.SUCCEEDED
        assert report.tool_results[0].error is not None
        assert report.tool_results[0].error.code is ErrorCode.TOOL_TIMEOUT
        assert slow.cancelled

    async def test_overall_deadline_during_tool_call(self) -> None:
        runtime, _, _ = _runtime([_tool_response(name="slow", args={"seconds": "10"})], SlowTool())
        report = await runtime.execute(make_request(timeout_seconds=0.05, tool_timeout_seconds=30))
        assert report.status is ExecutionStatus.TIMED_OUT

    async def test_deadline_checked_between_steps_with_injected_clock(self) -> None:
        now = [0.0]

        def clock() -> float:
            return now[0]

        async def advance(request: LLMRequest) -> LLMResponse:
            now[0] += 10
            return _tool_response(f"c{provider.calls}")

        provider = CallbackProvider(advance)
        runtime = AgentRuntime(provider, _registry(), clock=clock)
        report = await runtime.execute(make_request(timeout_seconds=15, max_steps=50))
        assert report.termination_reason is TerminationReason.DEADLINE_EXCEEDED
        assert provider.calls == 2  # no third request after the deadline passed


class TestBudgets:
    async def test_step_limit(self) -> None:
        script = [_tool_response(f"c{n}") for n in range(10)]
        runtime, provider, _ = _runtime(script)
        report = await runtime.execute(make_request(max_steps=3, max_tool_calls=50))
        assert report.status is ExecutionStatus.LIMIT_EXCEEDED
        assert report.termination_reason is TerminationReason.STEP_LIMIT
        assert report.stats.steps == 3
        assert provider.remaining == 7

    async def test_token_limit_stops_further_work(self) -> None:
        heavy = _tool_response().model_copy(update={"usage": TokenUsage(completion_tokens=600)})
        runtime, _, _ = _runtime([heavy, text_response("never")])
        report = await runtime.execute(make_request(max_total_tokens=500))
        assert report.status is ExecutionStatus.LIMIT_EXCEEDED
        assert report.termination_reason is TerminationReason.TOKEN_LIMIT
        assert report.stats.tool_calls_attempted == 0
        assert report.usage.completion_tokens == 600

    async def test_token_limit_is_retrospective_for_a_final_answer(self) -> None:
        heavy = text_response("done").model_copy(
            update={"usage": TokenUsage(completion_tokens=600)}
        )
        runtime, _, _ = _runtime([heavy])
        report = await runtime.execute(make_request(max_total_tokens=500))
        assert report.status is ExecutionStatus.SUCCEEDED

    async def test_usage_accumulates_across_steps(self) -> None:
        runtime, _, _ = _runtime([_tool_response(), text_response("a b c")])
        report = await runtime.execute(make_request("one two"))
        assert report.usage.completion_tokens == 3
        assert report.usage.prompt_tokens > 2


class TestCancellation:
    async def test_cancellation_is_propagated_and_recorded(self) -> None:
        started = asyncio.Event()
        cleaned_up = asyncio.Event()

        async def hang(request: LLMRequest) -> LLMResponse:
            started.set()
            try:
                await asyncio.sleep(60)
            finally:
                cleaned_up.set()
            return text_response("unreachable")

        sink = InMemoryEventSink()
        runtime = AgentRuntime(CallbackProvider(hang), _registry(), event_sink=sink)
        before = asyncio.all_tasks()
        task = asyncio.create_task(runtime.execute(make_request(timeout_seconds=60)))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert cleaned_up.is_set()
        assert sink.events[-1].event_type is EventType.EXECUTION_FINISHED
        assert sink.events[-1].attributes == {"status": "cancelled", "reason": "cancelled"}
        assert asyncio.all_tasks() == before

    async def test_cancellation_during_tool_call(self) -> None:
        slow = SlowTool()
        runtime, _, sink = _runtime([_tool_response(name="slow", args={"seconds": "60"})], slow)
        task = asyncio.create_task(
            runtime.execute(make_request(tool_timeout_seconds=60, timeout_seconds=60))
        )
        await slow.started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert slow.cancelled
        assert sink.events[-1].attributes["status"] == "cancelled"


class TestIsolation:
    async def test_concurrent_executions_do_not_leak(self) -> None:
        async def echo(request: LLMRequest) -> LLMResponse:
            await asyncio.sleep(0)
            marker = request.messages[0].content
            if request.messages[-1].role is MessageRole.TOOL:
                return text_response(f"final {marker}")
            return tool_call_response("call-1", "text_stats", {"text": marker})

        runtime = AgentRuntime(CallbackProvider(echo), _registry())
        markers = [f"marker-{n} " + "w" * n for n in range(30)]
        reports = await asyncio.gather(*(runtime.execute(make_request(m)) for m in markers))
        assert len({r.execution_id for r in reports}) == 30
        for marker, report in zip(markers, reports, strict=True):
            assert report.status is ExecutionStatus.SUCCEEDED
            assert report.stats.steps == 2
            assert report.stats.tool_calls_attempted == 1
            contents = " ".join(m.content for m in report.transcript)
            others = [m for m in markers if m != marker]
            assert marker in contents
            assert not any(other in contents for other in others if other not in marker)
            assert report.tool_results[0].output is not None
            assert report.tool_results[0].output["characters"] == len(marker)

    async def test_same_call_id_in_separate_executions_is_allowed(self) -> None:
        async def fixed(request: LLMRequest) -> LLMResponse:
            if request.messages[-1].role is MessageRole.TOOL:
                return text_response("ok")
            return _tool_response("same-id")

        runtime = AgentRuntime(CallbackProvider(fixed), _registry())
        reports = await asyncio.gather(
            runtime.execute(make_request()), runtime.execute(make_request())
        )
        assert all(r.status is ExecutionStatus.SUCCEEDED for r in reports)


class TestInternalFailures:
    async def test_unexpected_runtime_error_is_sanitized(self) -> None:
        class BrokenExecutor(ToolExecutor):
            async def execute(self, *args: object, **kwargs: object) -> object:  # type: ignore[override]
                raise RuntimeError("internal secret /etc/passwd")

        registry = _registry()
        runtime = AgentRuntime(
            FakeLLMProvider([_tool_response()]), registry, tool_executor=BrokenExecutor(registry)
        )
        report = await runtime.execute(make_request())
        assert report.status is ExecutionStatus.FAILED
        assert report.termination_reason is TerminationReason.INTERNAL_ERROR
        assert report.response.error is not None
        assert report.response.error.code is ErrorCode.INTERNAL
        assert "passwd" not in report.model_dump_json(exclude={"transcript"})


class TestTracing:
    async def test_event_sequence_for_a_tool_run(self) -> None:
        runtime, _, sink = _runtime([_tool_response(), text_response("done")])
        report = await runtime.execute(make_request())
        assert _types(sink) == [
            EventType.EXECUTION_STARTED,
            EventType.PROVIDER_REQUESTED,
            EventType.PROVIDER_RESPONDED,
            EventType.TOOL_REQUESTED,
            EventType.TOOL_AUTHORIZED,
            EventType.TOOL_COMPLETED,
            EventType.PROVIDER_REQUESTED,
            EventType.PROVIDER_RESPONDED,
            EventType.EXECUTION_FINISHED,
        ]
        events = sink.events
        assert [e.sequence for e in events] == list(range(1, 10))
        assert {e.execution_id for e in events} == {report.execution_id}
        assert [e.elapsed_seconds for e in events] == sorted(e.elapsed_seconds for e in events)
        final = events[-1]
        assert final.attributes == {"status": "succeeded", "reason": "final_response"}
        assert (final.steps, final.provider_requests, final.tool_calls) == (2, 2, 1)
        assert final.total_tokens == report.usage.total_tokens
        assert events[5].attributes["tool"] == "calculator"
        assert "duration_seconds" in events[5].attributes

    async def test_provider_failure_and_retry_events(self) -> None:
        runtime, _, sink = _runtime(
            [ProviderError("x"), text_response("ok")], sleep=RecordingSleep()
        )
        await runtime.execute(make_request())
        failed = next(e for e in sink.events if e.event_type is EventType.PROVIDER_FAILED)
        assert failed.attributes == {"error_code": "provider_error", "retryable": True}
        retry = next(e for e in sink.events if e.event_type is EventType.RETRY_SCHEDULED)
        assert retry.attributes == {"retry": 1, "delay_seconds": 0.5}

    async def test_failing_sink_does_not_change_the_outcome(self) -> None:
        class BrokenSink:
            def emit(self, event: object) -> None:
                raise RuntimeError("sink down")

        runtime = AgentRuntime(
            FakeLLMProvider([text_response("ok")]),
            _registry(),
            event_sink=BrokenSink(),
        )
        assert (await runtime.execute(make_request())).status is ExecutionStatus.SUCCEEDED

    async def test_traces_never_contain_prompts_arguments_or_results(self) -> None:
        prompt_marker = "PROMPT-SENTINEL-4711"
        argument_marker = "ARGUMENT-SENTINEL-4712"
        error_marker = "ERROR-SENTINEL-4713"
        script: list[FakeStep] = [
            tool_call_response("c1", "text_stats", {"text": argument_marker}),
            tool_call_response("c2", "reference_lookup", {"term": "idempotency"}),
            ProviderError(error_marker),
            text_response("final-RESULT-SENTINEL-4714"),
        ]
        runtime, _, sink = _runtime(script, sleep=RecordingSleep())
        report = await runtime.execute(make_request(prompt_marker))
        assert report.status is ExecutionStatus.SUCCEEDED
        trace = "\n".join(e.model_dump_json() for e in sink.events)
        for sentinel in (
            prompt_marker,
            argument_marker,
            error_marker,
            "SENTINEL-4714",
            "idempotent",
        ):
            assert sentinel not in trace
        assert all(
            isinstance(v, str | int | float | bool)
            for e in sink.events
            for v in e.attributes.values()
        )
