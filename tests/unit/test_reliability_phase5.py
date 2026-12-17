"""Strict usage accounting, response bounds, cancellation during backoff, provider failures."""

import asyncio
from typing import Any

import pytest

from ai_agent_engineering.domain import (
    ErrorCode,
    ExecutionStatus,
    TerminationReason,
    TokenUsage,
)
from ai_agent_engineering.exceptions import ProviderUnavailableError
from ai_agent_engineering.infrastructure import (
    FakeLLMProvider,
    text_response,
    tool_call_response,
)
from ai_agent_engineering.runtime import AgentRuntime
from ai_agent_engineering.tools import ToolRegistry
from ai_agent_engineering.tools.builtin import register_builtin_tools
from ai_agent_engineering.tracing import EventType, InMemoryEventSink
from ai_agent_engineering.workflow import (
    StepStatus,
    WorkflowInput,
    WorkflowStatus,
    WorkflowTermination,
)
from tests.support import CallbackProvider, RecordingSleep, WriteNoteTool, make_request
from tests.workflow_support import Environment, agent, reply, step, workflow


def _silent(response: Any) -> Any:
    return response.model_copy(update={"usage": TokenUsage(), "usage_reported": False})


def _registry() -> ToolRegistry:
    registry = ToolRegistry()
    register_builtin_tools(registry)
    registry.register(WriteNoteTool())
    return registry


class TestStrictUsagePolicy:
    async def test_default_policy_tolerates_missing_usage_but_counts_it(self) -> None:
        provider = FakeLLMProvider([_silent(text_response("fine"))])
        report = await AgentRuntime(provider, _registry()).execute(make_request())
        assert report.status is ExecutionStatus.SUCCEEDED
        assert report.stats.responses_without_usage == 1

    async def test_strict_policy_stops_on_a_response_without_usage(self) -> None:
        provider = FakeLLMProvider([_silent(text_response("an answer"))])
        report = await AgentRuntime(provider, _registry()).execute(
            make_request(require_usage_reporting=True)
        )
        assert report.status is ExecutionStatus.LIMIT_EXCEEDED
        assert report.termination_reason is TerminationReason.USAGE_UNREPORTED
        assert report.response.error is not None
        assert report.response.error.code is ErrorCode.USAGE_UNREPORTED
        assert report.response.message is None  # the unaccountable answer is not delivered
        assert report.stats.responses_without_usage == 1

    async def test_strict_policy_runs_no_tools_from_an_unaccounted_response(self) -> None:
        note = WriteNoteTool()
        registry = ToolRegistry()
        registry.register(note)
        silent_call = _silent(tool_call_response("c1", "write_note", {"text": "x"}))
        report = await AgentRuntime(FakeLLMProvider([silent_call]), registry).execute(
            make_request(require_usage_reporting=True)
        )
        assert report.termination_reason is TerminationReason.USAGE_UNREPORTED
        assert report.stats.tool_calls_attempted == 0
        assert note.invocations == 0

    async def test_strict_policy_allows_responses_that_report_usage(self) -> None:
        report = await AgentRuntime(FakeLLMProvider([text_response("ok")]), _registry()).execute(
            make_request(require_usage_reporting=True)
        )
        assert report.status is ExecutionStatus.SUCCEEDED

    async def test_strict_missing_usage_cannot_bypass_a_token_budget(self) -> None:
        silent = [
            _silent(tool_call_response(f"c{n}", "text_stats", {"text": "x"})) for n in range(5)
        ]
        lenient = await AgentRuntime(FakeLLMProvider(list(silent)), _registry()).execute(
            make_request(max_total_tokens=2000)
        )
        strict = await AgentRuntime(FakeLLMProvider(list(silent)), _registry()).execute(
            make_request(max_total_tokens=2000, require_usage_reporting=True)
        )
        assert lenient.stats.provider_requests > 1  # unaccounted usage keeps flowing...
        assert strict.stats.provider_requests == 1  # ...unless the strict policy is on

    async def test_workflow_level_strict_policy_applies_to_every_step(self) -> None:
        async def quiet(request: Any) -> Any:
            return _silent(reply("x"))

        env = Environment([agent("a"), agent("b")], {"a": quiet, "b": quiet})
        definition = workflow(
            [step("a"), step("b", depends_on=("a",))], require_usage_reporting=True
        )
        result = await env.engine.run(definition, WorkflowInput(input="i"))
        assert result.status is WorkflowStatus.LIMIT_EXCEEDED
        assert result.termination is WorkflowTermination.BUDGET_EXCEEDED
        assert result.error is not None
        assert result.error.details["limit"] == "usage_reporting"
        assert [s.status for s in result.steps] == [StepStatus.FAILED, StepStatus.NOT_RUN]
        assert (
            result.stats.responses_without_usage == 0 or result.stats.responses_without_usage == 1
        )

    async def test_non_strict_workflows_report_how_much_usage_was_missing(self) -> None:
        async def quiet(request: Any) -> Any:
            return _silent(reply("x"))

        env = Environment([agent("a"), agent("b")], {"a": quiet, "b": quiet})
        result = await env.engine.run(
            workflow([step("a"), step("b", depends_on=("a",))]), WorkflowInput(input="i")
        )
        assert result.status is WorkflowStatus.SUCCEEDED
        assert result.stats.responses_without_usage == 2
        assert result.usage.total_tokens == 0  # nothing was invented

    async def test_an_agent_that_is_itself_strict_fails_its_step_not_the_workflow_budget(
        self,
    ) -> None:
        async def quiet(request: Any) -> Any:
            return _silent(reply("x"))

        env = Environment([agent("a", require_usage_reporting=True)], {"a": quiet})
        result = await env.engine.run(workflow([step("a")]), WorkflowInput(input="i"))
        assert result.termination is WorkflowTermination.STEP_FAILED


class TestResponseBounds:
    async def test_an_oversized_answer_is_rejected_but_its_usage_is_recorded(self) -> None:
        huge = text_response("x" * 5000)
        report = await AgentRuntime(FakeLLMProvider([huge]), _registry()).execute(
            make_request(max_response_bytes=2048)
        )
        assert report.status is ExecutionStatus.FAILED
        assert report.termination_reason is TerminationReason.INVALID_PROVIDER_RESPONSE
        assert report.response.error is not None
        assert report.response.error.code is ErrorCode.RESPONSE_TOO_LARGE
        assert report.usage.completion_tokens > 0

    async def test_oversized_tool_call_arguments_are_rejected_before_any_tool_runs(self) -> None:
        note = WriteNoteTool()
        registry = ToolRegistry()
        registry.register(note)
        big_call = tool_call_response("c1", "write_note", {"text": "y" * 5000})
        report = await AgentRuntime(FakeLLMProvider([big_call]), registry).execute(
            make_request(max_response_bytes=2048)
        )
        assert report.response.error is not None
        assert report.response.error.code is ErrorCode.RESPONSE_TOO_LARGE
        assert note.invocations == 0
        assert report.stats.tool_calls_attempted == 0

    async def test_answers_within_the_bound_are_unaffected(self) -> None:
        report = await AgentRuntime(
            FakeLLMProvider([text_response("x" * 1000)]), _registry()
        ).execute(make_request(max_response_bytes=2048))
        assert report.status is ExecutionStatus.SUCCEEDED

    async def test_a_flood_of_tool_calls_in_one_response_is_cut_off_by_the_budget(self) -> None:
        from ai_agent_engineering.domain import ToolCall
        from ai_agent_engineering.infrastructure import tool_calls_response

        calls = [
            ToolCall(id=f"c{n}", name="text_stats", arguments={"text": "x"}) for n in range(500)
        ]
        report = await AgentRuntime(
            FakeLLMProvider([tool_calls_response(calls)]), _registry()
        ).execute(make_request(max_tool_calls=3))
        assert report.termination_reason is TerminationReason.TOOL_CALL_LIMIT
        assert report.stats.tool_calls_attempted == 3


class TestCancellationAndFailures:
    async def test_cancelling_during_retry_backoff_stops_cleanly(self) -> None:
        in_backoff = asyncio.Event()

        async def long_sleep(delay: float) -> None:
            in_backoff.set()
            await asyncio.sleep(60)

        provider = FakeLLMProvider([ProviderUnavailableError("busy"), text_response("never")])
        sink = InMemoryEventSink()
        runtime = AgentRuntime(provider, _registry(), sleep=long_sleep, event_sink=sink)
        before = set(asyncio.all_tasks())
        task = asyncio.create_task(runtime.execute(make_request(timeout_seconds=300)))
        await in_backoff.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert provider.remaining == 1  # the retry never happened
        assert sink.events[-1].event_type is EventType.EXECUTION_FINISHED
        assert sink.events[-1].attributes["status"] == "cancelled"
        assert set(asyncio.all_tasks()) <= before | {task}

    @pytest.mark.parametrize("bad", [None, "text", {"message": "x"}, 42, object()])
    async def test_a_malformed_provider_return_value_fails_safely(self, bad: Any) -> None:
        async def broken(request: Any) -> Any:
            return bad

        report = await AgentRuntime(CallbackProvider(broken), _registry()).execute(make_request())
        assert report.status is ExecutionStatus.FAILED
        assert report.termination_reason is TerminationReason.INTERNAL_ERROR
        assert report.response.error is not None
        assert "object at 0x" not in report.model_dump_json(exclude={"transcript"})

    async def test_a_transient_provider_failure_inside_a_workflow_is_retried_and_counted(
        self,
    ) -> None:
        calls = 0

        async def flaky(request: Any) -> Any:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise ProviderUnavailableError("blip")
            return reply("recovered")

        sleep = RecordingSleep()
        env = Environment([agent("a")], {"a": flaky}, sleep=sleep)
        result = await env.engine.run(workflow([step("a")]), WorkflowInput(input="i"))
        assert result.status is WorkflowStatus.SUCCEEDED
        assert result.output == "recovered"
        assert result.stats.provider_requests == 2  # the retry consumed workflow budget too
        assert len(sleep.delays) == 1

    async def test_retries_cannot_exceed_the_workflow_request_budget(self) -> None:
        async def always_down(request: Any) -> Any:
            raise ProviderUnavailableError("down")

        env = Environment(
            [agent("a", max_provider_retries=10)], {"a": always_down}, sleep=RecordingSleep()
        )
        result = await env.engine.run(
            workflow([step("a")], max_provider_requests=3), WorkflowInput(input="i")
        )
        assert result.status is WorkflowStatus.LIMIT_EXCEEDED
        assert result.stats.provider_requests == 3
