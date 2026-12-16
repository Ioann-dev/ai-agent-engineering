"""Token budget enforcement: pre-request caps and post-response limits."""

import pytest

from ai_agent_engineering.domain import (
    ErrorCode,
    ExecutionLimits,
    ExecutionStatus,
    StopReason,
    TerminationReason,
    TokenUsage,
)
from ai_agent_engineering.exceptions import ProviderError, ProviderUnavailableError
from ai_agent_engineering.infrastructure import (
    FakeLLMProvider,
    FakeStep,
    text_response,
    tool_call_response,
)
from ai_agent_engineering.llm import LLMResponse
from ai_agent_engineering.runtime import AgentRuntime
from ai_agent_engineering.tools import ToolRegistry
from ai_agent_engineering.tools.builtin import register_builtin_tools
from ai_agent_engineering.tracing import EventType, InMemoryEventSink
from tests.support import RecordingSleep, WriteNoteTool, make_request


def _runtime(
    script: list[FakeStep], *, with_tools: bool = True, **kwargs: object
) -> tuple[AgentRuntime, FakeLLMProvider, InMemoryEventSink]:
    registry = ToolRegistry()
    if with_tools:
        register_builtin_tools(registry)
        registry.register(WriteNoteTool())
    provider = FakeLLMProvider(script)
    sink = InMemoryEventSink()
    runtime = AgentRuntime(provider, registry, event_sink=sink, **kwargs)  # type: ignore[arg-type]
    return runtime, provider, sink


def _with_usage(response: LLMResponse, completion: int, **fields: object) -> LLMResponse:
    return response.model_copy(update={"usage": TokenUsage(completion_tokens=completion), **fields})


async def test_output_cap_is_the_smaller_of_configured_and_remaining_budget() -> None:
    runtime, provider, _ = _runtime([text_response("ok")], with_tools=False)
    await runtime.execute(make_request(max_total_tokens=1000, max_output_tokens=4096))
    cap = provider.requests[0].max_output_tokens
    assert cap is not None
    assert 0 < cap < 1000  # budget minus the estimated prompt

    runtime, provider, _ = _runtime([text_response("ok")], with_tools=False)
    await runtime.execute(make_request(max_output_tokens=50))
    assert provider.requests[0].max_output_tokens == 50


async def test_cap_shrinks_as_budget_is_consumed() -> None:
    first = _with_usage(tool_call_response("c1", "text_stats", {"text": "x"}), 400)
    runtime, provider, _ = _runtime([first, text_response("done")])
    await runtime.execute(make_request(max_total_tokens=5000, max_output_tokens=4000))
    first_cap, second_cap = (r.max_output_tokens for r in provider.requests)
    assert first_cap is not None
    assert second_cap is not None
    assert second_cap < first_cap


async def test_request_is_refused_before_calling_the_provider_when_budget_cannot_cover_it() -> None:
    runtime, provider, sink = _runtime([text_response("never")])
    report = await runtime.execute(make_request("a long enough prompt", max_total_tokens=1))
    assert report.termination_reason is TerminationReason.TOKEN_LIMIT
    assert report.status is ExecutionStatus.LIMIT_EXCEEDED
    assert report.stats.provider_requests == 0
    assert provider.requests == []
    assert EventType.PROVIDER_REQUESTED not in [e.event_type for e in sink.events]


async def test_response_over_budget_does_not_run_its_tools() -> None:
    note = WriteNoteTool()
    registry = ToolRegistry()
    registry.register(note)
    heavy = _with_usage(tool_call_response("c1", "write_note", {"text": "x"}), 7000)
    runtime = AgentRuntime(FakeLLMProvider([heavy]), registry)
    report = await runtime.execute(make_request(max_total_tokens=6000))
    assert report.status is ExecutionStatus.LIMIT_EXCEEDED
    assert report.termination_reason is TerminationReason.TOKEN_LIMIT
    assert note.invocations == 0
    assert report.stats.tool_calls_attempted == 0
    assert report.usage.completion_tokens == 7000  # actual reported usage is kept
    assert report.response.message is None  # not reported as a successful completion


async def test_final_answer_over_budget_is_not_reported_as_success() -> None:
    heavy = _with_usage(text_response("done"), 7000)
    runtime, _, _ = _runtime([heavy], with_tools=False)
    report = await runtime.execute(make_request(max_total_tokens=6000))
    assert report.status is ExecutionStatus.LIMIT_EXCEEDED
    assert report.response.error is not None
    assert report.response.error.code is ErrorCode.LIMIT_EXCEEDED
    assert report.usage.completion_tokens == 7000
    assert all(m.content != "done" for m in report.transcript)


async def test_usage_exactly_at_the_limit_is_allowed() -> None:
    exact = text_response("ok").model_copy(update={"usage": TokenUsage(completion_tokens=100)})
    runtime, _, _ = _runtime([exact], with_tools=False)
    # prompt tokens (fake counts words) = 1, so total = 101
    report = await runtime.execute(make_request("hi", max_total_tokens=101))
    assert report.status is ExecutionStatus.SUCCEEDED


async def test_output_token_truncation_ends_as_a_limit_not_a_success() -> None:
    cut = text_response("partial answer").model_copy(update={"stop_reason": StopReason.MAX_TOKENS})
    runtime, _, _ = _runtime([cut], with_tools=False)
    report = await runtime.execute(make_request())
    assert report.termination_reason is TerminationReason.TOKEN_LIMIT
    assert report.response.error is not None
    assert report.response.error.details["limit"] == "output_tokens"
    assert report.response.message is None


async def test_usage_from_failed_attempts_counts_toward_the_budget() -> None:
    failing = ProviderUnavailableError("busy", usage=TokenUsage(prompt_tokens=300))
    runtime, _, _ = _runtime([failing, failing, text_response("never")], sleep=RecordingSleep())
    report = await runtime.execute(make_request(max_total_tokens=5000, max_provider_retries=5))
    assert report.status is ExecutionStatus.SUCCEEDED
    assert report.usage.prompt_tokens >= 600  # both failed attempts were counted


async def test_failed_attempt_usage_can_exhaust_the_budget() -> None:
    expensive = ProviderUnavailableError("busy", usage=TokenUsage(prompt_tokens=4000))
    runtime, provider, _ = _runtime([expensive, text_response("never")], sleep=RecordingSleep())
    report = await runtime.execute(make_request(max_total_tokens=5000))
    assert report.termination_reason is TerminationReason.TOKEN_LIMIT
    assert report.usage.prompt_tokens == 4000
    assert provider.remaining == 1


async def test_missing_usage_is_counted_not_invented() -> None:
    silent = text_response("ok").model_copy(update={"usage": TokenUsage(), "usage_reported": False})
    runtime, _, sink = _runtime([silent], with_tools=False)
    report = await runtime.execute(make_request())
    assert report.status is ExecutionStatus.SUCCEEDED
    assert report.usage == TokenUsage()
    assert report.stats.responses_without_usage == 1
    responded = next(e for e in sink.events if e.event_type is EventType.PROVIDER_RESPONDED)
    assert responded.attributes["usage_reported"] is False


async def test_non_retryable_failure_without_usage_is_unaffected() -> None:
    runtime, _, _ = _runtime([ProviderError("fatal")], with_tools=False)
    report = await runtime.execute(make_request())
    assert report.usage == TokenUsage()
    assert report.termination_reason is TerminationReason.PROVIDER_FAILURE


@pytest.mark.parametrize("field", ["max_output_tokens=0", "max_output_tokens=-5"])
def test_output_token_limit_is_validated(field: str) -> None:
    name, value = field.split("=")
    with pytest.raises(ValueError, match=name):
        ExecutionLimits.model_validate({name: int(value)})
