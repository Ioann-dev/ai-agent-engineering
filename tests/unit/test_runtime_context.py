"""Runtime behavior added in Phase 3: context preparation and reliability defaults."""

from typing import Any

from ai_agent_engineering.context import ContextManager, group_messages
from ai_agent_engineering.domain import (
    AgentRequest,
    ErrorCode,
    ExecutionContext,
    ExecutionStatus,
    Message,
    TerminationReason,
)
from ai_agent_engineering.exceptions import (
    ProviderAuthenticationError,
    ProviderError,
    ProviderRateLimitError,
)
from ai_agent_engineering.infrastructure import (
    FakeLLMProvider,
    text_response,
    tool_call_response,
)
from ai_agent_engineering.runtime import AgentRuntime
from ai_agent_engineering.tools import ToolRegistry
from ai_agent_engineering.tools.builtin import register_builtin_tools
from ai_agent_engineering.tracing import EventType, InMemoryEventSink
from tests.support import RecordingSleep, make_request


def _registry() -> ToolRegistry:
    registry = ToolRegistry()
    register_builtin_tools(registry)
    return registry


def _history(turns: int) -> list[Message]:
    messages: list[Message] = []
    for n in range(turns):
        messages += [Message.user(f"old question {n}"), Message.assistant(f"old answer {n}")]
    return messages


def _request(messages: list[Message], **limits: Any) -> AgentRequest:
    from ai_agent_engineering.domain import ExecutionLimits

    return AgentRequest(
        messages=tuple(messages), context=ExecutionContext(limits=ExecutionLimits(**limits))
    )


async def test_old_turns_are_trimmed_from_provider_requests_but_kept_in_the_report() -> None:
    provider = FakeLLMProvider([text_response("done")])
    sink = InMemoryEventSink()
    runtime = AgentRuntime(
        provider, _registry(), context_manager=ContextManager(max_messages=4), event_sink=sink
    )
    messages = [Message.system("trusted"), *_history(5), Message.user("current")]
    report = await runtime.execute(_request(messages))
    sent = provider.requests[0].messages
    assert len(sent) == 4
    assert sent[0].content == "trusted"
    assert sent[-1].content == "current"
    assert len(report.transcript) == len(messages) + 1  # nothing is lost from the report
    requested = next(e for e in sink.events if e.event_type is EventType.PROVIDER_REQUESTED)
    assert requested.attributes["dropped_messages"] == len(messages) - 4
    assert requested.attributes["message_count"] == 4


async def test_tool_groups_stay_valid_in_every_request_of_a_long_run() -> None:
    script = [tool_call_response(f"c{n}", "text_stats", {"text": "x"}) for n in range(3)] + [
        text_response("done")
    ]
    provider = FakeLLMProvider(script)
    runtime = AgentRuntime(provider, _registry(), context_manager=ContextManager(max_messages=8))
    report = await runtime.execute(_request([*_history(4), Message.user("go")], max_steps=10))
    assert report.status is ExecutionStatus.SUCCEEDED
    for request in provider.requests:
        group_messages(request.messages)  # no orphaned calls or results


async def test_mandatory_context_over_the_limit_stops_before_calling_the_provider() -> None:
    provider = FakeLLMProvider([text_response("never")])
    runtime = AgentRuntime(
        provider, _registry(), context_manager=ContextManager(max_context_tokens=10)
    )
    report = await runtime.execute(make_request("a request that is longer than ten tokens, surely"))
    assert report.status is ExecutionStatus.LIMIT_EXCEEDED
    assert report.termination_reason is TerminationReason.CONTEXT_LIMIT
    assert report.response.error is not None
    assert report.response.error.code is ErrorCode.CONTEXT_LIMIT
    assert provider.requests == []


async def test_invalid_conversation_structure_in_the_request_fails_cleanly() -> None:
    provider = FakeLLMProvider([text_response("never")])
    runtime = AgentRuntime(provider, _registry())
    report = await runtime.execute(_request([Message.user("x"), Message.tool("ghost", "{}")]))
    assert report.status is ExecutionStatus.FAILED
    assert report.termination_reason is TerminationReason.INVALID_REQUEST
    assert report.response.error is not None
    assert report.response.error.code is ErrorCode.INVALID_CONVERSATION
    assert provider.requests == []


async def test_plain_provider_errors_are_not_retried() -> None:
    sleep = RecordingSleep()
    provider = FakeLLMProvider([ProviderError("unclassified"), text_response("never")])
    runtime = AgentRuntime(provider, _registry(), sleep=sleep)
    report = await runtime.execute(make_request())
    assert report.stats.provider_requests == 1
    assert sleep.delays == []
    assert report.response.error is not None
    assert not report.response.error.retryable


async def test_classified_transient_errors_are_retried_and_permanent_ones_are_not() -> None:
    sleep = RecordingSleep()
    retried = AgentRuntime(
        FakeLLMProvider([ProviderRateLimitError("slow down"), text_response("ok")]),
        _registry(),
        sleep=sleep,
    )
    assert (await retried.execute(make_request())).status is ExecutionStatus.SUCCEEDED
    assert len(sleep.delays) == 1
    permanent = AgentRuntime(
        FakeLLMProvider([ProviderAuthenticationError("bad key"), text_response("ok")]),
        _registry(),
        sleep=sleep,
    )
    report = await permanent.execute(make_request())
    assert report.response.error is not None
    assert report.response.error.code is ErrorCode.PROVIDER_AUTHENTICATION
    assert len(sleep.delays) == 1  # unchanged


async def test_plain_tool_exception_text_never_reaches_the_model() -> None:
    from tests.support import CrashTool

    registry = _registry()
    registry.register(CrashTool())
    provider = FakeLLMProvider([tool_call_response("c1", "crash", {}), text_response("ok")])
    report = await AgentRuntime(provider, registry).execute(make_request())
    sent_to_model = provider.requests[1].messages[-1].content
    assert "sk-synthetic" not in sent_to_model
    assert "/private/path" not in sent_to_model
    assert report.tool_results[0].error is not None
