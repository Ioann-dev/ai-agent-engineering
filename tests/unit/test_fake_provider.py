import pytest
from pydantic import ValidationError

from ai_agent_engineering.domain import Message
from ai_agent_engineering.exceptions import ProviderError, ProviderTimeoutError
from ai_agent_engineering.infrastructure import (
    FakeLLMProvider,
    text_response,
    tool_call_response,
)
from ai_agent_engineering.llm import LLMProvider, LLMRequest


def _request(text: str = "hello there") -> LLMRequest:
    return LLMRequest(messages=(Message.user(text),))


def test_satisfies_provider_contract() -> None:
    assert isinstance(FakeLLMProvider([]), LLMProvider)


async def test_returns_scripted_responses_in_order() -> None:
    provider = FakeLLMProvider([text_response("first"), text_response("second")])
    assert (await provider.complete(_request())).message.content == "first"
    assert (await provider.complete(_request())).message.content == "second"
    assert provider.remaining == 0


async def test_is_deterministic_across_instances() -> None:
    def build() -> FakeLLMProvider:
        return FakeLLMProvider([text_response("same answer")])

    assert await build().complete(_request()) == await build().complete(_request())


async def test_usage_is_word_based() -> None:
    provider = FakeLLMProvider([text_response("one two three")])
    usage = (await provider.complete(_request("a b"))).usage
    assert (usage.prompt_tokens, usage.completion_tokens) == (2, 3)


async def test_structured_tool_call() -> None:
    provider = FakeLLMProvider([tool_call_response("c1", "lookup", {"q": "x"})])
    message = (await provider.complete(_request())).message
    assert message.tool_calls[0].name == "lookup"
    assert message.tool_calls[0].arguments == {"q": "x"}


async def test_simulated_failures_are_raised() -> None:
    provider = FakeLLMProvider(
        [ProviderTimeoutError("timed out"), ProviderError("down"), text_response("ok")]
    )
    with pytest.raises(ProviderTimeoutError):
        await provider.complete(_request())
    with pytest.raises(ProviderError, match="down"):
        await provider.complete(_request())
    assert (await provider.complete(_request())).message.content == "ok"


async def test_exhausted_script_fails_loudly() -> None:
    provider = FakeLLMProvider([])
    with pytest.raises(ProviderError, match="exhausted"):
        await provider.complete(_request())


async def test_records_requests() -> None:
    provider = FakeLLMProvider([text_response("ok")])
    request = _request()
    await provider.complete(request)
    assert provider.requests == [request]


def test_request_requires_messages() -> None:
    with pytest.raises(ValidationError):
        LLMRequest(messages=())
