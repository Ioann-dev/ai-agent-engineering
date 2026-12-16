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


async def test_exhausted_script_is_not_retryable() -> None:
    with pytest.raises(ProviderError) as info:
        await FakeLLMProvider([]).complete(_request())
    assert info.value.retryable is False


async def test_multiple_tool_calls_keep_their_order() -> None:
    from ai_agent_engineering.domain import ToolCall
    from ai_agent_engineering.infrastructure import tool_calls_response

    calls = [ToolCall(id="b", name="x"), ToolCall(id="a", name="y")]
    provider = FakeLLMProvider([tool_calls_response(calls)])
    message = (await provider.complete(_request())).message
    assert [c.id for c in message.tool_calls] == ["b", "a"]


def test_provider_response_must_be_an_assistant_message() -> None:
    from ai_agent_engineering.llm import LLMResponse

    with pytest.raises(ValidationError, match="assistant"):
        LLMResponse(message=Message.user("not allowed"))


async def test_fork_replays_the_original_script_independently() -> None:
    from ai_agent_engineering.domain import ToolCall  # noqa: F401

    original = FakeLLMProvider([text_response("one"), text_response("two")])
    await original.complete(_request())
    fork = original.fork()
    assert fork.remaining == 2  # starts from the beginning, not from where `original` is
    assert fork.requests == []
    assert (await fork.complete(_request())).message.content == "one"
    assert original.remaining == 1  # consuming the fork does not affect the original


async def test_forked_providers_can_run_concurrently_without_interference() -> None:
    import asyncio

    base = FakeLLMProvider([text_response("a"), text_response("b")])

    async def drain(provider: FakeLLMProvider) -> list[str]:
        out = []
        for _ in range(2):
            await asyncio.sleep(0)
            out.append((await provider.complete(_request())).message.content)
        return out

    results = await asyncio.gather(*(drain(base.fork()) for _ in range(10)))
    assert all(r == ["a", "b"] for r in results)


async def test_echo_provider_is_stateless_and_deterministic() -> None:
    from ai_agent_engineering.infrastructure import EchoLLMProvider

    provider = EchoLLMProvider()
    request = LLMRequest(
        messages=(Message.user("first"), Message.assistant("x"), Message.user("last"))
    )
    first = await provider.complete(request)
    assert first == await provider.complete(request)
    assert "'last'" in first.message.content
    assert "2 user message(s)" in first.message.content
    assert first.usage.total_tokens > 0
    long_request = LLMRequest(messages=(Message.user("w" * 500),))
    assert "..." in (await provider.complete(long_request)).message.content


async def test_echo_provider_without_a_user_message() -> None:
    from ai_agent_engineering.infrastructure import EchoLLMProvider

    request = LLMRequest(messages=(Message.assistant("only"),))
    assert "0 user message(s)" in (await EchoLLMProvider().complete(request)).message.content


async def test_scripted_responses_without_usage_are_passed_through_untouched() -> None:
    silent = text_response("x").model_copy(update={"usage_reported": False})
    response = await FakeLLMProvider([silent]).complete(_request())
    assert not response.usage_reported
    assert response.usage.prompt_tokens == 0
