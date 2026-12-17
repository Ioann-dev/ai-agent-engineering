"""Retry-After and reasoning-state handling in the adapters (real SDKs, mocked transport)."""

import json
from typing import Any

import pytest

pytest.importorskip("openai")
pytest.importorskip("anthropic")

import httpx2
from anthropic import AsyncAnthropic
from openai import AsyncOpenAI
from pydantic import SecretStr

from ai_agent_engineering.domain import ExecutionStatus, Message
from ai_agent_engineering.exceptions import (
    ProviderError,
    ProviderQuotaError,
    ProviderRateLimitError,
    ProviderUnavailableError,
)
from ai_agent_engineering.infrastructure.anthropic_provider import AnthropicProvider
from ai_agent_engineering.infrastructure.openai_provider import OpenAIProvider
from ai_agent_engineering.llm import AnthropicConfig, LLMRequest, OpenAIConfig
from ai_agent_engineering.runtime import AgentRuntime
from ai_agent_engineering.tools import ToolRegistry
from tests.provider_support import (
    OPENAI_REASONING,
    Recorder,
    anthropic_error,
    anthropic_message,
    http_client,
    openai_call,
    openai_error,
    openai_message,
    openai_response,
)
from tests.support import RecordingSleep, make_request

REQUEST = LLMRequest(messages=(Message.user("hi"),))


def _openai(recorder: Recorder, **config: Any) -> OpenAIProvider:
    client = AsyncOpenAI(api_key="sk-test", max_retries=0, http_client=http_client(recorder))
    return OpenAIProvider(
        OpenAIConfig(api_key=SecretStr("sk-test"), model="m", **config), client=client
    )


def _anthropic(recorder: Recorder) -> AnthropicProvider:
    client = AsyncAnthropic(api_key="sk-test", max_retries=0, http_client=http_client(recorder))
    return AnthropicProvider(
        AnthropicConfig(api_key=SecretStr("sk-test"), model="m"), client=client
    )


def _error(status: int, body: dict[str, Any], retry_after: str | None) -> Recorder:
    headers = {"retry-after": retry_after} if retry_after is not None else {}
    return Recorder(httpx2.Response(status, json=body, headers=headers))


class TestOpenAIRetryAfter:
    @pytest.mark.parametrize(
        ("status", "code", "header", "expected"),
        [
            (429, "rate_limit_exceeded", "3", 3.0),
            (429, "slow_down", "12", 12.0),
            (503, "server_is_overloaded", "4", 4.0),  # documented for 503
            (429, "rate_limit_exceeded", None, None),
            (429, "rate_limit_exceeded", "soon", None),
            (500, None, "9", None),  # not documented for 500: ignored
            (502, None, "9", None),
        ],
    )
    async def test_hint_is_taken_only_where_documented(
        self, status: int, code: str | None, header: str | None, expected: float | None
    ) -> None:
        recorder = _error(status, openai_error(code), header)
        with pytest.raises(ProviderError) as info:
            await _openai(recorder).complete(REQUEST)
        assert info.value.retryable
        assert info.value.retry_after_seconds == expected
        assert len(recorder.requests) == 1  # the SDK did not retry on its own

    async def test_billing_429_is_not_retried_even_with_a_header(self) -> None:
        recorder = _error(429, openai_error("insufficient_quota"), "30")
        with pytest.raises(ProviderQuotaError) as info:
            await _openai(recorder).complete(REQUEST)
        assert not info.value.retryable
        assert info.value.retry_after_seconds is None


class TestAnthropicRetryAfter:
    async def test_documented_429_header(self) -> None:
        recorder = _error(429, anthropic_error("rate_limit_error"), "11")
        with pytest.raises(ProviderRateLimitError) as info:
            await _anthropic(recorder).complete(REQUEST)
        assert info.value.retry_after_seconds == 11.0
        assert info.value.retryable

    @pytest.mark.parametrize("status", [500, 503, 529])
    async def test_other_statuses_ignore_the_header(self, status: int) -> None:
        recorder = _error(status, anthropic_error("overloaded_error"), "11")
        with pytest.raises(ProviderUnavailableError) as info:
            await _anthropic(recorder).complete(REQUEST)
        assert info.value.retry_after_seconds is None

    async def test_missing_header(self) -> None:
        recorder = _error(429, anthropic_error("rate_limit_error"), None)
        with pytest.raises(ProviderRateLimitError) as info:
            await _anthropic(recorder).complete(REQUEST)
        assert info.value.retry_after_seconds is None


@pytest.mark.parametrize("kind", ["openai", "anthropic"])
async def test_runtime_honors_the_hint_and_owns_the_retry(kind: str) -> None:
    if kind == "openai":
        failing = httpx2.Response(
            429, json=openai_error("rate_limit_exceeded"), headers={"retry-after": "2"}
        )
        success = httpx2.Response(200, json=openai_response([openai_message("ok")]))
        make = _openai
    else:
        failing = httpx2.Response(
            429, json=anthropic_error("rate_limit_error"), headers={"retry-after": "2"}
        )
        success = httpx2.Response(200, json=anthropic_message([{"type": "text", "text": "ok"}]))
        make = _anthropic  # type: ignore[assignment]
    queue = [failing, success]
    recorder = Recorder(lambda request: queue.pop(0))
    sleep = RecordingSleep()
    runtime = AgentRuntime(make(recorder), ToolRegistry(), sleep=sleep)
    report = await runtime.execute(make_request(timeout_seconds=30))
    assert report.status is ExecutionStatus.SUCCEEDED
    assert sleep.delays == [2.0]  # max(0.5s backoff, 2s hint)
    assert len(recorder.requests) == 2
    assert report.stats.provider_retries == 1


class TestOpenAIReasoningState:
    def _replaying_request(self) -> LLMRequest:
        assistant = Message.assistant(
            tool_calls=(),
            content="earlier answer",
        ).model_copy(update={"provider_state": {"openai": {"reasoning_items": [OPENAI_REASONING]}}})
        return LLMRequest(messages=(Message.user("a"), assistant, Message.user("b")))

    async def test_default_requests_and_replays_encrypted_reasoning(self) -> None:
        recorder = Recorder(httpx2.Response(200, json=openai_response([openai_message("x")])))
        await _openai(recorder).complete(self._replaying_request())
        body = recorder.body()
        assert body["include"] == ["reasoning.encrypted_content"]
        assert OPENAI_REASONING in body["input"]

    async def test_none_requests_nothing_extra_and_replays_nothing(self) -> None:
        recorder = Recorder(httpx2.Response(200, json=openai_response([openai_message("x")])))
        await _openai(recorder, reasoning_state="none").complete(self._replaying_request())
        body = recorder.body()
        assert "include" not in body
        assert "ENCRYPTED-REASONING" not in json.dumps(body)

    async def test_none_does_not_keep_reasoning_from_responses(self) -> None:
        output = [OPENAI_REASONING, openai_call("call_1", "calculator", "{}")]
        recorder = Recorder(httpx2.Response(200, json=openai_response(output)))
        response = await _openai(recorder, reasoning_state="none").complete(REQUEST)
        assert dict(response.message.provider_state) == {}

    async def test_reasoning_without_encrypted_content_is_not_kept(self) -> None:
        bare = {"id": "rs_2", "type": "reasoning", "summary": []}
        recorder = Recorder(httpx2.Response(200, json=openai_response([bare, openai_message("x")])))
        response = await _openai(recorder).complete(REQUEST)
        assert dict(response.message.provider_state) == {}  # it could not be replayed statelessly

    def test_invalid_reasoning_state_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="reasoning_state"):
            OpenAIConfig(api_key=SecretStr("k"), model="m", reasoning_state="always")  # type: ignore[arg-type]
