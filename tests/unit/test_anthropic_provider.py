import json
from typing import Any

import pytest

pytest.importorskip("anthropic")

import httpx2
from anthropic import AsyncAnthropic
from pydantic import SecretStr

from ai_agent_engineering.domain import (
    Message,
    MessageRole,
    StopReason,
    TokenUsage,
    ToolCall,
    ToolDefinition,
    ToolSideEffect,
)
from ai_agent_engineering.exceptions import (
    ProviderAuthenticationError,
    ProviderConnectionError,
    ProviderContextLengthError,
    ProviderError,
    ProviderInvalidRequestError,
    ProviderMalformedResponseError,
    ProviderPermissionError,
    ProviderQuotaError,
    ProviderRateLimitError,
    ProviderRefusalError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from ai_agent_engineering.infrastructure.anthropic_provider import AnthropicProvider
from ai_agent_engineering.llm import AnthropicConfig, LLMProvider, LLMRequest
from tests.provider_support import (
    Recorder,
    anthropic_error,
    anthropic_message,
    http_client,
    json_response,
)

KEY = "sk-ant-test-SYNTHETIC-KEY-5678"
CONFIG = AnthropicConfig(
    api_key=SecretStr(KEY), model="test-model-1", default_max_output_tokens=512
)
THINKING = {"type": "thinking", "thinking": "", "signature": "SIGNATURE-1"}
REDACTED = {"type": "redacted_thinking", "data": "OPAQUE-DATA"}


def _provider(recorder: Recorder) -> AnthropicProvider:
    client = AsyncAnthropic(api_key=KEY, max_retries=0, http_client=http_client(recorder))
    return AnthropicProvider(CONFIG, client=client)


def _ok(content: list[dict[str, Any]], **kwargs: Any) -> Recorder:
    return Recorder(json_response(anthropic_message(content, **kwargs)))


def _text(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


def _tool_use(call_id: str, name: str, payload: Any) -> dict[str, Any]:
    return {"type": "tool_use", "id": call_id, "name": name, "input": payload}


def _request(*messages: Message, **kwargs: Any) -> LLMRequest:
    return LLMRequest(messages=messages or (Message.user("hi"),), **kwargs)


TOOL = ToolDefinition(
    name="calculator",
    description="Add numbers.",
    side_effect=ToolSideEffect.READ_ONLY,
    input_schema={"type": "object", "properties": {"a": {"type": "string"}}},
    output_schema={},
)


class TestRequestConversion:
    async def test_system_is_a_top_level_parameter(self) -> None:
        recorder = _ok([_text("hello")])
        request = _request(
            Message.system("Be brief."),
            Message.system("Be kind."),
            Message.user("hi"),
            max_output_tokens=99,
        )
        await _provider(recorder).complete(request)
        body = recorder.body()
        assert recorder.requests[0].url.path.endswith("/messages")
        assert recorder.requests[0].headers["authorization"] == f"Bearer {KEY}"
        assert body["system"] == "Be brief.\n\nBe kind."
        assert body["messages"] == [{"role": "user", "content": "hi"}]
        assert body["max_tokens"] == 99
        assert body["model"] == "test-model-1"
        assert "tools" not in body

    async def test_default_max_tokens_comes_from_configuration(self) -> None:
        recorder = _ok([_text("hello")])
        await _provider(recorder).complete(_request())
        body = recorder.body()
        assert body["max_tokens"] == 512
        assert "system" not in body

    async def test_tools_use_input_schema(self) -> None:
        recorder = _ok([_text("hello")])
        await _provider(recorder).complete(_request(tools=(TOOL,)))
        assert recorder.body()["tools"] == [
            {
                "name": "calculator",
                "description": "Add numbers.",
                "input_schema": {"type": "object", "properties": {"a": {"type": "string"}}},
            }
        ]

    async def test_tool_use_and_results_are_grouped_into_one_user_message(self) -> None:
        assistant = Message(
            role=MessageRole.ASSISTANT,
            content="Checking.",
            tool_calls=(
                ToolCall(id="toolu_1", name="calculator", arguments={"a": "1"}),
                ToolCall(id="toolu_2", name="calculator", arguments={"a": "2"}),
            ),
            provider_state={"anthropic": {"thinking_blocks": [THINKING, REDACTED]}},
        )
        recorder = _ok([_text("done")])
        await _provider(recorder).complete(
            _request(
                Message.user("add"),
                assistant,
                Message.tool("toolu_1", '{"output":{"r":"1"}}'),
                Message.tool("toolu_2", '{"output":{"r":"2"}}'),
                Message.user("thanks"),
            )
        )
        assert recorder.body()["messages"] == [
            {"role": "user", "content": "add"},
            {
                "role": "assistant",
                "content": [
                    THINKING,
                    REDACTED,
                    {"type": "text", "text": "Checking."},
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "calculator",
                        "input": {"a": "1"},
                    },
                    {
                        "type": "tool_use",
                        "id": "toolu_2",
                        "name": "calculator",
                        "input": {"a": "2"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "content": '{"output":{"r":"1"}}',
                    },
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_2",
                        "content": '{"output":{"r":"2"}}',
                    },
                ],
            },
            {"role": "user", "content": "thanks"},
        ]

    async def test_tool_only_assistant_turn_has_no_empty_text_block(self) -> None:
        assistant = Message.assistant(tool_calls=(ToolCall(id="toolu_1", name="calculator"),))
        recorder = _ok([_text("x")])
        await _provider(recorder).complete(
            _request(Message.user("a"), assistant, Message.tool("toolu_1", "{}"))
        )
        content = recorder.body()["messages"][1]["content"]
        assert [block["type"] for block in content] == ["tool_use"]

    async def test_other_providers_state_is_never_sent(self) -> None:
        assistant = Message.assistant("ok").model_copy(
            update={"provider_state": {"openai": {"reasoning_items": [{"id": "rs_x"}]}}}
        )
        recorder = _ok([_text("x")])
        await _provider(recorder).complete(
            _request(Message.user("a"), assistant, Message.user("b"))
        )
        assert "rs_x" not in json.dumps(recorder.body())

    async def test_system_message_after_conversation_start_is_rejected(self) -> None:
        recorder = _ok([_text("x")])
        with pytest.raises(ProviderInvalidRequestError, match="system messages"):
            await _provider(recorder).complete(_request(Message.user("a"), Message.system("late")))
        assert recorder.requests == []


class TestResponseConversion:
    async def test_text_response_and_usage(self) -> None:
        recorder = _ok(
            [_text("Hello "), _text("there")], usage={"input_tokens": 12, "output_tokens": 3}
        )
        response = await _provider(recorder).complete(_request())
        assert response.message.content == "Hello there"
        assert response.usage == TokenUsage(prompt_tokens=12, completion_tokens=3)
        assert response.usage_reported
        assert response.stop_reason is StopReason.END_TURN

    async def test_cached_input_tokens_count_as_prompt_tokens(self) -> None:
        usage = {
            "input_tokens": 2,
            "cache_creation_input_tokens": 3,
            "cache_read_input_tokens": 5,
            "output_tokens": 7,
        }
        response = await _provider(_ok([_text("x")], usage=usage)).complete(_request())
        assert response.usage == TokenUsage(prompt_tokens=10, completion_tokens=7)

    async def test_multiple_tool_calls_and_thinking_state(self) -> None:
        recorder = _ok(
            [
                THINKING,
                _text("Let me compute."),
                _tool_use("toolu_b", "calculator", {"a": "1"}),
                _tool_use("toolu_a", "calculator", {"a": "2"}),
            ],
            stop_reason="tool_use",
        )
        response = await _provider(recorder).complete(_request())
        assert response.stop_reason is StopReason.TOOL_USE
        assert [c.id for c in response.message.tool_calls] == ["toolu_b", "toolu_a"]
        assert response.message.content == "Let me compute."
        assert (
            response.message.provider_state["anthropic"]["thinking_blocks"][0]["signature"]
            == "SIGNATURE-1"
        )

    async def test_thinking_blocks_round_trip(self) -> None:
        first = _ok(
            [THINKING, REDACTED, _tool_use("toolu_1", "calculator", {})], stop_reason="tool_use"
        )
        reply = await _provider(first).complete(_request())
        second = _ok([_text("done")])
        await _provider(second).complete(
            _request(Message.user("hi"), reply.message, Message.tool("toolu_1", "{}"))
        )
        replayed = second.body()["messages"][1]["content"]
        assert replayed[:2] == [THINKING, REDACTED]

    async def test_missing_usage_is_reported_as_missing(self) -> None:
        response = await _provider(_ok([_text("x")], usage=False)).complete(_request())
        assert response.usage == TokenUsage()
        assert not response.usage_reported

    async def test_max_tokens_stop(self) -> None:
        response = await _provider(_ok([_text("part")], stop_reason="max_tokens")).complete(
            _request()
        )
        assert response.stop_reason is StopReason.MAX_TOKENS

    async def test_stop_sequence_counts_as_end_of_turn(self) -> None:
        response = await _provider(_ok([_text("x")], stop_reason="stop_sequence")).complete(
            _request()
        )
        assert response.stop_reason is StopReason.END_TURN


class TestMalformedResponses:
    @pytest.mark.parametrize(
        ("content", "stop_reason"),
        [
            ([], "end_turn"),
            ([THINKING], "end_turn"),
            ([_tool_use("toolu_1", "calculator", {})], "end_turn"),
            ([_tool_use("toolu_1", "calculator", {})], "max_tokens"),
            ([_text("x")], "tool_use"),
            ([_tool_use("toolu_1", "Bad-Name", {})], "tool_use"),
            ([_tool_use("", "calculator", {})], "tool_use"),
            ([_tool_use("toolu_1", "calculator", "not-an-object")], "tool_use"),
            (
                [{"type": "server_tool_use", "id": "s", "name": "web_search", "input": {}}],
                "end_turn",
            ),
            ([_text("x")], None),
            ([_text("x")], "pause_turn"),
        ],
    )
    async def test_off_contract_output_is_rejected(
        self, content: list[dict[str, Any]], stop_reason: str | None
    ) -> None:
        with pytest.raises(ProviderMalformedResponseError) as info:
            await _provider(_ok(content, stop_reason=stop_reason)).complete(_request())
        assert not info.value.retryable
        assert info.value.usage == TokenUsage(prompt_tokens=10, completion_tokens=5)

    async def test_refusal_stop_is_not_retryable(self) -> None:
        with pytest.raises(ProviderRefusalError) as info:
            await _provider(_ok([_text("")], stop_reason="refusal")).complete(_request())
        assert not info.value.retryable

    async def test_context_window_stop_is_a_context_error(self) -> None:
        recorder = _ok([_text("x")], stop_reason="model_context_window_exceeded")
        with pytest.raises(ProviderContextLengthError):
            await _provider(recorder).complete(_request())


class TestErrorMapping:
    @pytest.mark.parametrize(
        ("status", "error_type", "message", "expected", "retryable"),
        [
            (401, "authentication_error", "x", ProviderAuthenticationError, False),
            (403, "permission_error", "x", ProviderPermissionError, False),
            (404, "not_found_error", "x", ProviderInvalidRequestError, False),
            (400, "invalid_request_error", "bad field", ProviderInvalidRequestError, False),
            (
                400,
                "invalid_request_error",
                "prompt is too long: 300000 tokens",
                ProviderContextLengthError,
                False,
            ),
            (413, "request_too_large", "x", ProviderContextLengthError, False),
            (402, "billing_error", "x", ProviderQuotaError, False),
            (408, "timeout_error", "x", ProviderTimeoutError, True),
            (429, "rate_limit_error", "x", ProviderRateLimitError, True),
            (500, "api_error", "x", ProviderUnavailableError, True),
            (502, "api_error", "x", ProviderUnavailableError, True),
            (503, "api_error", "x", ProviderUnavailableError, True),
            (504, "timeout_error", "x", ProviderUnavailableError, True),
            (529, "overloaded_error", "x", ProviderUnavailableError, True),
            (501, "api_error", "x", ProviderError, False),
            (409, "conflict_error", "x", ProviderError, False),
            (418, "teapot", "x", ProviderError, False),
        ],
    )
    async def test_http_errors(
        self,
        status: int,
        error_type: str,
        message: str,
        expected: type[ProviderError],
        retryable: bool,
    ) -> None:
        recorder = Recorder(
            json_response(anthropic_error(error_type, message + " SECRET-BODY"), status)
        )
        with pytest.raises(expected) as info:
            await _provider(recorder).complete(_request())
        error = info.value
        assert type(error) is expected
        assert error.retryable is retryable
        assert error.details["status"] == str(status)
        assert len(recorder.requests) == 1  # the SDK did not retry: the runtime owns retries
        assert "SECRET-BODY" not in str(error) + repr(error.details)

    async def test_connection_failure_and_timeout(self) -> None:
        def refuse(request: httpx2.Request) -> httpx2.Response:
            raise httpx2.ConnectError("SECRET-BODY")

        def slow(request: httpx2.Request) -> httpx2.Response:
            raise httpx2.ReadTimeout("slow")

        with pytest.raises(ProviderConnectionError) as connection:
            await _provider(Recorder(refuse)).complete(_request())
        with pytest.raises(ProviderTimeoutError) as timeout:
            await _provider(Recorder(slow)).complete(_request())
        assert connection.value.retryable
        assert timeout.value.retryable
        assert "SECRET" not in str(connection.value)

    async def test_spend_limit_and_configuration_errors_are_not_retryable(self) -> None:
        import anthropic

        from ai_agent_engineering.infrastructure.anthropic_provider import map_error

        response = httpx2.Response(429, request=httpx2.Request("POST", "https://x.invalid"))
        spend = anthropic.EnforcedSpendLimitReachedError("limit", response=response, body=None)
        cmek_response = httpx2.Response(503, request=httpx2.Request("POST", "https://x.invalid"))
        cmek = anthropic.CMEKKeyUnreachableError("key", response=cmek_response, body=None)
        assert isinstance(map_error(spend), ProviderQuotaError)
        assert not map_error(spend).retryable
        assert type(map_error(cmek)) is ProviderError
        assert not map_error(cmek).retryable
        assert type(map_error(anthropic.AnthropicError("weird"))) is ProviderError


class TestLifecycleAndSecrets:
    def test_contract_and_default_client_ownership(self) -> None:
        provider = AnthropicProvider(CONFIG)
        assert isinstance(provider, LLMProvider)
        assert provider._client.max_retries == 0  # runtime owns retries
        assert provider._client.api_key == KEY

    async def test_owned_client_is_closed(self) -> None:
        async with AnthropicProvider(CONFIG) as provider:
            client = provider._client
            assert not client.is_closed()
        assert client.is_closed()

    async def test_injected_client_is_left_open(self) -> None:
        client = AsyncAnthropic(api_key=KEY, max_retries=0, http_client=http_client(_ok([])))
        await AnthropicProvider(CONFIG, client=client).aclose()
        assert not client.is_closed()
        await client.close()

    def test_secrets_are_not_in_representations(self) -> None:
        provider = AnthropicProvider(CONFIG)
        for text in (repr(CONFIG), str(CONFIG), repr(provider), CONFIG.model_dump_json()):
            assert KEY not in text

    async def test_auth_error_never_echoes_key_or_body(self) -> None:
        body = anthropic_error("authentication_error", f"invalid x-api-key {KEY}")
        with pytest.raises(ProviderAuthenticationError) as info:
            await _provider(Recorder(json_response(body, 401))).complete(_request())
        error = info.value
        dumped = repr(error) + str(error) + error.to_error_info().model_dump_json()
        assert KEY not in dumped
        assert "invalid x-api-key" not in dumped
