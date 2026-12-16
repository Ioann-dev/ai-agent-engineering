import json
from typing import Any

import pytest

pytest.importorskip("openai")

import httpx2
from openai import AsyncOpenAI
from pydantic import SecretStr

from ai_agent_engineering.domain import (
    ErrorCode,
    Message,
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
from ai_agent_engineering.infrastructure.openai_provider import OpenAIProvider
from ai_agent_engineering.llm import LLMProvider, LLMRequest, LLMResponse, OpenAIConfig
from tests.provider_support import (
    OPENAI_REASONING,
    Recorder,
    http_client,
    json_response,
    openai_call,
    openai_error,
    openai_message,
    openai_response,
    openai_usage,
)

KEY = "sk-test-SYNTHETIC-KEY-1234"
CONFIG = OpenAIConfig(api_key=SecretStr(KEY), model="test-model-1")


def _provider(recorder: Recorder) -> OpenAIProvider:
    client = AsyncOpenAI(api_key=KEY, max_retries=0, http_client=http_client(recorder))
    return OpenAIProvider(CONFIG, client=client)


def _ok(output: list[dict[str, Any]], **kwargs: Any) -> Recorder:
    return Recorder(json_response(openai_response(output, **kwargs)))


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
    async def test_text_request(self) -> None:
        recorder = _ok([openai_message("hello")])
        request = _request(
            Message.system("Be brief."),
            Message.system("Be kind."),
            Message.user("hi"),
            max_output_tokens=77,
        )
        await _provider(recorder).complete(request)
        body = recorder.body()
        assert recorder.requests[0].url.path.endswith("/responses")
        assert recorder.requests[0].headers["authorization"] == f"Bearer {KEY}"
        assert body["model"] == "test-model-1"
        assert body["instructions"] == "Be brief.\n\nBe kind."
        assert body["input"] == [{"role": "user", "content": "hi"}]
        assert body["max_output_tokens"] == 77
        assert body["store"] is False
        assert body["include"] == ["reasoning.encrypted_content"]
        assert "tools" not in body

    async def test_optional_fields_are_omitted(self) -> None:
        recorder = _ok([openai_message("hello")])
        await _provider(recorder).complete(_request())
        body = recorder.body()
        assert "instructions" not in body
        assert "max_output_tokens" not in body

    async def test_tool_definitions_are_non_strict_functions(self) -> None:
        recorder = _ok([openai_message("hello")])
        await _provider(recorder).complete(_request(tools=(TOOL,)))
        assert recorder.body()["tools"] == [
            {
                "type": "function",
                "name": "calculator",
                "description": "Add numbers.",
                "parameters": {"type": "object", "properties": {"a": {"type": "string"}}},
                "strict": False,
            }
        ]

    async def test_tool_calls_results_and_reasoning_replay(self) -> None:
        assistant = Message(
            role="assistant",  # type: ignore[arg-type]
            content="Let me check.",
            tool_calls=(
                ToolCall(
                    id="call_1", name="calculator", arguments={"a": "1", "nested": [1, {"b": 2}]}
                ),
                ToolCall(id="call_2", name="calculator", arguments={"a": "2"}),
            ),
            provider_state={"openai": {"reasoning_items": [OPENAI_REASONING]}},
        )
        recorder = _ok([openai_message("done")])
        await _provider(recorder).complete(
            _request(
                Message.user("add"),
                assistant,
                Message.tool("call_1", '{"output":{"r":"1"}}'),
                Message.tool("call_2", '{"output":{"r":"2"}}'),
            )
        )
        assert recorder.body()["input"] == [
            {"role": "user", "content": "add"},
            OPENAI_REASONING,
            {"role": "assistant", "content": "Let me check."},
            {
                "type": "function_call",
                "call_id": "call_1",
                "name": "calculator",
                "arguments": '{"a":"1","nested":[1,{"b":2}]}',
            },
            {
                "type": "function_call",
                "call_id": "call_2",
                "name": "calculator",
                "arguments": '{"a":"2"}',
            },
            {"type": "function_call_output", "call_id": "call_1", "output": '{"output":{"r":"1"}}'},
            {"type": "function_call_output", "call_id": "call_2", "output": '{"output":{"r":"2"}}'},
        ]

    async def test_other_providers_state_is_never_sent(self) -> None:
        assistant = Message.assistant("ok").model_copy(
            update={"provider_state": {"anthropic": {"thinking_blocks": [{"type": "thinking"}]}}}
        )
        recorder = _ok([openai_message("x")])
        await _provider(recorder).complete(
            _request(Message.user("a"), assistant, Message.user("b"))
        )
        assert "thinking" not in json.dumps(recorder.body())

    async def test_system_message_after_conversation_start_is_rejected(self) -> None:
        recorder = _ok([openai_message("x")])
        with pytest.raises(ProviderInvalidRequestError, match="system messages"):
            await _provider(recorder).complete(_request(Message.user("a"), Message.system("late")))
        assert recorder.requests == []  # rejected before any network call


class TestResponseConversion:
    async def test_text_response_and_usage(self) -> None:
        recorder = _ok(
            [openai_message("Hello "), openai_message("there")], usage=openai_usage(12, 3)
        )
        response = await _provider(recorder).complete(_request())
        assert isinstance(response, LLMResponse)
        assert response.message.content == "Hello there"
        assert response.usage == TokenUsage(prompt_tokens=12, completion_tokens=3)
        assert response.usage_reported
        assert response.stop_reason is StopReason.END_TURN
        assert not response.message.tool_calls

    async def test_multiple_tool_calls_keep_ids_and_order(self) -> None:
        recorder = _ok(
            [
                OPENAI_REASONING,
                openai_call("call_b", "calculator", '{"a":"1"}'),
                openai_call("call_a", "calculator", '{"a":"2"}'),
            ]
        )
        response = await _provider(recorder).complete(_request())
        assert [c.id for c in response.message.tool_calls] == ["call_b", "call_a"]
        assert response.message.tool_calls[0].arguments == {"a": "1"}
        assert response.stop_reason is StopReason.TOOL_USE
        assert response.message.provider_state["openai"]["reasoning_items"][0][
            "encrypted_content"
        ] == ("ENCRYPTED-REASONING")

    async def test_reasoning_survives_a_round_trip(self) -> None:
        first = _ok([OPENAI_REASONING, openai_call("call_1", "calculator", "{}")])
        provider = _provider(first)
        reply = await provider.complete(_request())
        second = _ok([openai_message("done")])
        await _provider(second).complete(
            _request(Message.user("hi"), reply.message, Message.tool("call_1", "{}"))
        )
        assert OPENAI_REASONING in second.body()["input"]

    async def test_missing_usage_is_reported_as_missing(self) -> None:
        recorder = _ok([openai_message("x")], usage=False)
        response = await _provider(recorder).complete(_request())
        assert response.usage == TokenUsage()
        assert not response.usage_reported

    async def test_output_token_truncation(self) -> None:
        recorder = _ok(
            [openai_message("part")], status="incomplete", incomplete_reason="max_output_tokens"
        )
        response = await _provider(recorder).complete(_request())
        assert response.stop_reason is StopReason.MAX_TOKENS
        assert response.message.content == "part"


class TestMalformedResponses:
    @pytest.mark.parametrize(
        "output",
        [
            [openai_call("call_1", "calculator", "{not json")],
            [openai_call("call_1", "calculator", "[1, 2]")],
            [openai_call("", "calculator", "{}")],
            [openai_call("call_1", "Bad-Name", "{}")],
            [{"type": "web_search_call", "id": "ws_1", "status": "completed"}],
            [],
            [OPENAI_REASONING],
            [{**openai_message("x"), "content": [{"type": "audio"}]}],
        ],
    )
    async def test_off_contract_output_is_rejected(self, output: list[dict[str, Any]]) -> None:
        with pytest.raises(ProviderMalformedResponseError) as info:
            await _provider(_ok(output)).complete(_request())
        assert not info.value.retryable
        assert info.value.usage == TokenUsage(prompt_tokens=10, completion_tokens=5)

    async def test_malformed_arguments_are_never_repaired(self) -> None:
        with pytest.raises(ProviderMalformedResponseError, match="not valid JSON"):
            await _provider(_ok([openai_call("call_1", "calculator", '{"a": ')])).complete(
                _request()
            )

    async def test_truncated_tool_call_is_rejected(self) -> None:
        recorder = _ok(
            [openai_call("call_1", "calculator", "{}")],
            status="incomplete",
            incomplete_reason="max_output_tokens",
        )
        with pytest.raises(ProviderMalformedResponseError, match="cut off"):
            await _provider(recorder).complete(_request())

    async def test_refusal_is_not_retryable(self) -> None:
        refusal = {**openai_message("x"), "content": [{"type": "refusal", "refusal": "no"}]}
        with pytest.raises(ProviderRefusalError) as info:
            await _provider(_ok([refusal])).complete(_request())
        assert not info.value.retryable

    @pytest.mark.parametrize(
        ("status", "reason", "error", "expected", "retryable"),
        [
            ("incomplete", "content_filter", None, ProviderRefusalError, False),
            ("incomplete", "steered", None, ProviderError, False),
            (
                "failed",
                None,
                {"code": "server_error", "message": "x"},
                ProviderUnavailableError,
                True,
            ),
            (
                "failed",
                None,
                {"code": "rate_limit_exceeded", "message": "x"},
                ProviderRateLimitError,
                True,
            ),
            ("failed", None, {"code": "invalid_prompt", "message": "x"}, ProviderError, False),
            ("failed", None, None, ProviderError, False),
            ("cancelled", None, None, ProviderMalformedResponseError, False),
            ("in_progress", None, None, ProviderMalformedResponseError, False),
        ],
    )
    async def test_non_success_statuses(
        self,
        status: str,
        reason: str | None,
        error: dict[str, Any] | None,
        expected: type[ProviderError],
        retryable: bool,
    ) -> None:
        recorder = _ok([], status=status, incomplete_reason=reason, error=error)
        with pytest.raises(expected) as info:
            await _provider(recorder).complete(_request())
        assert type(info.value) is expected
        assert info.value.retryable is retryable
        assert "SECRET" not in str(info.value)


class TestErrorMapping:
    @pytest.mark.parametrize(
        ("status", "code", "expected", "retryable"),
        [
            (401, "invalid_api_key", ProviderAuthenticationError, False),
            (403, None, ProviderPermissionError, False),
            (404, "model_not_found", ProviderInvalidRequestError, False),
            (400, "invalid_request", ProviderInvalidRequestError, False),
            (422, None, ProviderInvalidRequestError, False),
            (400, "context_length_exceeded", ProviderContextLengthError, False),
            (413, None, ProviderContextLengthError, False),
            (408, None, ProviderTimeoutError, True),
            (429, "rate_limit_exceeded", ProviderRateLimitError, True),
            (429, "insufficient_quota", ProviderQuotaError, False),
            (500, None, ProviderUnavailableError, True),
            (502, None, ProviderUnavailableError, True),
            (503, None, ProviderUnavailableError, True),
            (504, None, ProviderUnavailableError, True),
            (501, None, ProviderError, False),
            (409, None, ProviderError, False),
            (418, None, ProviderError, False),
        ],
    )
    async def test_http_errors(
        self, status: int, code: str | None, expected: type[ProviderError], retryable: bool
    ) -> None:
        recorder = Recorder(json_response(openai_error(code), status))
        with pytest.raises(expected) as info:
            await _provider(recorder).complete(_request())
        error = info.value
        assert type(error) is expected
        assert error.retryable is retryable
        assert error.details["status"] == str(status)
        assert len(recorder.requests) == 1  # the SDK did not retry: the runtime owns retries
        assert "SECRET-BODY" not in str(error) + repr(error.details)

    async def test_connection_failure(self) -> None:
        def fail(request: httpx2.Request) -> httpx2.Response:
            raise httpx2.ConnectError("boom SECRET-BODY")

        recorder = Recorder(fail)
        with pytest.raises(ProviderConnectionError) as info:
            await _provider(recorder).complete(_request())
        assert info.value.retryable
        assert len(recorder.requests) == 1
        assert "SECRET" not in str(info.value)

    async def test_timeout(self) -> None:
        def slow(request: httpx2.Request) -> httpx2.Response:
            raise httpx2.ReadTimeout("slow")

        with pytest.raises(ProviderTimeoutError) as info:
            await _provider(Recorder(slow)).complete(_request())
        assert info.value.retryable

    async def test_unsafe_provider_codes_are_not_surfaced(self) -> None:
        recorder = Recorder(json_response(openai_error("<script>alert(1)</script> SECRET"), 400))
        with pytest.raises(ProviderInvalidRequestError) as info:
            await _provider(recorder).complete(_request())
        assert "provider_code" not in info.value.details

    async def test_unknown_sdk_failures_are_not_retryable(self) -> None:
        import openai

        from ai_agent_engineering.infrastructure.openai_provider import map_error

        error = map_error(openai.OpenAIError("weird"))
        assert type(error) is ProviderError
        assert not error.retryable


class TestLifecycleAndSecrets:
    def test_contract_and_default_client_ownership(self) -> None:
        provider = OpenAIProvider(CONFIG)
        assert isinstance(provider, LLMProvider)
        assert provider._client.max_retries == 0  # runtime owns retries
        assert provider._client.api_key == KEY

    async def test_owned_client_is_closed(self) -> None:
        async with OpenAIProvider(CONFIG) as provider:
            client = provider._client
            assert not client.is_closed()
        assert client.is_closed()

    async def test_injected_client_is_left_open(self) -> None:
        client = AsyncOpenAI(api_key=KEY, max_retries=0, http_client=http_client(_ok([])))
        await OpenAIProvider(CONFIG, client=client).aclose()
        assert not client.is_closed()
        await client.close()

    def test_secrets_are_not_in_representations(self) -> None:
        provider = OpenAIProvider(CONFIG)
        for text in (
            repr(CONFIG),
            str(CONFIG),
            repr(provider),
            str(provider),
            CONFIG.model_dump_json(),
        ):
            assert KEY not in text
        assert ErrorCode.PROVIDER_AUTHENTICATION.value not in repr(provider)

    async def test_auth_error_never_echoes_key_or_body(self) -> None:
        body = openai_error("invalid_api_key", f"Incorrect API key provided: {KEY}")
        with pytest.raises(ProviderAuthenticationError) as info:
            await _provider(Recorder(json_response(body, 401))).complete(_request())
        error = info.value
        dumped = repr(error) + str(error) + error.to_error_info().model_dump_json()
        assert KEY not in dumped
        assert "Incorrect API key" not in dumped
