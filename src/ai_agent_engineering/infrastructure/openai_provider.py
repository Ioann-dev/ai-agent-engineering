"""OpenAI adapter (optional extra: ``pip install 'ai-agent-engineering[openai]'``).

API choice: the **Responses API** (``client.responses.create``). OpenAI recommends
it for new projects, and its migration guide states that Chat Completions does
not support tool calling for reasoning models from GPT-5.4 onward with reasoning
enabled, and that some newer models require Responses for tool calling. The
adapter is stateless (``store=False``): the full conversation is sent each time
and encrypted reasoning items are replayed from ``Message.provider_state``, as
OpenAI documents for stateless use.

Ownership: the adapter builds its client with ``max_retries=0``, so the
runtime's retry policy is the only retry layer. Timeouts are passed per request
from ``LLMRequest.timeout_seconds``.

Not verified against the live service in this repository: tests exercise the
real SDK serialization and parsing over a mocked HTTP transport only.
"""

import json
from collections.abc import Sequence
from typing import Any, Self, cast

import openai
from openai import AsyncOpenAI
from openai.types.responses import Response

from ai_agent_engineering.domain import (
    Message,
    MessageRole,
    StopReason,
    TokenUsage,
    ToolCall,
    ToolDefinition,
    thaw,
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
from ai_agent_engineering.infrastructure._support import (
    build_tool_call,
    parse_arguments,
    reject_late_system_messages,
    retry_after_seconds,
    safe_code,
    status_details,
)
from ai_agent_engineering.llm import LLMRequest, LLMResponse, OpenAIConfig

PROVIDER_KEY = "openai"
_RETRYABLE_STATUSES = frozenset({500, 502, 503, 504})


def build_request(
    request: LLMRequest, model: str, *, reasoning_state: str = "encrypted"
) -> dict[str, Any]:
    """Convert a provider-independent request to ``responses.create`` keyword arguments."""
    system, rest = _split_system(request.messages)
    payload: dict[str, Any] = {
        "model": model,
        "input": _convert_input(rest, replay_reasoning=reasoning_state == "encrypted"),
        "store": False,
    }
    if reasoning_state == "encrypted":
        payload["include"] = ["reasoning.encrypted_content"]
    if system:
        payload["instructions"] = "\n\n".join(system)
    if request.tools:
        payload["tools"] = [_convert_tool(tool) for tool in request.tools]
    if request.max_output_tokens is not None:
        payload["max_output_tokens"] = request.max_output_tokens
    return payload


def _split_system(messages: Sequence[Message]) -> tuple[list[str], Sequence[Message]]:
    index = 0
    while index < len(messages) and messages[index].role is MessageRole.SYSTEM:
        index += 1
    rest = messages[index:]
    if any(m.role is MessageRole.SYSTEM for m in rest):
        raise reject_late_system_messages()
    return [m.content for m in messages[:index]], rest


def _convert_tool(tool: ToolDefinition) -> dict[str, Any]:
    # strict=False is explicit: the Responses API otherwise assumes strict schemas,
    # which the permissive JSON schemas generated from Pydantic models are not.
    return {
        "type": "function",
        "name": tool.name,
        "description": tool.description,
        "parameters": thaw(tool.input_schema),
        "strict": False,
    }


def _convert_input(messages: Sequence[Message], *, replay_reasoning: bool) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for message in messages:
        if message.role is MessageRole.USER:
            items.append({"role": "user", "content": message.content})
        elif message.role is MessageRole.TOOL:
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": message.tool_call_id,
                    "output": message.content,
                }
            )
        else:
            items.extend(_convert_assistant(message, replay_reasoning))
    return items


def _convert_assistant(message: Message, replay_reasoning: bool) -> list[dict[str, Any]]:
    state = message.provider_state.get(PROVIDER_KEY, {})
    stored = state.get("reasoning_items", ()) if replay_reasoning else ()
    items: list[dict[str, Any]] = [thaw(item) for item in stored]
    if message.content:
        items.append({"role": "assistant", "content": message.content})
    items.extend(
        {
            "type": "function_call",
            "call_id": call.id,
            "name": call.name,
            "arguments": json.dumps(thaw(call.arguments), separators=(",", ":")),
        }
        for call in message.tool_calls
    )
    return items


def parse_response(response: Response, *, keep_reasoning: bool = True) -> LLMResponse:
    """Convert a Responses API result; anything off-contract raises a ProviderError."""
    usage, reported = _usage(response)
    known = usage if reported else None
    try:
        return _parse(response, usage, reported, known, keep_reasoning)
    except ProviderError as error:
        if error.usage is None:
            error.usage = known
        raise


def _usage(response: Response) -> tuple[TokenUsage, bool]:
    if response.usage is None:
        return TokenUsage(), False
    return (
        TokenUsage(
            prompt_tokens=response.usage.input_tokens,
            completion_tokens=response.usage.output_tokens,
        ),
        True,
    )


def _parse(
    response: Response,
    usage: TokenUsage,
    reported: bool,
    known: TokenUsage | None,
    keep_reasoning: bool,
) -> LLMResponse:
    truncated = _check_status(response, known)
    reasoning: list[dict[str, Any]] = []
    texts: list[str] = []
    calls: list[ToolCall] = []
    for item in response.output:
        if item.type == "reasoning":
            # Only items that carry encrypted content can be replayed statelessly.
            if keep_reasoning and item.encrypted_content:
                reasoning.append(item.model_dump(mode="json", exclude_none=True))
        elif item.type == "message":
            texts.extend(_message_text(part, known) for part in item.content)
        elif item.type == "function_call":
            arguments = parse_arguments(item.arguments, usage=known)
            calls.append(build_tool_call(item.call_id, item.name, arguments, known))
        else:
            raise ProviderMalformedResponseError("unsupported output item type", usage=known)
    if truncated and calls:
        raise ProviderMalformedResponseError("tool call was cut off", usage=known)
    state: dict[str, Any] = {PROVIDER_KEY: {"reasoning_items": reasoning}} if reasoning else {}
    try:
        message = Message(
            role=MessageRole.ASSISTANT,
            content="".join(texts),
            tool_calls=tuple(calls),
            provider_state=state,
        )
    except ValueError:
        raise ProviderMalformedResponseError("response contained no usable output") from None
    stop = (
        StopReason.MAX_TOKENS
        if truncated
        else StopReason.TOOL_USE
        if calls
        else StopReason.END_TURN
    )
    return LLMResponse(message=message, usage=usage, usage_reported=reported, stop_reason=stop)


def _check_status(response: Response, known: TokenUsage | None) -> bool:
    """Return True for an output-token truncation; raise for every other non-success."""
    status = response.status
    if status == "completed":
        return False
    if status == "incomplete":
        reason = response.incomplete_details.reason if response.incomplete_details else None
        if reason == "max_output_tokens":
            return True
        if reason == "content_filter":
            raise ProviderRefusalError("the response was blocked by a content filter", usage=known)
        raise ProviderError("the response was incomplete", usage=known)
    if status == "failed":
        code = response.error.code if response.error else None
        details = status_details(None, code)
        if code == "server_error":
            raise ProviderUnavailableError(
                "the provider reported a server error", details=details, usage=known
            )
        if code == "rate_limit_exceeded":
            raise ProviderRateLimitError(
                "the provider reported a rate limit", details=details, usage=known
            )
        raise ProviderError("the provider reported a failed response", details=details, usage=known)
    raise ProviderMalformedResponseError("unexpected response status", usage=known)


def _message_text(part: Any, known: TokenUsage | None) -> str:
    if part.type == "output_text":
        return cast("str", part.text)
    if part.type == "refusal":
        raise ProviderRefusalError("the model refused the request", usage=known)
    raise ProviderMalformedResponseError("unsupported message content type", usage=known)


def map_error(exc: openai.OpenAIError) -> ProviderError:
    """Classify an SDK exception. Unknown failures are not retryable; bodies are never copied."""
    if isinstance(exc, openai.APITimeoutError):
        return ProviderTimeoutError("the request to OpenAI timed out")
    if isinstance(exc, openai.APIConnectionError):
        return ProviderConnectionError("could not connect to OpenAI")
    if isinstance(exc, openai.APIStatusError):
        return _map_status(exc)
    return ProviderError("OpenAI request failed")


def _map_status(exc: openai.APIStatusError) -> ProviderError:
    status = exc.status_code
    code = safe_code(getattr(exc, "code", None))
    details = status_details(status, code)
    if status == 401:
        return ProviderAuthenticationError("OpenAI rejected the credentials", details=details)
    if status == 403:
        return ProviderPermissionError("OpenAI denied permission for this request", details=details)
    if status in (400, 422) and code == "context_length_exceeded":
        return ProviderContextLengthError(
            "the request exceeds the model context window", details=details
        )
    if status == 413:
        return ProviderContextLengthError("the request is too large", details=details)
    if status in (400, 404, 422):
        return ProviderInvalidRequestError("OpenAI rejected the request", details=details)
    if status == 408:
        return ProviderTimeoutError("OpenAI reported a request timeout", details=details)
    if status == 429:
        if code == "insufficient_quota":
            return ProviderQuotaError("the OpenAI quota is exhausted", details=details)
        return ProviderRateLimitError(
            "OpenAI rate limit reached",
            details=details,
            retry_after_seconds=retry_after_seconds(exc.response.headers),
        )
    if status in _RETRYABLE_STATUSES:
        # OpenAI documents Retry-After on 503 (temporary overload) as well as on 429.
        return ProviderUnavailableError(
            "OpenAI is temporarily unavailable",
            details=details,
            retry_after_seconds=retry_after_seconds(exc.response.headers)
            if status == 503
            else None,
        )
    return ProviderError("OpenAI returned an unexpected error", details=details)


class OpenAIProvider:
    """``LLMProvider`` backed by the OpenAI Responses API.

    Close it with ``await provider.aclose()`` (or ``async with``). A client passed
    in via ``client`` is owned by the caller and is not closed here; it must be
    created with ``max_retries=0`` to keep the runtime the only retry layer.
    """

    def __init__(self, config: OpenAIConfig, *, client: AsyncOpenAI | None = None) -> None:
        self._model = config.model
        self._reasoning_state = config.reasoning_state
        self._owns_client = client is None
        self._client = client or AsyncOpenAI(
            api_key=config.api_key.get_secret_value(), max_retries=0
        )

    def __repr__(self) -> str:
        return f"OpenAIProvider(model={self._model!r})"

    async def complete(self, request: LLMRequest) -> LLMResponse:
        payload = build_request(request, self._model, reasoning_state=self._reasoning_state)
        try:
            response = await self._client.responses.create(
                **payload, timeout=request.timeout_seconds
            )
        except openai.OpenAIError as exc:
            raise map_error(exc) from None
        return parse_response(response, keep_reasoning=self._reasoning_state == "encrypted")

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.close()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()


__all__ = ["OpenAIProvider", "build_request", "map_error", "parse_response"]
