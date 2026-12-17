"""Anthropic adapter (optional extra: ``pip install 'ai-agent-engineering[anthropic]'``).

Uses the Messages API (``client.messages.create``) with client-defined tools.

Message semantics preserved:

* Leading system messages go to the top-level ``system`` parameter; the API has
  no system role inside ``messages``, so a system message after the first
  non-system message is rejected rather than reinterpreted.
* An assistant turn becomes content blocks: ``thinking``/``redacted_thinking``
  blocks (replayed verbatim from ``Message.provider_state``), then ``text``,
  then ``tool_use``.
* Consecutive tool results are merged into **one** user message of
  ``tool_result`` blocks, as the API requires for parallel tool calls.

Unsupported: streaming, images/documents, server tools, prompt caching
controls, extended-thinking configuration, forced tool choice. Responses
containing any content block other than text, tool_use, thinking or
redacted_thinking are rejected as malformed.

Ownership: the client is built with ``max_retries=0`` so the runtime's retry
policy is the only retry layer; the timeout is passed per request.

Not verified against the live service in this repository: tests exercise the
real SDK serialization and parsing over a mocked HTTP transport only.
"""

from collections.abc import Sequence
from typing import Any, Self

import anthropic
from anthropic import AsyncAnthropic
from anthropic.types import Message as AnthropicMessage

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
    reject_late_system_messages,
    retry_after_seconds,
    safe_code,
    status_details,
)
from ai_agent_engineering.llm import AnthropicConfig, LLMRequest, LLMResponse

PROVIDER_KEY = "anthropic"
_RETRYABLE_STATUSES = frozenset({500, 502, 503, 504, 529})
_QUOTA_ERRORS = (
    anthropic.PaymentRequiredError,
    anthropic.EnforcedSpendLimitReachedError,
    anthropic.ContractSpendLimitReachedError,
    anthropic.RampLimitExceededError,
)
_CONFIGURATION_ERRORS = (
    anthropic.CMEKContextUnavailableError,
    anthropic.CMEKKeyUnreachableError,
    anthropic.CMEKKeyDisabledError,
    anthropic.CMEKKeyNetworkBlockedError,
)


def build_request(request: LLMRequest, config: AnthropicConfig) -> dict[str, Any]:
    """Convert a provider-independent request to ``messages.create`` keyword arguments."""
    system, rest = _split_system(request.messages)
    payload: dict[str, Any] = {
        "model": config.model,
        "max_tokens": request.max_output_tokens or config.default_max_output_tokens,
        "messages": _convert_messages(rest),
    }
    if system:
        payload["system"] = "\n\n".join(system)
    if request.tools:
        payload["tools"] = [_convert_tool(tool) for tool in request.tools]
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
    return {
        "name": tool.name,
        "description": tool.description,
        "input_schema": thaw(tool.input_schema),
    }


def _convert_messages(messages: Sequence[Message]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    index = 0
    while index < len(messages):
        message = messages[index]
        if message.role is MessageRole.USER:
            converted.append({"role": "user", "content": message.content})
        elif message.role is MessageRole.ASSISTANT:
            converted.append({"role": "assistant", "content": _assistant_blocks(message)})
        else:  # consecutive tool results share one user message
            results: list[dict[str, Any]] = []
            while index < len(messages) and messages[index].role is MessageRole.TOOL:
                tool_message = messages[index]
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tool_message.tool_call_id,
                        "content": tool_message.content,
                    }
                )
                index += 1
            converted.append({"role": "user", "content": results})
            continue
        index += 1
    return converted


def _assistant_blocks(message: Message) -> list[dict[str, Any]]:
    state = message.provider_state.get(PROVIDER_KEY, {})
    blocks: list[dict[str, Any]] = [thaw(block) for block in state.get("thinking_blocks", ())]
    if message.content:
        blocks.append({"type": "text", "text": message.content})
    blocks.extend(
        {"type": "tool_use", "id": call.id, "name": call.name, "input": thaw(call.arguments)}
        for call in message.tool_calls
    )
    return blocks


def parse_response(response: AnthropicMessage) -> LLMResponse:
    """Convert a Messages API result; anything off-contract raises a ProviderError."""
    usage, reported = _usage(response)
    known = usage if reported else None
    texts: list[str] = []
    calls: list[ToolCall] = []
    thinking: list[dict[str, Any]] = []
    for block in response.content:
        if block.type == "text":
            texts.append(block.text)
        elif block.type == "tool_use":
            if not isinstance(block.input, dict):
                raise ProviderMalformedResponseError(
                    "tool call input is not an object", usage=known
                )
            calls.append(build_tool_call(block.id, block.name, block.input, known))
        elif block.type in ("thinking", "redacted_thinking"):
            thinking.append(block.model_dump(mode="json", exclude_none=True))
        else:
            raise ProviderMalformedResponseError("unsupported content block type", usage=known)
    stop = _stop_reason(response.stop_reason, bool(calls), known)
    state: dict[str, Any] = {PROVIDER_KEY: {"thinking_blocks": thinking}} if thinking else {}
    try:
        message = Message(
            role=MessageRole.ASSISTANT,
            content="".join(texts),
            tool_calls=tuple(calls),
            provider_state=state,
        )
    except ValueError:
        raise ProviderMalformedResponseError(
            "response contained no usable output", usage=known
        ) from None
    return LLMResponse(message=message, usage=usage, usage_reported=reported, stop_reason=stop)


def _usage(response: AnthropicMessage) -> tuple[TokenUsage, bool]:
    raw = response.usage
    if raw is None:
        return TokenUsage(), False
    prompt = (
        raw.input_tokens
        + (raw.cache_creation_input_tokens or 0)
        + (raw.cache_read_input_tokens or 0)
    )
    return TokenUsage(prompt_tokens=prompt, completion_tokens=raw.output_tokens), True


def _stop_reason(reason: str | None, has_calls: bool, known: TokenUsage | None) -> StopReason:
    if reason == "tool_use":
        if not has_calls:
            raise ProviderMalformedResponseError("tool_use stop without a tool call", usage=known)
        return StopReason.TOOL_USE
    if has_calls:
        raise ProviderMalformedResponseError("tool call without a tool_use stop", usage=known)
    if reason in ("end_turn", "stop_sequence"):
        return StopReason.END_TURN
    if reason == "max_tokens":
        return StopReason.MAX_TOKENS
    if reason == "refusal":
        raise ProviderRefusalError("the model refused the request", usage=known)
    if reason == "model_context_window_exceeded":
        raise ProviderContextLengthError("the response exceeded the context window", usage=known)
    raise ProviderMalformedResponseError("unsupported stop reason", usage=known)


def map_error(exc: anthropic.AnthropicError) -> ProviderError:
    """Classify an SDK exception. Unknown failures are not retryable; bodies are never copied."""
    if isinstance(exc, anthropic.APITimeoutError):
        return ProviderTimeoutError("the request to Anthropic timed out")
    if isinstance(exc, anthropic.APIConnectionError):
        return ProviderConnectionError("could not connect to Anthropic")
    if isinstance(exc, anthropic.APIStatusError):
        return _map_status(exc)
    return ProviderError("Anthropic request failed")


def _error_type(exc: anthropic.APIStatusError) -> str | None:
    body = exc.body
    inner = body.get("error") if isinstance(body, dict) else None
    return safe_code(inner.get("type")) if isinstance(inner, dict) else None


def _map_status(exc: anthropic.APIStatusError) -> ProviderError:
    status = exc.status_code
    details = status_details(status, _error_type(exc))
    if isinstance(exc, _QUOTA_ERRORS):
        return ProviderQuotaError(
            "an Anthropic billing or spend limit was reached", details=details
        )
    if isinstance(exc, _CONFIGURATION_ERRORS):
        return ProviderError(
            "Anthropic reported an encryption-key configuration problem", details=details
        )
    if status == 401:
        return ProviderAuthenticationError("Anthropic rejected the credentials", details=details)
    if status == 403:
        return ProviderPermissionError(
            "Anthropic denied permission for this request", details=details
        )
    if status == 413:
        return ProviderContextLengthError("the request is too large", details=details)
    if status == 400 and "prompt is too long" in str(exc.message).lower():
        return ProviderContextLengthError(
            "the request exceeds the model context window", details=details
        )
    if status in (400, 404, 422):
        return ProviderInvalidRequestError("Anthropic rejected the request", details=details)
    if status == 408:
        return ProviderTimeoutError("Anthropic reported a request timeout", details=details)
    if status == 429:
        return ProviderRateLimitError(
            "Anthropic rate limit reached",
            details=details,
            retry_after_seconds=retry_after_seconds(exc.response.headers),
        )
    if status in _RETRYABLE_STATUSES:
        return ProviderUnavailableError("Anthropic is temporarily unavailable", details=details)
    return ProviderError("Anthropic returned an unexpected error", details=details)


class AnthropicProvider:
    """``LLMProvider`` backed by the Anthropic Messages API.

    Close it with ``await provider.aclose()`` (or ``async with``). A client passed
    in via ``client`` is owned by the caller and is not closed here; it must be
    created with ``max_retries=0`` to keep the runtime the only retry layer.
    """

    def __init__(self, config: AnthropicConfig, *, client: AsyncAnthropic | None = None) -> None:
        self._config = config
        self._owns_client = client is None
        self._client = client or AsyncAnthropic(
            api_key=config.api_key.get_secret_value(), max_retries=0
        )

    def __repr__(self) -> str:
        return f"AnthropicProvider(model={self._config.model!r})"

    async def complete(self, request: LLMRequest) -> LLMResponse:
        payload = build_request(request, self._config)
        try:
            response = await self._client.messages.create(
                **payload, timeout=request.timeout_seconds
            )
        except anthropic.AnthropicError as exc:
            raise map_error(exc) from None
        return parse_response(response)

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.close()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()


__all__ = ["AnthropicProvider", "build_request", "map_error", "parse_response"]
