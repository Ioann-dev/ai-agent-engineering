"""Deterministic scripted LLM provider for local development and tests."""

from collections import deque
from collections.abc import Iterable, Sequence
from typing import Any

from ai_agent_engineering.domain import Message, TokenUsage, ToolCall
from ai_agent_engineering.exceptions import ProviderError
from ai_agent_engineering.llm import LLMRequest, LLMResponse

FakeStep = LLMResponse | ProviderError


def _estimate_tokens(text: str) -> int:
    return len(text.split())


def text_response(content: str) -> LLMResponse:
    """Build a plain-text response; completion tokens are counted as words."""
    return LLMResponse(
        message=Message.assistant(content),
        usage=TokenUsage(completion_tokens=_estimate_tokens(content)),
    )


def tool_call_response(call_id: str, name: str, arguments: dict[str, Any]) -> LLMResponse:
    """Build a response that requests a single tool call."""
    call = ToolCall(id=call_id, name=name, arguments=arguments)
    return LLMResponse(message=Message.assistant(tool_calls=(call,)))


def tool_calls_response(calls: Sequence[ToolCall]) -> LLMResponse:
    """Build a response that requests several tool calls, in the given order."""
    return LLMResponse(message=Message.assistant(tool_calls=tuple(calls)))


class FakeLLMProvider:
    """Replays a fixed script of responses and failures, one per ``complete`` call.

    Each step is either an ``LLMResponse`` (returned, with prompt tokens counted
    as words in the request) or a ``ProviderError`` (raised). Requests are
    recorded in ``requests`` for assertions. When the script is exhausted a
    ``ProviderError`` is raised, so tests fail loudly instead of looping.
    """

    def __init__(self, script: Iterable[FakeStep]) -> None:
        self._script: deque[FakeStep] = deque(script)
        self.requests: list[LLMRequest] = []

    @property
    def remaining(self) -> int:
        return len(self._script)

    async def complete(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        if not self._script:
            raise ProviderError("fake provider script exhausted", retryable=False)
        step = self._script.popleft()
        if isinstance(step, ProviderError):
            raise step
        prompt_tokens = sum(_estimate_tokens(m.content) for m in request.messages)
        usage = TokenUsage(
            prompt_tokens=prompt_tokens, completion_tokens=step.usage.completion_tokens
        )
        return step.model_copy(update={"usage": usage})
