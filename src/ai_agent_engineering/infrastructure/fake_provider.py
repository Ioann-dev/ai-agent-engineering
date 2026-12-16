"""Deterministic scripted LLM provider for local development and tests."""

from collections import deque
from collections.abc import Iterable, Sequence
from typing import Any

from ai_agent_engineering.domain import Message, MessageRole, TokenUsage, ToolCall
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
        self._steps: tuple[FakeStep, ...] = tuple(script)
        self._script: deque[FakeStep] = deque(self._steps)
        self.requests: list[LLMRequest] = []

    def fork(self) -> "FakeLLMProvider":
        """A new provider that replays the *original* script from the start.

        One instance is consumed by one execution. For concurrent or repeated
        executions, give each its own fork so scripts and recorded requests are
        never shared.
        """
        return FakeLLMProvider(self._steps)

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
        if not step.usage_reported:
            return step
        prompt_tokens = sum(_estimate_tokens(m.content) for m in request.messages)
        usage = TokenUsage(
            prompt_tokens=prompt_tokens, completion_tokens=step.usage.completion_tokens
        )
        return step.model_copy(update={"usage": usage})


class EchoLLMProvider:
    """Stateless deterministic provider that needs no script.

    It answers with a canned sentence quoting the latest user message and the
    number of user messages it can see, which makes conversation memory visible
    in demonstrations. Responses are simulated, not model inference. Being
    stateless, one instance is safe to share between concurrent executions.
    """

    async def complete(self, request: LLMRequest) -> LLMResponse:
        users = [m.content for m in request.messages if m.role is MessageRole.USER]
        latest = users[-1] if users else ""
        quoted = latest if len(latest) <= 80 else latest[:77] + "..."
        text = f"[simulated reply] You said: {quoted!r}. I can see {len(users)} user message(s)."
        prompt_tokens = sum(_estimate_tokens(m.content) for m in request.messages)
        return LLMResponse(
            message=Message.assistant(text),
            usage=TokenUsage(prompt_tokens=prompt_tokens, completion_tokens=_estimate_tokens(text)),
        )
