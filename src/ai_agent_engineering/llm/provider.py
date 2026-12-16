"""Asynchronous LLM provider contract."""

from typing import Protocol, Self, runtime_checkable

from pydantic import Field, model_validator

from ai_agent_engineering.domain import Message, MessageRole, TokenUsage, ToolDefinition
from ai_agent_engineering.domain.base import DomainModel


class LLMRequest(DomainModel):
    """A single completion request."""

    messages: tuple[Message, ...] = Field(min_length=1)
    tools: tuple[ToolDefinition, ...] = ()
    timeout_seconds: float = Field(default=30.0, gt=0, le=3600)


class LLMResponse(DomainModel):
    """A completion result. ``message`` is always an assistant message."""

    message: Message
    usage: TokenUsage = Field(default_factory=TokenUsage)

    @model_validator(mode="after")
    def _message_is_from_assistant(self) -> Self:
        if self.message.role is not MessageRole.ASSISTANT:
            raise ValueError("a provider response must contain an assistant message")
        return self


@runtime_checkable
class LLMProvider(Protocol):
    """Contract implemented by every LLM backend.

    Implementations raise ``ProviderError`` (or a subclass) on failure.
    """

    async def complete(self, request: LLMRequest) -> LLMResponse: ...
