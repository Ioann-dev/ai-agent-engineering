"""Conversation messages."""

from typing import Self

from pydantic import Field, model_validator

from ai_agent_engineering.domain.base import DomainModel
from ai_agent_engineering.domain.enums import MessageRole
from ai_agent_engineering.domain.frozen import FrozenJsonObject
from ai_agent_engineering.domain.tools import ToolCall


class Message(DomainModel):
    """A single message in a conversation.

    Rules: assistant messages need content or tool calls; every other role
    needs content; only assistants may carry tool calls; tool messages must
    reference the call they answer.
    """

    role: MessageRole
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = Field(default=None, min_length=1, max_length=128)
    provider_state: FrozenJsonObject = Field(default_factory=dict, validate_default=True)
    """Opaque, JSON-only data a provider adapter needs to replay this assistant
    turn faithfully (for example encrypted reasoning items). Keyed by provider
    name. Never interpreted by the core, never sent to another provider, and
    never contains SDK objects. Treat as sensitive."""

    @model_validator(mode="after")
    def _check_role_rules(self) -> Self:
        if self.tool_calls and self.role is not MessageRole.ASSISTANT:
            raise ValueError("only assistant messages may contain tool calls")
        if self.provider_state and self.role is not MessageRole.ASSISTANT:
            raise ValueError("only assistant messages may carry provider state")
        if self.role is MessageRole.TOOL:
            if self.tool_call_id is None:
                raise ValueError("tool messages require 'tool_call_id'")
        elif self.tool_call_id is not None:
            raise ValueError("'tool_call_id' is only valid on tool messages")
        has_content = bool(self.content.strip())
        if not has_content and not (self.role is MessageRole.ASSISTANT and self.tool_calls):
            raise ValueError("message content must not be empty")
        return self

    @classmethod
    def system(cls, content: str) -> Self:
        return cls(role=MessageRole.SYSTEM, content=content)

    @classmethod
    def user(cls, content: str) -> Self:
        return cls(role=MessageRole.USER, content=content)

    @classmethod
    def assistant(cls, content: str = "", tool_calls: tuple[ToolCall, ...] = ()) -> Self:
        return cls(role=MessageRole.ASSISTANT, content=content, tool_calls=tool_calls)

    @classmethod
    def tool(cls, tool_call_id: str, content: str) -> Self:
        return cls(role=MessageRole.TOOL, content=content, tool_call_id=tool_call_id)
