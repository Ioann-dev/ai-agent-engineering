"""Agent request, response and execution context."""

from typing import Self
from uuid import uuid4

from pydantic import Field, model_validator

from ai_agent_engineering.domain.base import DomainModel
from ai_agent_engineering.domain.enums import ExecutionStatus
from ai_agent_engineering.domain.errors import ErrorInfo
from ai_agent_engineering.domain.frozen import FrozenStrMap
from ai_agent_engineering.domain.messages import Message
from ai_agent_engineering.domain.usage import ExecutionLimits, TokenUsage


class ExecutionContext(DomainModel):
    """Per-execution metadata and limits."""

    request_id: str = Field(default_factory=lambda: uuid4().hex, min_length=1, max_length=128)
    limits: ExecutionLimits = Field(default_factory=ExecutionLimits)
    metadata: FrozenStrMap = Field(default_factory=dict, validate_default=True)


class AgentRequest(DomainModel):
    """Input to an agent."""

    messages: tuple[Message, ...] = Field(min_length=1)
    context: ExecutionContext = Field(default_factory=ExecutionContext)


class AgentResponse(DomainModel):
    """Output of an agent.

    A succeeded response carries a message and no error. Any other terminal
    status carries an error.
    """

    request_id: str = Field(min_length=1, max_length=128)
    status: ExecutionStatus
    message: Message | None = None
    usage: TokenUsage = Field(default_factory=TokenUsage)
    error: ErrorInfo | None = None

    @model_validator(mode="after")
    def _check_status_consistency(self) -> Self:
        if self.status is ExecutionStatus.SUCCEEDED:
            if self.message is None or self.error is not None:
                raise ValueError("a succeeded response requires a message and no error")
        elif self.status.is_terminal and self.error is None:
            raise ValueError(f"a '{self.status}' response requires an error")
        return self
