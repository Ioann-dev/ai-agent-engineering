"""Structured result of one agent execution."""

from typing import Self

from pydantic import Field, model_validator

from ai_agent_engineering.domain.base import DomainModel
from ai_agent_engineering.domain.enums import ExecutionStatus, TerminationReason
from ai_agent_engineering.domain.execution import AgentResponse
from ai_agent_engineering.domain.messages import Message
from ai_agent_engineering.domain.tools import ToolResult
from ai_agent_engineering.domain.usage import TokenUsage


class ExecutionStats(DomainModel):
    """Counters describing the work an execution performed."""

    steps: int = Field(ge=0)
    provider_requests: int = Field(ge=0)
    provider_retries: int = Field(ge=0)
    tool_calls_attempted: int = Field(ge=0)
    tool_calls_succeeded: int = Field(ge=0)
    tool_calls_failed: int = Field(ge=0)
    tool_calls_denied: int = Field(ge=0)
    elapsed_seconds: float = Field(ge=0)
    responses_without_usage: int = Field(default=0, ge=0)
    """Provider responses that reported no token usage (not counted, never estimated)."""


class ExecutionReport(DomainModel):
    """Everything a caller needs to know about a finished execution.

    ``transcript`` and ``tool_results`` contain the caller's own data (prompts,
    tool outputs); they are returned to the caller but never written to traces.
    """

    execution_id: str = Field(min_length=1)
    request_id: str = Field(min_length=1)
    status: ExecutionStatus
    termination_reason: TerminationReason
    response: AgentResponse
    stats: ExecutionStats
    usage: TokenUsage
    transcript: tuple[Message, ...]
    tool_results: tuple[ToolResult, ...] = ()

    @model_validator(mode="after")
    def _consistent_outcome(self) -> Self:
        if not self.status.is_terminal:
            raise ValueError("a report must describe a terminal status")
        if self.termination_reason.status is not self.status:
            raise ValueError("termination reason does not match status")
        if self.response.status is not self.status:
            raise ValueError("response status does not match report status")
        return self
