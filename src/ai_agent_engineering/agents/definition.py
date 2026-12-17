"""Agent definitions: trusted, immutable, application-supplied configuration."""

from pydantic import Field, field_validator

from ai_agent_engineering.domain import (
    ErrorInfo,
    ExecutionLimits,
    ExecutionStats,
    ExecutionStatus,
    TerminationReason,
    TokenUsage,
)
from ai_agent_engineering.domain.base import DomainModel
from ai_agent_engineering.domain.tools import TOOL_NAME_PATTERN

AGENT_ID_PATTERN = r"^[a-z][a-z0-9_-]{0,47}$"


class AgentDefinition(DomainModel):
    """One specialized agent.

    Definitions come from trusted application code or configuration. Neither a
    model nor an API client can create or alter one. ``allowed_tools`` is the
    agent's complete tool permission set: the model is offered only these tools
    and the policy denies everything else. Side-effecting tools in the set still
    need approval from a trusted handler, which defaults to denying.
    """

    id: str = Field(pattern=AGENT_ID_PATTERN)
    name: str = Field(min_length=1, max_length=80)
    description: str = Field(min_length=1, max_length=300)
    instructions: str = Field(min_length=1, max_length=4000)
    """Trusted system instructions for this role. Never mixed with untrusted data."""
    allowed_tools: tuple[str, ...] = ()
    limits: ExecutionLimits = Field(default_factory=ExecutionLimits)
    provider: str = Field(default="default", pattern=r"^[a-z][a-z0-9_-]{0,47}$")
    """Key passed to the executor's provider factory; credentials never live here."""

    @field_validator("allowed_tools")
    @classmethod
    def _valid_unique_tools(cls, tools: tuple[str, ...]) -> tuple[str, ...]:
        import re

        if len(set(tools)) != len(tools):
            raise ValueError("allowed_tools must not contain duplicates")
        if any(re.fullmatch(TOOL_NAME_PATTERN, name) is None for name in tools):
            raise ValueError("allowed_tools contains an invalid tool name")
        return tuple(sorted(tools))


class AgentTask(DomainModel):
    """Typed input to one agent invocation (untrusted text)."""

    task: str = Field(min_length=1, max_length=32000)


class AgentResult(DomainModel):
    """Typed output of one agent invocation.

    ``output`` is model-generated and therefore **untrusted data**. Transcripts,
    tool results and provider state are deliberately not part of this model.
    """

    agent_id: str
    execution_id: str
    correlation_id: str | None = None
    status: ExecutionStatus
    termination_reason: TerminationReason
    output: str | None = None
    error: ErrorInfo | None = None
    usage: TokenUsage
    stats: ExecutionStats
