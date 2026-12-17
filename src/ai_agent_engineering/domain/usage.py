"""Token usage and execution limits."""

from typing import Self

from pydantic import Field

from ai_agent_engineering.domain.base import DomainModel


class TokenUsage(DomainModel):
    """Token counts for one or more LLM calls."""

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def __add__(self, other: Self) -> Self:
        return type(self)(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
        )


class ExecutionLimits(DomainModel):
    """Upper bounds applied to a single agent execution.

    ``max_steps`` counts model round trips; ``max_tool_calls`` counts attempted
    tool calls, including rejected ones.
    """

    max_steps: int = Field(default=10, ge=1, le=100)
    max_tool_calls: int = Field(default=20, ge=0, le=500)
    timeout_seconds: float = Field(default=30.0, gt=0, le=3600)
    """Overall execution deadline."""
    max_provider_requests: int = Field(default=20, ge=1, le=500)
    """Provider attempts per execution, retries included."""
    max_provider_retries: int = Field(default=2, ge=0, le=10)
    """Retries allowed per provider request (each retry also uses request budget)."""
    max_total_tokens: int = Field(default=100_000, ge=1, le=100_000_000)
    """Cumulative provider-reported tokens. Retrospective: checked after each response."""
    provider_timeout_seconds: float = Field(default=30.0, gt=0, le=3600)
    tool_timeout_seconds: float = Field(default=10.0, gt=0, le=3600)
    require_usage_reporting: bool = False
    """Strict accounting: a response without provider-reported usage ends the execution instead
    of silently escaping the token budget. Failed attempts that report no usage are not charged."""
    max_response_bytes: int = Field(default=262_144, ge=1024, le=16_777_216)
    """Upper bound on one model response (text plus serialized tool-call arguments)."""
    max_output_tokens: int = Field(default=4096, ge=1, le=10_000_000)
    """Upper bound requested for one response; reduced to fit the remaining token budget."""
    max_tool_input_bytes: int = Field(default=16_384, ge=2, le=1_048_576)
    max_tool_output_bytes: int = Field(default=65_536, ge=2, le=1_048_576)
