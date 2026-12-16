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
    """Upper bounds applied to a single agent execution."""

    max_steps: int = Field(default=10, ge=1, le=100)
    max_tool_calls: int = Field(default=20, ge=0, le=500)
    timeout_seconds: float = Field(default=30.0, gt=0, le=3600)
