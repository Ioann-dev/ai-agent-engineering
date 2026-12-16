"""Backoff schedule for provider retries."""

from pydantic import Field

from ai_agent_engineering.domain.base import DomainModel


class RetryPolicy(DomainModel):
    """Bounded exponential backoff without jitter (deterministic by design).

    How many retries are allowed is a limit (``ExecutionLimits.max_provider_retries``);
    this model only decides how long to wait.
    """

    initial_delay_seconds: float = Field(default=0.5, ge=0, le=60)
    multiplier: float = Field(default=2.0, ge=1, le=10)
    max_delay_seconds: float = Field(default=8.0, ge=0, le=300)

    def delay_for(self, retry_number: int) -> float:
        """Delay before retry ``retry_number`` (1-based)."""
        raw = self.initial_delay_seconds * self.multiplier ** (retry_number - 1)
        return min(raw, self.max_delay_seconds)
