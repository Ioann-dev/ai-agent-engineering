"""Validated runtime configuration loaded from environment variables."""

from pathlib import Path
from typing import Literal

from pydantic import Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from ai_agent_engineering.domain import ExecutionLimits
from ai_agent_engineering.exceptions import ConfigurationError


class Settings(BaseSettings):
    """Application settings. Every field has a safe default and an ``AGENT_`` env prefix."""

    model_config = SettingsConfigDict(
        env_prefix="AGENT_",
        env_file=".env",
        extra="ignore",
        frozen=True,
    )

    environment: Literal["development", "test", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    llm_provider: Literal["fake"] = "fake"
    max_steps: int = Field(default=10, ge=1, le=100)
    max_tool_calls: int = Field(default=20, ge=0, le=500)
    request_timeout_seconds: float = Field(default=30.0, gt=0, le=3600)
    max_provider_requests: int = Field(default=20, ge=1, le=500)
    max_provider_retries: int = Field(default=2, ge=0, le=10)
    max_total_tokens: int = Field(default=100_000, ge=1, le=100_000_000)
    provider_timeout_seconds: float = Field(default=30.0, gt=0, le=3600)
    tool_timeout_seconds: float = Field(default=10.0, gt=0, le=3600)

    def execution_limits(self) -> ExecutionLimits:
        return ExecutionLimits(
            max_steps=self.max_steps,
            max_tool_calls=self.max_tool_calls,
            timeout_seconds=self.request_timeout_seconds,
            max_provider_requests=self.max_provider_requests,
            max_provider_retries=self.max_provider_retries,
            max_total_tokens=self.max_total_tokens,
            provider_timeout_seconds=self.provider_timeout_seconds,
            tool_timeout_seconds=self.tool_timeout_seconds,
        )


def load_settings(env_file: str | Path | None = ".env") -> Settings:
    """Load settings, raising ``ConfigurationError`` on invalid values.

    The error names the offending variables but never echoes their values.
    """
    try:
        return Settings(_env_file=env_file)
    except ValidationError as exc:
        problems = sorted(
            f"{Settings.model_config['env_prefix']}{'.'.join(str(p) for p in err['loc'])}".upper()
            for err in exc.errors()
        )
        raise ConfigurationError(
            "Invalid configuration for: " + ", ".join(problems),
            details={"invalid": ",".join(problems)},
        ) from None
