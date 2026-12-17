"""Validated runtime configuration loaded from environment variables."""

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from ai_agent_engineering.context import ContextManager
from ai_agent_engineering.domain import ExecutionLimits
from ai_agent_engineering.exceptions import ConfigurationError
from ai_agent_engineering.llm.config import MODEL_ID_PATTERN
from ai_agent_engineering.memory import InMemorySessionStore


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
    llm_provider: Literal["fake", "openai", "anthropic"] = "fake"
    """``fake`` is the default; the others must be selected explicitly and configured."""
    openai_api_key: SecretStr | None = Field(default=None, min_length=1)
    openai_model: str | None = Field(default=None, pattern=MODEL_ID_PATTERN)
    openai_reasoning_state: Literal["encrypted", "none"] = "encrypted"
    anthropic_api_key: SecretStr | None = Field(default=None, min_length=1)
    anthropic_model: str | None = Field(default=None, pattern=MODEL_ID_PATTERN)
    max_steps: int = Field(default=10, ge=1, le=100)
    max_tool_calls: int = Field(default=20, ge=0, le=500)
    request_timeout_seconds: float = Field(default=30.0, gt=0, le=3600)
    max_provider_requests: int = Field(default=20, ge=1, le=500)
    max_provider_retries: int = Field(default=2, ge=0, le=10)
    max_total_tokens: int = Field(default=100_000, ge=1, le=100_000_000)
    provider_timeout_seconds: float = Field(default=30.0, gt=0, le=3600)
    tool_timeout_seconds: float = Field(default=10.0, gt=0, le=3600)
    max_output_tokens: int = Field(default=4096, ge=1, le=10_000_000)
    require_usage_reporting: bool = False
    max_response_bytes: int = Field(default=262_144, ge=1024, le=16_777_216)
    max_context_messages: int | None = Field(default=None, ge=1)
    max_context_tokens: int | None = Field(default=None, ge=1)
    session_max_sessions: int = Field(default=1000, ge=1)
    session_max_messages: int = Field(default=500, ge=1)
    session_ttl_seconds: float | None = Field(default=3600.0, gt=0)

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
            max_output_tokens=self.max_output_tokens,
            require_usage_reporting=self.require_usage_reporting,
            max_response_bytes=self.max_response_bytes,
        )

    def context_manager(self) -> ContextManager:
        return ContextManager(
            max_messages=self.max_context_messages, max_context_tokens=self.max_context_tokens
        )

    def session_store(self) -> InMemorySessionStore:
        return InMemorySessionStore(
            max_sessions=self.session_max_sessions,
            max_messages_per_session=self.session_max_messages,
            ttl_seconds=self.session_ttl_seconds,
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
