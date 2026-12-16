"""Validated provider configuration. API keys are ``SecretStr`` and never appear in reprs."""

from pydantic import Field, SecretStr

from ai_agent_engineering.domain.base import DomainModel

MODEL_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._:/@-]{0,127}$"
"""Model identifiers are configuration, never hardcoded. Only the shape is validated."""


class OpenAIConfig(DomainModel):
    api_key: SecretStr = Field(min_length=1)
    model: str = Field(pattern=MODEL_ID_PATTERN)


class AnthropicConfig(DomainModel):
    api_key: SecretStr = Field(min_length=1)
    model: str = Field(pattern=MODEL_ID_PATTERN)
    default_max_output_tokens: int = Field(default=1024, ge=1, le=10_000_000)
    """Used only when a request sets no limit; the Messages API requires ``max_tokens``."""
