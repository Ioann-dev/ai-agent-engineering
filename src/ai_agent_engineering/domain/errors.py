"""Structured error information carried inside domain models."""

from pydantic import Field

from ai_agent_engineering.domain.base import DomainModel
from ai_agent_engineering.domain.enums import ErrorCode
from ai_agent_engineering.domain.frozen import FrozenStrMap


class ErrorInfo(DomainModel):
    """Serializable description of a failure.

    Messages must never contain secrets or raw configuration values.
    """

    code: ErrorCode
    message: str = Field(min_length=1, max_length=2000)
    retryable: bool = False
    details: FrozenStrMap = Field(default_factory=dict, validate_default=True)
