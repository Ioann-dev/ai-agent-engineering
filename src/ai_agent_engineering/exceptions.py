"""Typed exceptions shared across the project.

Exception messages must never include secrets or raw configuration values.
"""

from ai_agent_engineering.domain.enums import ErrorCode
from ai_agent_engineering.domain.errors import ErrorInfo


class AgentEngineeringError(Exception):
    """Base class for all project errors."""

    code: ErrorCode
    retryable: bool = False

    def __init__(
        self,
        message: str,
        *,
        details: dict[str, str] | None = None,
        retryable: bool | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.details = dict(details or {})
        if retryable is not None:
            self.retryable = retryable

    def to_error_info(self) -> ErrorInfo:
        """Convert to the serializable domain representation."""
        return ErrorInfo(
            code=self.code,
            message=self.message,
            retryable=self.retryable,
            details=self.details,
        )


class ConfigurationError(AgentEngineeringError):
    code = ErrorCode.CONFIGURATION


class ProviderError(AgentEngineeringError):
    """An LLM provider failed to produce a response."""

    code = ErrorCode.PROVIDER
    retryable = True


class ProviderTimeoutError(ProviderError):
    code = ErrorCode.PROVIDER_TIMEOUT


class ToolNotFoundError(AgentEngineeringError):
    code = ErrorCode.TOOL_NOT_FOUND


class DuplicateToolError(AgentEngineeringError):
    code = ErrorCode.TOOL_DUPLICATE


class ToolValidationError(AgentEngineeringError):
    code = ErrorCode.TOOL_VALIDATION


class ToolExecutionError(AgentEngineeringError):
    """A tool raised while running. Tools may raise this to report expected failures."""

    code = ErrorCode.TOOL_EXECUTION


class ProviderAuthenticationError(ProviderError):
    """Credentials were rejected. Never retried."""

    retryable = False


class ProviderInvalidRequestError(ProviderError):
    """The provider rejected the request as malformed. Never retried."""

    retryable = False


class InvalidStateTransitionError(AgentEngineeringError):
    code = ErrorCode.INVALID_STATE
