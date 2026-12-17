"""Typed exceptions shared across the project.

Exception messages must never include secrets or raw configuration values.
"""

from ai_agent_engineering.domain.enums import ErrorCode
from ai_agent_engineering.domain.errors import ErrorInfo
from ai_agent_engineering.domain.report import ExecutionReport
from ai_agent_engineering.domain.usage import TokenUsage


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
    """An LLM provider failed to produce a response.

    Not retryable by default: only failures known to be transient set
    ``retryable``. ``usage`` carries tokens the provider reported for the failed
    attempt, when it reported any, so the runtime can still account for them.
    """

    code = ErrorCode.PROVIDER

    def __init__(
        self,
        message: str,
        *,
        details: dict[str, str] | None = None,
        retryable: bool | None = None,
        usage: TokenUsage | None = None,
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(message, details=details, retryable=retryable)
        self.usage = usage
        self.retry_after_seconds = retry_after_seconds
        """Server-requested minimum wait (a floor), from a documented ``Retry-After`` header."""


class ProviderTimeoutError(ProviderError):
    code = ErrorCode.PROVIDER_TIMEOUT
    retryable = True


class ProviderRateLimitError(ProviderError):
    code = ErrorCode.PROVIDER_RATE_LIMITED
    retryable = True


class ProviderUnavailableError(ProviderError):
    """Temporary provider-side failure (for example HTTP 500/502/503/504/529)."""

    code = ErrorCode.PROVIDER_UNAVAILABLE
    retryable = True


class ProviderConnectionError(ProviderError):
    """The request could not reach the provider (DNS, TLS, connection reset)."""

    code = ErrorCode.PROVIDER_CONNECTION
    retryable = True


class ProviderQuotaError(ProviderError):
    """Billing, quota or spend limit reached. Waiting does not help."""

    code = ErrorCode.PROVIDER_QUOTA


class ProviderPermissionError(ProviderError):
    code = ErrorCode.PROVIDER_PERMISSION


class ProviderContextLengthError(ProviderError):
    code = ErrorCode.PROVIDER_CONTEXT_LENGTH


class ProviderMalformedResponseError(ProviderError):
    """The response violated the documented schema or tool-call contract."""

    code = ErrorCode.PROVIDER_MALFORMED_RESPONSE


class ProviderRefusalError(ProviderError):
    """The provider declined to answer (safety refusal or content filter)."""

    code = ErrorCode.PROVIDER_REFUSAL


class ToolNotFoundError(AgentEngineeringError):
    code = ErrorCode.TOOL_NOT_FOUND


class DuplicateToolError(AgentEngineeringError):
    code = ErrorCode.TOOL_DUPLICATE


class ToolValidationError(AgentEngineeringError):
    code = ErrorCode.TOOL_VALIDATION


class ToolExecutionError(AgentEngineeringError):
    """A tool failed. Its message is **not** shown to the model or caller.

    Raise ``PublicToolError`` for failures whose message is safe to expose.
    """

    code = ErrorCode.TOOL_EXECUTION

    def to_error_info(self) -> ErrorInfo:
        return ErrorInfo(code=self.code, message="tool execution failed")


class PublicToolError(ToolExecutionError):
    """A tool failure whose message the tool author guarantees is safe to show the model."""

    def to_error_info(self) -> ErrorInfo:
        return AgentEngineeringError.to_error_info(self)


class ConversationStructureError(AgentEngineeringError):
    """Messages violate conversation rules (for example a tool call without a result)."""

    code = ErrorCode.INVALID_CONVERSATION


class ContextBudgetExceededError(AgentEngineeringError):
    """The mandatory part of a conversation does not fit the context limits."""

    code = ErrorCode.CONTEXT_LIMIT


class SessionError(AgentEngineeringError):
    """Base class for session store failures."""

    code = ErrorCode.SESSION_INVALID


class SessionNotFoundError(SessionError):
    """Unknown, deleted or expired session."""

    code = ErrorCode.SESSION_NOT_FOUND


class SessionExistsError(SessionError):
    code = ErrorCode.SESSION_CONFLICT


class VersionConflictError(SessionError):
    """The session changed since it was read; the caller's write was not applied."""

    code = ErrorCode.SESSION_CONFLICT


class SessionLimitError(SessionError):
    code = ErrorCode.SESSION_LIMIT


class ConversationPersistenceError(AgentEngineeringError):
    """The agent finished but its turn could not be stored. The execution report is attached."""

    code = ErrorCode.SESSION_CONFLICT

    def __init__(self, message: str, *, report: ExecutionReport, cause_code: ErrorCode) -> None:
        super().__init__(message, details={"cause": cause_code.value})
        self.report = report
        self.code = cause_code


class ProviderAuthenticationError(ProviderError):
    """Credentials were rejected. Never retried."""

    code = ErrorCode.PROVIDER_AUTHENTICATION


class ProviderInvalidRequestError(ProviderError):
    """The provider rejected the request as malformed. Never retried."""

    code = ErrorCode.PROVIDER_INVALID_REQUEST


class InvalidStateTransitionError(AgentEngineeringError):
    code = ErrorCode.INVALID_STATE


class WorkflowValidationError(AgentEngineeringError):
    """A workflow or agent definition is invalid. ``problems`` lists every issue found."""

    code = ErrorCode.WORKFLOW_INVALID

    def __init__(self, problems: list[str]) -> None:
        super().__init__(
            f"invalid definition: {len(problems)} problem(s)", details={"first": problems[0]}
        )
        self.problems = tuple(problems)


class DuplicateRegistrationError(AgentEngineeringError):
    code = ErrorCode.REGISTRY_DUPLICATE


class UnknownIdentifierError(AgentEngineeringError):
    code = ErrorCode.REGISTRY_NOT_FOUND


class TaskNotFoundError(AgentEngineeringError):
    """Unknown, evicted or expired task."""

    code = ErrorCode.TASK_NOT_FOUND


class TaskCapacityError(AgentEngineeringError):
    code = ErrorCode.TASK_CAPACITY


class TaskManagerClosedError(AgentEngineeringError):
    code = ErrorCode.TASK_CAPACITY


class SessionBusyError(SessionError):
    """Another execution currently holds this session."""

    code = ErrorCode.SESSION_CONFLICT
