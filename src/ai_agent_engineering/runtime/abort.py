"""Internal control-flow signal used to end an execution deliberately."""

from ai_agent_engineering.domain import ErrorCode, ErrorInfo, TerminationReason


class ExecutionAborted(Exception):  # noqa: N818 - control-flow signal, not an error type
    """Raised inside the runtime to terminate with a specific reason and sanitized error."""

    def __init__(
        self,
        reason: TerminationReason,
        code: ErrorCode,
        message: str,
        *,
        retryable: bool = False,
        details: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.error = ErrorInfo(
            code=code, message=message, retryable=retryable, details=details or {}
        )
