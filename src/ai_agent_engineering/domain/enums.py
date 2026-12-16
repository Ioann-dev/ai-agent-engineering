"""Enumerations shared across the domain layer."""

from enum import StrEnum


class MessageRole(StrEnum):
    """Author of a conversation message."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class ExecutionStatus(StrEnum):
    """Lifecycle state of an agent execution."""

    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    TIMED_OUT = "timed_out"
    LIMIT_EXCEEDED = "limit_exceeded"
    CANCELLED = "cancelled"

    @property
    def is_terminal(self) -> bool:
        return self not in {ExecutionStatus.PENDING, ExecutionStatus.RUNNING}


class ToolSideEffect(StrEnum):
    """Whether a tool only reads state or may change it."""

    READ_ONLY = "read_only"
    SIDE_EFFECTING = "side_effecting"


class ErrorCode(StrEnum):
    """Stable, machine-readable error identifiers."""

    CONFIGURATION = "configuration_error"
    PROVIDER = "provider_error"
    PROVIDER_TIMEOUT = "provider_timeout"
    TOOL_NOT_FOUND = "tool_not_found"
    TOOL_DUPLICATE = "tool_duplicate"
    TOOL_VALIDATION = "tool_validation_error"
    TOOL_EXECUTION = "tool_execution_error"
