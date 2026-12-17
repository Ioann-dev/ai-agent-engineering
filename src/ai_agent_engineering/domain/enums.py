"""Enumerations shared across the domain layer."""

from enum import StrEnum


class MessageRole(StrEnum):
    """Author of a conversation message."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class ExecutionStatus(StrEnum):
    """Lifecycle state of an agent execution.

    ``SUCCEEDED`` is the "completed" state: the model produced a final response.
    """

    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    TIMED_OUT = "timed_out"
    LIMIT_EXCEEDED = "limit_exceeded"
    CANCELLED = "cancelled"
    POLICY_DENIED = "policy_denied"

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
    TOOL_TIMEOUT = "tool_timeout"
    TOOL_INPUT_TOO_LARGE = "tool_input_too_large"
    TOOL_OUTPUT_INVALID = "tool_output_invalid"
    TOOL_OUTPUT_TOO_LARGE = "tool_output_too_large"
    DUPLICATE_TOOL_CALL = "duplicate_tool_call"
    POLICY_DENIED = "policy_denied"
    LIMIT_EXCEEDED = "limit_exceeded"
    EXECUTION_TIMEOUT = "execution_timeout"
    CANCELLED = "cancelled"
    INVALID_PROVIDER_RESPONSE = "invalid_provider_response"
    INVALID_STATE = "invalid_state_transition"
    INTERNAL = "internal_error"
    CONTEXT_LIMIT = "context_limit_exceeded"
    INVALID_CONVERSATION = "invalid_conversation"
    PROVIDER_RATE_LIMITED = "provider_rate_limited"
    PROVIDER_QUOTA = "provider_quota_exceeded"
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    PROVIDER_CONNECTION = "provider_connection_error"
    PROVIDER_AUTHENTICATION = "provider_authentication_error"
    PROVIDER_PERMISSION = "provider_permission_error"
    PROVIDER_INVALID_REQUEST = "provider_invalid_request"
    PROVIDER_CONTEXT_LENGTH = "provider_context_length_exceeded"
    PROVIDER_MALFORMED_RESPONSE = "provider_malformed_response"
    PROVIDER_REFUSAL = "provider_refusal"
    SESSION_NOT_FOUND = "session_not_found"
    SESSION_CONFLICT = "session_conflict"
    SESSION_LIMIT = "session_limit_exceeded"
    SESSION_INVALID = "session_invalid"
    WORKFLOW_INVALID = "workflow_invalid"
    REGISTRY_DUPLICATE = "registry_duplicate"
    REGISTRY_NOT_FOUND = "registry_not_found"
    TASK_NOT_FOUND = "task_not_found"
    TASK_CAPACITY = "task_capacity_exceeded"
    WORKFLOW_BUDGET = "workflow_budget_exceeded"
    HANDOFF_INVALID = "handoff_invalid"
    WORKFLOW_STEP_FAILED = "workflow_step_failed"
    INVALID_INPUT = "invalid_input"
    USAGE_UNREPORTED = "usage_unreported"
    RESPONSE_TOO_LARGE = "response_too_large"
    RATE_LIMITED = "rate_limited"
    OVERLOADED = "overloaded"


class TerminationReason(StrEnum):
    """Why an execution ended. Each reason maps to exactly one terminal status."""

    FINAL_RESPONSE = "final_response"
    PROVIDER_FAILURE = "provider_failure"
    INVALID_PROVIDER_RESPONSE = "invalid_provider_response"
    INTERNAL_ERROR = "internal_error"
    INVALID_REQUEST = "invalid_request"
    DEADLINE_EXCEEDED = "deadline_exceeded"
    STEP_LIMIT = "step_limit"
    PROVIDER_REQUEST_LIMIT = "provider_request_limit"
    TOOL_CALL_LIMIT = "tool_call_limit"
    # B105 reviewed (false positive): an enum label containing the word 'token', not a credential.
    TOKEN_LIMIT = "token_limit"  # noqa: S105  # nosec B105
    CONTEXT_LIMIT = "context_limit"
    USAGE_UNREPORTED = "usage_unreported"
    POLICY_DENIED = "policy_denied"
    CANCELLED = "cancelled"

    @property
    def status(self) -> ExecutionStatus:
        return _STATUS_BY_REASON[self]


_STATUS_BY_REASON: dict[TerminationReason, ExecutionStatus] = {
    TerminationReason.FINAL_RESPONSE: ExecutionStatus.SUCCEEDED,
    TerminationReason.PROVIDER_FAILURE: ExecutionStatus.FAILED,
    TerminationReason.INVALID_PROVIDER_RESPONSE: ExecutionStatus.FAILED,
    TerminationReason.INTERNAL_ERROR: ExecutionStatus.FAILED,
    TerminationReason.INVALID_REQUEST: ExecutionStatus.FAILED,
    TerminationReason.DEADLINE_EXCEEDED: ExecutionStatus.TIMED_OUT,
    TerminationReason.STEP_LIMIT: ExecutionStatus.LIMIT_EXCEEDED,
    TerminationReason.PROVIDER_REQUEST_LIMIT: ExecutionStatus.LIMIT_EXCEEDED,
    TerminationReason.TOOL_CALL_LIMIT: ExecutionStatus.LIMIT_EXCEEDED,
    TerminationReason.TOKEN_LIMIT: ExecutionStatus.LIMIT_EXCEEDED,
    TerminationReason.CONTEXT_LIMIT: ExecutionStatus.LIMIT_EXCEEDED,
    TerminationReason.USAGE_UNREPORTED: ExecutionStatus.LIMIT_EXCEEDED,
    TerminationReason.POLICY_DENIED: ExecutionStatus.POLICY_DENIED,
    TerminationReason.CANCELLED: ExecutionStatus.CANCELLED,
}


class StopReason(StrEnum):
    """Why a provider stopped generating, normalized across providers."""

    END_TURN = "end_turn"
    TOOL_USE = "tool_use"
    MAX_TOKENS = "max_tokens"
