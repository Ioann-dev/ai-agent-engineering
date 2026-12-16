import pytest

from ai_agent_engineering.domain import ErrorCode
from ai_agent_engineering.exceptions import (
    AgentEngineeringError,
    ConfigurationError,
    DuplicateToolError,
    InvalidStateTransitionError,
    ProviderAuthenticationError,
    ProviderError,
    ProviderInvalidRequestError,
    ProviderTimeoutError,
    ToolExecutionError,
    ToolNotFoundError,
    ToolValidationError,
)


@pytest.mark.parametrize(
    ("exc_type", "code", "retryable"),
    [
        (ConfigurationError, ErrorCode.CONFIGURATION, False),
        (ProviderError, ErrorCode.PROVIDER, True),
        (ProviderTimeoutError, ErrorCode.PROVIDER_TIMEOUT, True),
        (ToolNotFoundError, ErrorCode.TOOL_NOT_FOUND, False),
        (DuplicateToolError, ErrorCode.TOOL_DUPLICATE, False),
        (ToolValidationError, ErrorCode.TOOL_VALIDATION, False),
        (ToolExecutionError, ErrorCode.TOOL_EXECUTION, False),
    ],
)
def test_error_info_conversion(
    exc_type: type[AgentEngineeringError], code: ErrorCode, retryable: bool
) -> None:
    info = exc_type("something failed", details={"k": "v"}).to_error_info()
    assert (info.code, info.retryable) == (code, retryable)
    assert info.message == "something failed"
    assert info.details == {"k": "v"}


def test_timeout_is_a_provider_error() -> None:
    assert issubclass(ProviderTimeoutError, ProviderError)


@pytest.mark.parametrize("exc_type", [ProviderAuthenticationError, ProviderInvalidRequestError])
def test_non_retryable_provider_errors(exc_type: type[ProviderError]) -> None:
    error = exc_type("rejected")
    assert isinstance(error, ProviderError)
    assert not error.retryable
    assert error.to_error_info().code is ErrorCode.PROVIDER


def test_retryable_can_be_overridden_per_instance() -> None:
    assert ProviderError("x", retryable=False).retryable is False
    assert ProviderError("x").retryable is True
    assert ProviderError.retryable is True


def test_invalid_state_transition_error() -> None:
    assert InvalidStateTransitionError("x").to_error_info().code is ErrorCode.INVALID_STATE
