import pytest

from ai_agent_engineering.domain import ErrorCode, TokenUsage
from ai_agent_engineering.exceptions import (
    AgentEngineeringError,
    ConfigurationError,
    DuplicateToolError,
    InvalidStateTransitionError,
    ProviderAuthenticationError,
    ProviderConnectionError,
    ProviderContextLengthError,
    ProviderError,
    ProviderInvalidRequestError,
    ProviderMalformedResponseError,
    ProviderPermissionError,
    ProviderQuotaError,
    ProviderRateLimitError,
    ProviderRefusalError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    PublicToolError,
    ToolExecutionError,
    ToolNotFoundError,
    ToolValidationError,
)


@pytest.mark.parametrize(
    ("exc_type", "code", "retryable"),
    [
        (ConfigurationError, ErrorCode.CONFIGURATION, False),
        (ProviderError, ErrorCode.PROVIDER, False),
        (ProviderTimeoutError, ErrorCode.PROVIDER_TIMEOUT, True),
        (ToolNotFoundError, ErrorCode.TOOL_NOT_FOUND, False),
        (DuplicateToolError, ErrorCode.TOOL_DUPLICATE, False),
        (ToolValidationError, ErrorCode.TOOL_VALIDATION, False),
        (PublicToolError, ErrorCode.TOOL_EXECUTION, False),
        (ProviderRateLimitError, ErrorCode.PROVIDER_RATE_LIMITED, True),
        (ProviderUnavailableError, ErrorCode.PROVIDER_UNAVAILABLE, True),
        (ProviderConnectionError, ErrorCode.PROVIDER_CONNECTION, True),
        (ProviderQuotaError, ErrorCode.PROVIDER_QUOTA, False),
        (ProviderPermissionError, ErrorCode.PROVIDER_PERMISSION, False),
        (ProviderContextLengthError, ErrorCode.PROVIDER_CONTEXT_LENGTH, False),
        (ProviderMalformedResponseError, ErrorCode.PROVIDER_MALFORMED_RESPONSE, False),
        (ProviderRefusalError, ErrorCode.PROVIDER_REFUSAL, False),
        (ProviderAuthenticationError, ErrorCode.PROVIDER_AUTHENTICATION, False),
        (ProviderInvalidRequestError, ErrorCode.PROVIDER_INVALID_REQUEST, False),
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
    assert error.to_error_info().code in {
        ErrorCode.PROVIDER_AUTHENTICATION,
        ErrorCode.PROVIDER_INVALID_REQUEST,
    }


def test_retryable_can_be_overridden_per_instance() -> None:
    assert ProviderError("x", retryable=True).retryable is True
    assert ProviderError("x").retryable is False
    assert ProviderError.retryable is False
    assert ProviderUnavailableError("x", retryable=False).retryable is False


def test_invalid_state_transition_error() -> None:
    assert InvalidStateTransitionError("x").to_error_info().code is ErrorCode.INVALID_STATE


def test_plain_tool_errors_do_not_expose_their_message() -> None:
    info = ToolExecutionError("secret detail /etc/passwd", details={"k": "v"}).to_error_info()
    assert info.message == "tool execution failed"
    assert info.details == {}


def test_provider_error_carries_reported_usage() -> None:
    usage = TokenUsage(prompt_tokens=3)
    assert ProviderError("x", usage=usage).usage == usage
    assert ProviderError("x").usage is None
