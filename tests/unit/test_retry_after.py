import pytest

from ai_agent_engineering.domain import ErrorCode, ExecutionStatus, TerminationReason
from ai_agent_engineering.exceptions import ProviderRateLimitError, ProviderUnavailableError
from ai_agent_engineering.infrastructure import FakeLLMProvider, text_response
from ai_agent_engineering.infrastructure._support import retry_after_seconds
from ai_agent_engineering.runtime import AgentRuntime, RetryPolicy
from ai_agent_engineering.tools import ToolRegistry
from tests.support import RecordingSleep, make_request


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("5", 5.0), ("0", 0.0), ("1.5", 1.5), (" 7 ", 7.0)],
)
def test_documented_seconds_are_parsed(raw: str, expected: float) -> None:
    assert retry_after_seconds({"retry-after": raw}) == expected


@pytest.mark.parametrize(
    "raw", ["abc", "-1", "nan", "inf", "", "Wed, 21 Oct 2026 07:28:00 GMT", "1e999"]
)
def test_anything_else_is_ignored_not_guessed(raw: str) -> None:
    assert retry_after_seconds({"retry-after": raw}) is None


def test_missing_header() -> None:
    assert retry_after_seconds({}) is None


class TestPolicy:
    def test_backoff_without_a_hint(self) -> None:
        assert RetryPolicy().delay_with_server_hint(1, None) == 0.5

    def test_hint_is_a_floor_for_the_delay(self) -> None:
        policy = RetryPolicy()
        assert policy.delay_with_server_hint(1, 7.0) == 7.0
        assert policy.delay_with_server_hint(3, 0.1) == 2.0  # backoff already larger

    def test_unbounded_waits_are_refused(self) -> None:
        policy = RetryPolicy(max_retry_after_seconds=10)
        assert policy.delay_with_server_hint(1, 10.0) == 10.0
        assert policy.delay_with_server_hint(1, 10.01) is None


def _runtime(script: list, sleep: RecordingSleep, **kwargs: object) -> AgentRuntime:  # type: ignore[type-arg]
    return AgentRuntime(FakeLLMProvider(script), ToolRegistry(), sleep=sleep, **kwargs)  # type: ignore[arg-type]


async def test_runtime_waits_at_least_the_server_requested_time() -> None:
    sleep = RecordingSleep()
    script = [ProviderRateLimitError("slow", retry_after_seconds=7), text_response("ok")]
    report = await _runtime(script, sleep).execute(make_request(timeout_seconds=60))
    assert report.status is ExecutionStatus.SUCCEEDED
    assert sleep.delays == [7.0]
    assert report.stats.provider_retries == 1


async def test_a_smaller_hint_does_not_shorten_the_backoff() -> None:
    sleep = RecordingSleep()
    script = [ProviderRateLimitError("slow", retry_after_seconds=0.1), text_response("ok")]
    await _runtime(script, sleep).execute(make_request())
    assert sleep.delays == [0.5]


async def test_an_excessive_hint_stops_retrying_instead_of_waiting() -> None:
    sleep = RecordingSleep()
    provider = FakeLLMProvider(
        [ProviderRateLimitError("slow", retry_after_seconds=600), text_response("never")]
    )
    runtime = AgentRuntime(provider, ToolRegistry(), sleep=sleep)
    report = await runtime.execute(make_request(timeout_seconds=3600))
    assert report.status is ExecutionStatus.FAILED
    assert report.termination_reason is TerminationReason.PROVIDER_FAILURE
    assert report.response.error is not None
    assert report.response.error.code is ErrorCode.PROVIDER_RATE_LIMITED
    assert report.response.error.details["retry_after"] == "exceeds_limit"
    assert report.stats.provider_requests == 1
    assert sleep.delays == []
    assert provider.remaining == 1


async def test_the_overall_deadline_still_bounds_a_hinted_wait() -> None:
    sleep = RecordingSleep()
    script = [ProviderRateLimitError("slow", retry_after_seconds=20), text_response("never")]
    report = await _runtime(script, sleep).execute(make_request(timeout_seconds=5))
    assert report.status is ExecutionStatus.TIMED_OUT
    assert sleep.delays == []


async def test_hints_do_not_reset_budgets() -> None:
    sleep = RecordingSleep()
    script = [ProviderRateLimitError("a", retry_after_seconds=1)] * 5
    report = await _runtime(script, sleep).execute(
        make_request(max_provider_requests=2, max_provider_retries=10, timeout_seconds=60)
    )
    assert report.termination_reason is TerminationReason.PROVIDER_REQUEST_LIMIT


async def test_errors_without_a_hint_use_plain_backoff() -> None:
    sleep = RecordingSleep()
    script = [ProviderUnavailableError("down"), text_response("ok")]
    await _runtime(script, sleep).execute(make_request())
    assert sleep.delays == [0.5]
