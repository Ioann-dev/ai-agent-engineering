import pytest

from ai_agent_engineering.api.guards import AuthFailureTracker, InFlightCounter, TokenBucketLimiter


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class TestTokenBucket:
    def test_burst_then_refusal_with_a_retry_hint(self) -> None:
        clock = Clock()
        limiter = TokenBucketLimiter(per_minute=60, burst=3, clock=clock)
        assert [limiter.acquire("a") for _ in range(3)] == [0.0, 0.0, 0.0]
        wait = limiter.acquire("a")
        assert wait == pytest.approx(1.0)  # one token per second

    def test_tokens_refill_over_time_but_never_beyond_the_burst(self) -> None:
        clock = Clock()
        limiter = TokenBucketLimiter(per_minute=60, burst=2, clock=clock)
        limiter.acquire("a")
        limiter.acquire("a")
        assert limiter.acquire("a") > 0
        clock.now += 1.0
        assert limiter.acquire("a") == 0.0
        clock.now += 3600
        assert [limiter.acquire("a") for _ in range(3)][2] > 0  # capped at the burst of 2

    def test_clients_are_independent(self) -> None:
        limiter = TokenBucketLimiter(per_minute=60, burst=1, clock=Clock())
        assert limiter.acquire("a") == 0.0
        assert limiter.acquire("a") > 0
        assert limiter.acquire("b") == 0.0

    def test_the_table_is_bounded_and_evicts_the_least_recently_used(self) -> None:
        limiter = TokenBucketLimiter(per_minute=60, burst=1, max_clients=3, clock=Clock())
        for n in range(1000):
            limiter.acquire(f"client-{n}")
        assert len(limiter) == 3

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"per_minute": 0, "burst": 1},
            {"per_minute": 1, "burst": 0},
            {"per_minute": 1, "burst": 1, "max_clients": 0},
        ],
    )
    def test_invalid_configuration(self, kwargs: dict[str, float]) -> None:
        with pytest.raises(ValueError, match="invalid"):
            TokenBucketLimiter(**kwargs)  # type: ignore[arg-type]


class TestAuthFailures:
    def test_lockout_after_the_limit_and_recovery_after_the_window(self) -> None:
        clock = Clock()
        tracker = AuthFailureTracker(limit=3, window_seconds=60, clock=clock)
        for _ in range(2):
            tracker.record_failure("a")
        assert tracker.blocked_for("a") == 0.0
        tracker.record_failure("a")
        assert tracker.blocked_for("a") == pytest.approx(60.0)
        clock.now += 59
        assert tracker.blocked_for("a") == pytest.approx(1.0)
        clock.now += 2
        assert tracker.blocked_for("a") == 0.0
        assert len(tracker) == 0  # aged-out history is dropped

    def test_success_clears_the_history(self) -> None:
        tracker = AuthFailureTracker(limit=2, window_seconds=60, clock=Clock())
        tracker.record_failure("a")
        tracker.record_success("a")
        tracker.record_failure("a")
        assert tracker.blocked_for("a") == 0.0

    def test_clients_are_independent_and_the_table_is_bounded(self) -> None:
        tracker = AuthFailureTracker(limit=1, window_seconds=60, max_clients=2, clock=Clock())
        tracker.record_failure("a")
        assert tracker.blocked_for("b") == 0.0
        for n in range(500):
            tracker.record_failure(f"c{n}")
        assert len(tracker) == 2

    def test_invalid_configuration(self) -> None:
        for kwargs in (
            {"limit": 0, "window_seconds": 1},
            {"limit": 1, "window_seconds": 0},
            {"limit": 1, "window_seconds": 1, "max_clients": 0},
        ):
            with pytest.raises(ValueError, match="invalid"):
                AuthFailureTracker(**kwargs)  # type: ignore[arg-type]


class TestInFlight:
    def test_admission_up_to_the_limit(self) -> None:
        counter = InFlightCounter(2)
        assert counter.try_enter()
        assert counter.try_enter()
        assert not counter.try_enter()
        counter.leave()
        assert counter.try_enter()
        counter.leave()
        counter.leave()
        counter.leave()  # extra leaves never go negative
        assert counter.current == 0

    def test_limit_must_be_positive(self) -> None:
        with pytest.raises(ValueError, match="at least 1"):
            InFlightCounter(0)
