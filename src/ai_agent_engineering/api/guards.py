"""Bounded in-memory resource guards for the single-tenant API.

Clients are identified **only** by the transport peer address that the ASGI server reports.
``X-Forwarded-For`` and similar headers are attacker-controlled unless a trusted proxy sets them,
so they are never read. Behind a reverse proxy every request shares the proxy's address and the
limits then act as global limits, which is the safe failure mode.

All tables are size-bounded (least recently used clients are forgotten), so an attacker cannot
grow memory by rotating addresses; the cost is that rotation beyond ``max_clients`` can reset a
client's history. These guards limit accidents and casual abuse; they are not DDoS protection.
"""

import time
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(slots=True)
class _Bucket:
    tokens: float
    updated: float


class TokenBucketLimiter:
    """Per-client token bucket: ``burst`` immediate requests, refilled at ``per_minute / 60``/s."""

    def __init__(
        self,
        *,
        per_minute: float,
        burst: int,
        max_clients: int = 1024,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if per_minute <= 0 or burst < 1 or max_clients < 1:
            raise ValueError("invalid rate limit configuration")
        self._rate = per_minute / 60.0
        self._burst = float(burst)
        self._max_clients = max_clients
        self._clock = clock
        self._buckets: OrderedDict[str, _Bucket] = OrderedDict()

    def __len__(self) -> int:
        return len(self._buckets)

    def acquire(self, client: str) -> float:
        """Take one token. Returns 0.0 if allowed, else the seconds until one is available."""
        now = self._clock()
        bucket = self._buckets.get(client)
        if bucket is None:
            bucket = _Bucket(self._burst, now)
            self._buckets[client] = bucket
            while len(self._buckets) > self._max_clients:
                self._buckets.popitem(last=False)
        else:
            self._buckets.move_to_end(client)
            bucket.tokens = min(self._burst, bucket.tokens + (now - bucket.updated) * self._rate)
            bucket.updated = now
        if bucket.tokens >= 1.0:
            bucket.tokens -= 1.0
            return 0.0
        return (1.0 - bucket.tokens) / self._rate


class AuthFailureTracker:
    """Throttles repeated authentication failures per client (brute-force protection).

    After ``limit`` failures inside ``window_seconds`` every request from that client is refused
    until the oldest failure ages out, *including* requests carrying the right token; otherwise
    guessing would stay free. Trade-off: on a shared address (localhost, or behind a proxy) one
    misbehaving caller can lock out the others for at most one window.
    """

    def __init__(
        self,
        *,
        limit: int,
        window_seconds: float,
        max_clients: int = 1024,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if limit < 1 or window_seconds <= 0 or max_clients < 1:
            raise ValueError("invalid auth failure configuration")
        self._limit = limit
        self._window = window_seconds
        self._max_clients = max_clients
        self._clock = clock
        self._failures: OrderedDict[str, deque[float]] = OrderedDict()

    def __len__(self) -> int:
        return len(self._failures)

    def blocked_for(self, client: str) -> float:
        """Seconds until ``client`` may try again, or 0.0 if it is not locked out."""
        history = self._prune(client)
        if history is None or len(history) < self._limit:
            return 0.0
        return max(0.0, history[0] + self._window - self._clock())

    def record_failure(self, client: str) -> None:
        history = self._prune(client)
        if history is None:
            history = deque()
            self._failures[client] = history
            while len(self._failures) > self._max_clients:
                self._failures.popitem(last=False)
        history.append(self._clock())

    def record_success(self, client: str) -> None:
        self._failures.pop(client, None)

    def _prune(self, client: str) -> deque[float] | None:
        history = self._failures.get(client)
        if history is None:
            return None
        self._failures.move_to_end(client)
        cutoff = self._clock() - self._window
        while history and history[0] <= cutoff:
            history.popleft()
        if not history:
            del self._failures[client]
            return None
        return history


class InFlightCounter:
    """Admission control: at most ``limit`` requests handled at once."""

    def __init__(self, limit: int) -> None:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        self._limit = limit
        self.current = 0

    def try_enter(self) -> bool:
        if self.current >= self._limit:
            return False
        self.current += 1
        return True

    def leave(self) -> None:
        self.current = max(0, self.current - 1)
