"""Lightweight in-memory metrics with bounded, low-cardinality labels.

Design rules that make leaking content or exhausting memory impossible by construction:

* Metric names come from a fixed ``CATALOG``; an unknown name is an error, never a new series.
* Every label has a declared, finite set of allowed values. Any other value is recorded as
  ``"other"``, so a prompt, a session id, a tool argument or a key can never become a label value.
* Therefore the number of series per metric is at most the product of its allowed value sets.

Counters and histograms only grow in value, never in series count. The registry is single-process
and single-event-loop (no locks); it is a simple, dependency-free alternative to a metrics library.
"""

import math
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol

from ai_agent_engineering.domain import ExecutionStatus

OTHER = "other"
PREFIX = "agent_eng_"


class MetricKind(StrEnum):
    COUNTER = "counter"
    GAUGE = "gauge"
    HISTOGRAM = "histogram"


@dataclass(frozen=True, slots=True)
class MetricSpec:
    name: str
    kind: MetricKind
    help: str
    labels: Mapping[str, frozenset[str]] = field(default_factory=dict)
    buckets: tuple[float, ...] = ()

    @property
    def max_series(self) -> int:
        """Upper bound on distinct label combinations (plus the implicit ``other`` per label)."""
        count = 1
        for values in self.labels.values():
            count *= len(values) + 1
        return count


def _values(*names: str) -> frozenset[str]:
    return frozenset(names)


_STATUSES = frozenset(s.value for s in ExecutionStatus if s.is_terminal)
_WORKFLOW_STATUSES = _values("succeeded", "failed", "timed_out", "limit_exceeded")
_TASK_STATUSES = _values("succeeded", "failed", "cancelled")
_LATENCY_BUCKETS = (0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 30.0)

CATALOG: dict[str, MetricSpec] = {
    spec.name: spec
    for spec in (
        MetricSpec(
            "agent_executions_total",
            MetricKind.COUNTER,
            "Finished agent executions.",
            {"status": _STATUSES},
        ),
        MetricSpec(
            "workflow_executions_total",
            MetricKind.COUNTER,
            "Finished workflow runs.",
            {"status": _WORKFLOW_STATUSES},
        ),
        MetricSpec(
            "tasks_total",
            MetricKind.COUNTER,
            "Finished background tasks.",
            {"kind": _values("agent", "workflow"), "status": _TASK_STATUSES},
        ),
        MetricSpec(
            "tasks_active",
            MetricKind.GAUGE,
            "Tasks currently waiting or running.",
            {"state": _values("pending", "running")},
        ),
        MetricSpec(
            "task_queue_utilization",
            MetricKind.GAUGE,
            "Share of the active-plus-queued task capacity in use (0 to 1).",
        ),
        MetricSpec(
            "provider_requests_total", MetricKind.COUNTER, "Provider requests, retries included."
        ),
        MetricSpec("provider_retries_total", MetricKind.COUNTER, "Provider retries scheduled."),
        MetricSpec(
            "tool_calls_total",
            MetricKind.COUNTER,
            "Attempted tool calls by outcome.",
            {"outcome": _values("succeeded", "failed", "denied")},
        ),
        MetricSpec("policy_denials_total", MetricKind.COUNTER, "Tool calls denied by policy."),
        MetricSpec(
            "tokens_total",
            MetricKind.COUNTER,
            "Provider-reported tokens (never estimated).",
            {"type": _values("prompt", "completion")},
        ),
        MetricSpec(
            "usage_missing_total",
            MetricKind.COUNTER,
            "Provider responses that reported no token usage.",
        ),
        MetricSpec(
            "execution_duration_seconds",
            MetricKind.HISTOGRAM,
            "Execution wall-clock time.",
            {"kind": _values("agent", "workflow")},
            _LATENCY_BUCKETS,
        ),
        MetricSpec(
            "http_requests_total",
            MetricKind.COUNTER,
            "HTTP requests by method and status class.",
            {
                "method": _values("GET", "POST", "DELETE"),
                "status_class": _values("2xx", "3xx", "4xx", "5xx"),
            },
        ),
        MetricSpec(
            "http_request_duration_seconds",
            MetricKind.HISTOGRAM,
            "HTTP request latency.",
            {},
            _LATENCY_BUCKETS,
        ),
        MetricSpec(
            "http_in_flight_requests", MetricKind.GAUGE, "HTTP requests currently being handled."
        ),
        MetricSpec(
            "rejected_requests_total",
            MetricKind.COUNTER,
            "Requests refused by a resource guard.",
            {"reason": _values("rate_limit", "overload", "auth_lockout", "body_too_large")},
        ),
    )
}


class Metrics(Protocol):
    """What instrumented code depends on. Implementations must never raise into callers."""

    def inc(self, name: str, value: float = 1.0, **labels: str) -> None: ...

    def set_gauge(self, name: str, value: float, **labels: str) -> None: ...

    def observe(self, name: str, value: float, **labels: str) -> None: ...


class NullMetrics:
    """The default: records nothing."""

    def inc(self, name: str, value: float = 1.0, **labels: str) -> None:
        return None

    def set_gauge(self, name: str, value: float, **labels: str) -> None:
        return None

    def observe(self, name: str, value: float, **labels: str) -> None:
        return None


NULL_METRICS = NullMetrics()

Key = tuple[tuple[str, str], ...]


@dataclass(slots=True)
class _Histogram:
    counts: list[int]
    total: float = 0.0
    n: int = 0


class MetricsRegistry:
    """Bounded in-memory metrics. Misuse raises (so tests catch it); wrap with ``SafeMetrics``."""

    def __init__(self, catalog: Mapping[str, MetricSpec] | None = None) -> None:
        self._catalog = dict(catalog or CATALOG)
        self._values: dict[str, dict[Key, float]] = {n: {} for n in self._catalog}
        self._histograms: dict[str, dict[Key, _Histogram]] = {n: {} for n in self._catalog}
        self._collectors: list[Callable[[MetricsRegistry], None]] = []

    def add_collector(self, collector: Callable[["MetricsRegistry"], None]) -> None:
        """Register a callable that refreshes gauges from live state when a snapshot is taken."""
        self._collectors.append(collector)

    def inc(self, name: str, value: float = 1.0, **labels: str) -> None:
        spec = self._spec(name, MetricKind.COUNTER)
        if value < 0 or not math.isfinite(value):
            raise ValueError("counters only increase by a finite, non-negative amount")
        series = self._values[name]
        key = self._key(spec, labels)
        series[key] = series.get(key, 0.0) + value

    def set_gauge(self, name: str, value: float, **labels: str) -> None:
        spec = self._spec(name, MetricKind.GAUGE)
        if not math.isfinite(value):
            raise ValueError("gauge values must be finite")
        self._values[name][self._key(spec, labels)] = value

    def observe(self, name: str, value: float, **labels: str) -> None:
        spec = self._spec(name, MetricKind.HISTOGRAM)
        if value < 0 or not math.isfinite(value):
            raise ValueError("observations must be finite and non-negative")
        histograms = self._histograms[name]
        key = self._key(spec, labels)
        histogram = histograms.setdefault(key, _Histogram([0] * (len(spec.buckets) + 1)))
        for index, bound in enumerate(spec.buckets):
            if value <= bound:
                histogram.counts[index] += 1
                break
        else:
            histogram.counts[-1] += 1
        histogram.total += value
        histogram.n += 1

    def series_count(self) -> int:
        return sum(len(v) for v in self._values.values()) + sum(
            len(h) for h in self._histograms.values()
        )

    def snapshot(self) -> dict[str, object]:
        """A JSON-serializable view of every metric (collectors run first)."""
        self._collect()
        result: dict[str, object] = {}
        for name, spec in self._catalog.items():
            entry: dict[str, object] = {"kind": spec.kind.value, "help": spec.help}
            if spec.kind is MetricKind.HISTOGRAM:
                entry["series"] = [
                    {
                        "labels": dict(key),
                        "count": h.n,
                        "sum": h.total,
                        "buckets": dict(
                            zip(
                                [*map(str, spec.buckets), "+Inf"],
                                _cumulative(h.counts),
                                strict=True,
                            )
                        ),
                    }
                    for key, h in sorted(self._histograms[name].items())
                ]
            else:
                entry["series"] = [
                    {"labels": dict(key), "value": value}
                    for key, value in sorted(self._values[name].items())
                ]
            result[name] = entry
        return result

    def render_prometheus(self) -> str:
        """Prometheus text exposition format 0.0.4 (no client library needed)."""
        self._collect()
        lines: list[str] = []
        for name, spec in self._catalog.items():
            full = PREFIX + name
            lines.append(f"# HELP {full} {spec.help}")
            lines.append(f"# TYPE {full} {spec.kind.value}")
            if spec.kind is MetricKind.HISTOGRAM:
                for key, h in sorted(self._histograms[name].items()):
                    bounds = [*map(_fmt, spec.buckets), "+Inf"]
                    for bound, cumulative in zip(bounds, _cumulative(h.counts), strict=True):
                        lines.append(f"{full}_bucket{_labels(key, le=bound)} {cumulative}")
                    lines.append(f"{full}_sum{_labels(key)} {_fmt(h.total)}")
                    lines.append(f"{full}_count{_labels(key)} {h.n}")
            else:
                for key, value in sorted(self._values[name].items()):
                    lines.append(f"{full}{_labels(key)} {_fmt(value)}")
        return "\n".join(lines) + "\n"

    # ---- internals ------------------------------------------------------------------

    def _collect(self) -> None:
        for collector in self._collectors:
            with suppress(Exception):
                collector(self)

    def _spec(self, name: str, kind: MetricKind) -> MetricSpec:
        spec = self._catalog.get(name)
        if spec is None or spec.kind is not kind:
            raise KeyError(f"unknown {kind.value} metric")
        return spec

    @staticmethod
    def _key(spec: MetricSpec, labels: Mapping[str, str]) -> Key:
        if set(labels) != set(spec.labels):
            raise ValueError(f"metric {spec.name} takes labels {sorted(spec.labels)}")
        return tuple(
            (name, labels[name] if labels[name] in spec.labels[name] else OTHER)
            for name in sorted(spec.labels)
        )


def _cumulative(counts: list[int]) -> list[int]:
    total = 0
    out: list[int] = []
    for count in counts:
        total += count
        out.append(total)
    return out


def _fmt(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _labels(key: Key, **extra: str) -> str:
    pairs = [*key, *extra.items()]
    if not pairs:
        return ""
    return "{" + ",".join(f'{name}="{_escape(value)}"' for name, value in pairs) + "}"


class SafeMetrics:
    """Wraps any ``Metrics`` so instrumentation can never raise into, or alter, execution."""

    def __init__(self, inner: Metrics) -> None:
        self._inner = inner

    def inc(self, name: str, value: float = 1.0, **labels: str) -> None:
        with suppress(Exception):
            self._inner.inc(name, value, **labels)

    def set_gauge(self, name: str, value: float, **labels: str) -> None:
        with suppress(Exception):
            self._inner.set_gauge(name, value, **labels)

    def observe(self, name: str, value: float, **labels: str) -> None:
        with suppress(Exception):
            self._inner.observe(name, value, **labels)
