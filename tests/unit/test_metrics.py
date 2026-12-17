import math

import pytest

from ai_agent_engineering.metrics import CATALOG, MetricsRegistry, NullMetrics, SafeMetrics


def test_counters_gauges_and_histograms() -> None:
    metrics = MetricsRegistry()
    metrics.inc("provider_requests_total")
    metrics.inc("provider_requests_total", 4)
    metrics.inc("tool_calls_total", 2, outcome="succeeded")
    metrics.set_gauge("task_queue_utilization", 0.25)
    metrics.observe("execution_duration_seconds", 0.02, kind="agent")
    metrics.observe("execution_duration_seconds", 100, kind="agent")
    snap = metrics.snapshot()
    assert snap["provider_requests_total"]["series"] == [{"labels": {}, "value": 5.0}]  # type: ignore[index]
    assert snap["tool_calls_total"]["series"][0]["labels"] == {"outcome": "succeeded"}  # type: ignore[index]
    histogram = snap["execution_duration_seconds"]["series"][0]  # type: ignore[index]
    assert histogram["count"] == 2
    assert histogram["buckets"]["0.05"] == 1
    assert histogram["buckets"]["+Inf"] == 2


def test_label_values_outside_the_allowed_set_become_other() -> None:
    metrics = MetricsRegistry()
    for secret in ("sk-SECRET-KEY", "user prompt text", "session-abc", "x" * 5000):
        metrics.inc("tool_calls_total", outcome=secret)
    series = metrics.snapshot()["tool_calls_total"]["series"]  # type: ignore[index]
    assert series == [{"labels": {"outcome": "other"}, "value": 4.0}]
    assert "SECRET" not in metrics.render_prometheus()


def test_cardinality_is_bounded_by_construction() -> None:
    metrics = MetricsRegistry()
    for n in range(10_000):
        metrics.inc("agent_executions_total", status=f"made-up-{n}")
        metrics.inc("http_requests_total", method=f"M{n}", status_class=f"{n}xx")
    # 10,000 distinct values collapse into the few allowed ones plus 'other'
    assert metrics.series_count() <= (
        CATALOG["agent_executions_total"].max_series + CATALOG["http_requests_total"].max_series
    )
    assert metrics.series_count() <= 30
    for spec in CATALOG.values():
        assert spec.max_series <= 64  # no metric can ever grow beyond a small constant


def test_misuse_is_rejected() -> None:
    metrics = MetricsRegistry()
    with pytest.raises(KeyError):
        metrics.inc("invented_metric_total")
    with pytest.raises(KeyError):
        metrics.set_gauge("provider_requests_total", 1)  # wrong kind
    with pytest.raises(ValueError, match="takes labels"):
        metrics.inc("tool_calls_total")
    with pytest.raises(ValueError, match="takes labels"):
        metrics.inc("provider_requests_total", user="alice")
    with pytest.raises(ValueError, match="non-negative"):
        metrics.inc("provider_requests_total", -1)
    with pytest.raises(ValueError, match="finite"):
        metrics.set_gauge("task_queue_utilization", math.nan)
    with pytest.raises(ValueError, match="non-negative"):
        metrics.observe("execution_duration_seconds", -1, kind="agent")


def test_prometheus_text_format() -> None:
    metrics = MetricsRegistry()
    metrics.inc("tokens_total", 7, type="prompt")
    metrics.observe("http_request_duration_seconds", 0.003)
    text = metrics.render_prometheus()
    assert "# HELP agent_eng_tokens_total Provider-reported tokens (never estimated)." in text
    assert "# TYPE agent_eng_tokens_total counter" in text
    assert 'agent_eng_tokens_total{type="prompt"} 7' in text
    assert 'agent_eng_http_request_duration_seconds_bucket{le="0.005"} 1' in text
    assert 'agent_eng_http_request_duration_seconds_bucket{le="+Inf"} 1' in text
    assert "agent_eng_http_request_duration_seconds_count 1" in text
    assert text.endswith("\n")


def test_collectors_refresh_gauges_and_cannot_break_snapshots() -> None:
    metrics = MetricsRegistry()
    state = {"value": 0.1}
    metrics.add_collector(lambda m: m.set_gauge("task_queue_utilization", state["value"]))

    def failing(m: MetricsRegistry) -> None:
        raise ZeroDivisionError

    metrics.add_collector(failing)  # a failing collector is isolated
    assert metrics.snapshot()["task_queue_utilization"]["series"][0]["value"] == 0.1  # type: ignore[index]
    state["value"] = 0.9
    assert "agent_eng_task_queue_utilization 0.9" in metrics.render_prometheus()


def test_safe_and_null_metrics_never_raise() -> None:
    safe = SafeMetrics(MetricsRegistry())
    safe.inc("invented")
    safe.set_gauge("invented", 1)
    safe.observe("invented", 1)
    null = NullMetrics()
    null.inc("anything")
    null.set_gauge("anything", 1)
    null.observe("anything", 1)
