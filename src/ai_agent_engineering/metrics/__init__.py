"""Bounded, dependency-free application metrics."""

from ai_agent_engineering.metrics.recording import record_agent_execution
from ai_agent_engineering.metrics.registry import (
    CATALOG,
    NULL_METRICS,
    Metrics,
    MetricSpec,
    MetricsRegistry,
    NullMetrics,
    SafeMetrics,
)

__all__ = [
    "CATALOG",
    "NULL_METRICS",
    "MetricSpec",
    "Metrics",
    "MetricsRegistry",
    "NullMetrics",
    "SafeMetrics",
    "record_agent_execution",
]
