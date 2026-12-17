"""Turning finished executions into metric updates (counts and enumerations only)."""

from ai_agent_engineering.domain import ExecutionReport
from ai_agent_engineering.metrics.registry import Metrics


def record_agent_execution(metrics: Metrics, report: ExecutionReport) -> None:
    stats = report.stats
    metrics.inc("agent_executions_total", status=report.status.value)
    metrics.inc("provider_requests_total", stats.provider_requests)
    metrics.inc("provider_retries_total", stats.provider_retries)
    metrics.inc("tool_calls_total", stats.tool_calls_succeeded, outcome="succeeded")
    metrics.inc("tool_calls_total", stats.tool_calls_failed, outcome="failed")
    metrics.inc("tool_calls_total", stats.tool_calls_denied, outcome="denied")
    metrics.inc("policy_denials_total", stats.tool_calls_denied)
    metrics.inc("tokens_total", report.usage.prompt_tokens, type="prompt")
    metrics.inc("tokens_total", report.usage.completion_tokens, type="completion")
    metrics.inc("usage_missing_total", stats.responses_without_usage)
    metrics.observe("execution_duration_seconds", stats.elapsed_seconds, kind="agent")
