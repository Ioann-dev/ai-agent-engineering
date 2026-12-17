"""Metrics recorded by the real runtime, workflow engine and task manager."""

import asyncio
from typing import Any

from ai_agent_engineering.agents import AgentExecutor, AgentTask
from ai_agent_engineering.demo import SEQUENTIAL, build_demo_environment, demo_provider_for
from ai_agent_engineering.exceptions import ProviderAuthenticationError
from ai_agent_engineering.infrastructure import FakeLLMProvider, text_response, tool_call_response
from ai_agent_engineering.metrics import MetricsRegistry
from ai_agent_engineering.runtime import AgentRuntime
from ai_agent_engineering.tasks import TaskManager, TaskOutput
from ai_agent_engineering.tools import ToolRegistry
from ai_agent_engineering.tools.builtin import register_builtin_tools
from ai_agent_engineering.workflow import WorkflowEngine, WorkflowInput
from tests.support import WriteNoteTool, make_request
from tests.workflow_support import Environment, agent, constant


def _value(metrics: MetricsRegistry, name: str, **labels: str) -> float:
    for series in metrics.snapshot()[name]["series"]:  # type: ignore[index]
        if series["labels"] == labels:
            return float(series["value"])
    return 0.0


async def test_agent_execution_counts_calls_tokens_and_policy_denials() -> None:
    metrics = MetricsRegistry()
    registry = ToolRegistry()
    register_builtin_tools(registry)
    registry.register(WriteNoteTool())
    script = [
        tool_call_response("c1", "text_stats", {"text": "a b"}),
        tool_call_response("c2", "write_note", {"text": "x"}),
    ]
    runtime = AgentRuntime(FakeLLMProvider(script), registry, metrics=metrics)
    report = await runtime.execute(make_request())
    assert report.status.value == "policy_denied"
    assert _value(metrics, "agent_executions_total", status="policy_denied") == 1
    assert _value(metrics, "tool_calls_total", outcome="succeeded") == 1
    assert _value(metrics, "tool_calls_total", outcome="denied") == 1
    assert _value(metrics, "policy_denials_total") == 1
    assert _value(metrics, "provider_requests_total") == 2
    assert _value(metrics, "tokens_total", type="prompt") == report.usage.prompt_tokens


async def test_missing_usage_is_counted() -> None:
    metrics = MetricsRegistry()
    silent = text_response("x").model_copy(update={"usage_reported": False})
    await AgentRuntime(FakeLLMProvider([silent]), ToolRegistry(), metrics=metrics).execute(
        make_request()
    )
    assert _value(metrics, "usage_missing_total") == 1
    assert _value(metrics, "tokens_total", type="prompt") == 0


async def test_workflow_and_nested_agent_metrics() -> None:
    metrics = MetricsRegistry()
    env = build_demo_environment()
    executor = AgentExecutor(env.agents, lambda d: demo_provider_for(d.provider), metrics=metrics)
    result = await WorkflowEngine(executor, metrics=metrics).run(
        SEQUENTIAL, WorkflowInput(input="x " * 30)
    )
    assert result.status.value == "succeeded"
    assert _value(metrics, "workflow_executions_total", status="succeeded") == 1
    assert _value(metrics, "agent_executions_total", status="succeeded") == 3
    snap = metrics.snapshot()["execution_duration_seconds"]["series"]  # type: ignore[index]
    assert {s["labels"]["kind"] for s in snap} == {"agent", "workflow"}


async def test_task_metrics_and_queue_utilization() -> None:
    metrics = MetricsRegistry()
    manager = TaskManager(max_active=1, max_queued=1, metrics=metrics)
    release = asyncio.Event()

    async def blocked() -> TaskOutput:
        await release.wait()
        return TaskOutput()

    async def fails() -> Any:
        raise RuntimeError("x")

    manager.submit("agent", blocked)
    manager.submit("workflow", blocked)
    assert manager.utilization() == 1.0
    release.set()
    await asyncio.sleep(0.01)
    manager.submit("agent", fails)
    await asyncio.sleep(0.01)
    assert _value(metrics, "tasks_total", kind="agent", status="succeeded") == 1
    assert _value(metrics, "tasks_total", kind="workflow", status="succeeded") == 1
    assert _value(metrics, "tasks_total", kind="agent", status="failed") == 1
    assert manager.utilization() == 0.0


async def test_instrumentation_failures_cannot_change_execution() -> None:
    class Broken:
        def inc(self, *a: Any, **k: Any) -> None:
            raise RuntimeError("metrics backend down")

        set_gauge = observe = inc

    env = Environment([agent("a")], {"a": constant("ok")}, metrics=Broken())
    result = await env.executor.run("a", AgentTask(task="t"))
    assert result.status.value == "succeeded"
    failing = Environment([agent("a")], {"a": lambda r: _raise()}, metrics=Broken())
    assert (await failing.executor.run("a", AgentTask(task="t"))).status.value == "failed"


async def _raise() -> Any:
    raise ProviderAuthenticationError("x")
