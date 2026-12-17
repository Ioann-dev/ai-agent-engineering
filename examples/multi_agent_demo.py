"""Offline multi-agent demonstration.

Everything here uses a SIMULATED, rule-based model (no LLM, no network, no
credentials). Run with:

    uv run python examples/multi_agent_demo.py
"""

import asyncio
from typing import TYPE_CHECKING

from ai_agent_engineering.agents import AgentDefinition, AgentExecutor
from ai_agent_engineering.demo import (
    DemoEnvironment,
    build_demo_environment,
    demo_provider_for,
)
from ai_agent_engineering.demo.workflows import PARALLEL, ROUTED, SEQUENTIAL
from ai_agent_engineering.llm import LLMProvider, LLMRequest, LLMResponse
from ai_agent_engineering.tasks import TaskManager, TaskOutput
from ai_agent_engineering.workflow import (
    WorkflowEngine,
    WorkflowInput,
    WorkflowLimits,
    WorkflowResult,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

LONG_INPUT = (
    "Our payment service retries failed calls with exponential backoff and strict deadlines, "
    "and every endpoint must be idempotent so a repeated request never charges a customer twice."
)


def _show(result: WorkflowResult) -> None:
    steps = ", ".join(f"{s.step_id}={s.status.value}" for s in result.steps)
    print(f"  status={result.status.value} ({result.termination.value}); steps: {steps}")
    print(f"  output: {result.output}")
    stats = result.stats
    print(
        f"  stats: invocations={stats.agent_invocations} steps={stats.steps} "
        f"provider_requests={stats.provider_requests} tool_calls={stats.tool_calls} "
        f"tokens={result.usage.total_tokens} peak_parallelism={stats.peak_parallelism}"
    )


async def sequential(env: DemoEnvironment) -> None:
    print("1. Sequential workflow: research -> analysis -> review")
    _show(await env.engine.run(SEQUENTIAL, WorkflowInput(input=LONG_INPUT)))


async def parallel(env: DemoEnvironment) -> None:
    print("2. Independent parallel execution: two research steps run at the same time")
    result = await env.engine.run(PARALLEL, WorkflowInput(input=LONG_INPUT))
    _show(result)


async def handoff(env: DemoEnvironment) -> None:
    print("3. An explicit handoff, with provenance")
    result = await env.engine.run(SEQUENTIAL, WorkflowInput(input=LONG_INPUT))
    for h in result.handoffs:
        print(
            f"  {h.source_step} -> {h.target_step}: {h.payload_bytes} bytes, "
            f"from agent '{h.provenance.agent_id}' (execution {h.provenance.execution_id[:8]}...), "
            f"trust={h.provenance.trust}"
        )
    print(
        "  the receiver sees the payload only inside an <untrusted-data> block of its user message;"
    )
    print("  its own tools and limits are unchanged by the handoff.")


async def routing(env: DemoEnvironment) -> None:
    print("4. Controlled conditional routing")
    for label, text in (("short input", "retry design"), ("long input ", LONG_INPUT)):
        result = await env.engine.run(ROUTED, WorkflowInput(input=text))
        branch = next(
            s.step_id
            for s in result.steps
            if s.step_id in {"publish", "supplement"} and s.status.value == "succeeded"
        )
        verdict = next(s.output for s in result.steps if s.step_id == "review")
        print(
            f"  {label}: review said '{verdict}' -> branch '{branch}' ran; output: {result.output}"
        )


class SlowProvider:
    """Wraps a simulated provider and delays every answer (to make cancellation observable)."""

    def __init__(self, inner: LLMProvider, delay: float) -> None:
        self._inner = inner
        self._delay = delay

    async def complete(self, request: LLMRequest) -> LLMResponse:
        await asyncio.sleep(self._delay)
        return await self._inner.complete(request)


async def cancellation(env: DemoEnvironment) -> None:
    print("5. Workflow cancellation")

    def slow_factory(definition: AgentDefinition) -> LLMProvider:
        return SlowProvider(demo_provider_for(definition.provider), delay=5.0)

    engine = WorkflowEngine(AgentExecutor(env.agents, slow_factory))
    manager = TaskManager()

    async def work() -> TaskOutput:
        return TaskOutput(await engine.run(SEQUENTIAL, WorkflowInput(input=LONG_INPUT)))

    task = manager.submit("workflow", work)
    await asyncio.sleep(0.2)
    print(f"  after 0.2s the task is {manager.get(task.task_id).status.value}")
    cancelled = await manager.cancel(task.task_id)
    leftover = [
        t.get_name()
        for t in asyncio.all_tasks()
        if t.get_name().startswith(("workflow-step-", "task-"))
    ]
    print(f"  cancelled: status={cancelled.status.value}; background tasks left: {len(leftover)}")
    await manager.shutdown()


async def budget_exhaustion(env: DemoEnvironment) -> None:
    print("6. Aggregate budget exhaustion (workflow-wide limit of 700 tokens)")
    tight = SEQUENTIAL.model_copy(
        update={
            "id": "tight-brief",
            "limits": WorkflowLimits(max_total_tokens=700, timeout_seconds=30),
        }
    )
    result = await env.engine.run(tight, WorkflowInput(input=LONG_INPUT))
    _show(result)
    if result.error is not None:
        print(f"  error: {result.error.code.value}: {result.error.message}")


async def main() -> None:
    print("SIMULATED rule-based model: no LLM, no network, no credentials.\n")
    env = build_demo_environment()
    sections: list[Callable[[DemoEnvironment], Awaitable[None]]] = [
        sequential,
        parallel,
        handoff,
        routing,
        cancellation,
        budget_exhaustion,
    ]
    for section in sections:
        await section(env)
        print()


if __name__ == "__main__":
    asyncio.run(main())
