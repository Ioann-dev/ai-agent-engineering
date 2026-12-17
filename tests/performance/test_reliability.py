"""Bounded, deterministic reliability and resource tests.

These assert behavioral invariants (no leaked tasks, bounded memory, exact capacity, correct
conflict handling under contention). They deliberately contain NO wall-clock performance
thresholds: such thresholds are hardware-dependent and would make CI flaky. Timing numbers live
in docs/performance.md and come from benchmarks/run_benchmarks.py.
"""

import asyncio
import gc
import random
import tracemalloc
from typing import Any

import pytest
from benchmarks import run_benchmarks

from ai_agent_engineering.domain import ExecutionLimits, Message, TokenUsage
from ai_agent_engineering.infrastructure import FakeLLMProvider, text_response
from ai_agent_engineering.llm import LLMRequest, LLMResponse
from ai_agent_engineering.memory import InMemorySessionStore
from ai_agent_engineering.runtime import AgentRuntime
from ai_agent_engineering.tasks import TaskManager, TaskOutput
from ai_agent_engineering.tools import ToolRegistry
from ai_agent_engineering.tools.builtin import register_builtin_tools
from ai_agent_engineering.tracing import InMemoryEventSink
from ai_agent_engineering.workflow import (
    WorkflowBudget,
    WorkflowBudgetExhausted,
    WorkflowInput,
    WorkflowLimits,
)
from tests.support import make_request
from tests.workflow_support import Environment, agent, reply, step, workflow


async def _until_idle(manager: TaskManager) -> None:
    while manager.stats().pending or manager.stats().running:  # noqa: ASYNC110 - bounded by the test
        await asyncio.sleep(0)


def _leftover() -> list[asyncio.Task[Any]]:
    current = asyncio.current_task()
    return [t for t in asyncio.all_tasks() if t is not current and not t.done()]


class TestResourceBounds:
    async def test_repeated_executions_do_not_accumulate_memory(self) -> None:
        registry = ToolRegistry()
        register_builtin_tools(registry)
        sink = InMemoryEventSink(max_events=50)

        async def one() -> None:
            await AgentRuntime(
                FakeLLMProvider([text_response("ok")]), registry, event_sink=sink
            ).execute(make_request())

        for _ in range(100):  # warm up caches and one-time allocations
            await one()
        gc.collect()
        tracemalloc.start()
        baseline, _ = tracemalloc.get_traced_memory()
        for _ in range(600):
            await one()
        gc.collect()
        grown, _ = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert (
            grown - baseline < 256 * 1024
        )  # 600 runs retain far less than 256 KiB: no per-run leak
        assert len(sink.events) <= 50  # the sink never grew past its bound

    async def test_the_task_manager_stays_bounded_over_many_tasks(self) -> None:
        manager = TaskManager(
            max_active=4, max_queued=8, max_stored_results=25, result_ttl_seconds=None
        )

        async def quick() -> TaskOutput:
            return TaskOutput()

        accepted = 0
        for _ in range(500):
            try:
                manager.submit("agent", quick)
                accepted += 1
            except Exception:
                await asyncio.sleep(0)
        await _until_idle(manager)
        assert accepted > 25
        assert manager.stats().stored_results == 25
        assert manager.owned_asyncio_tasks == 0
        await manager.shutdown()
        assert not _leftover()

    async def test_saturation_accepts_exactly_the_configured_capacity(self) -> None:
        manager = TaskManager(max_active=3, max_queued=5)
        gate = asyncio.Event()

        async def blocked() -> TaskOutput:
            await gate.wait()
            return TaskOutput()

        outcomes = []
        for _ in range(50):
            try:
                manager.submit("agent", blocked)
                outcomes.append(True)
            except Exception:
                outcomes.append(False)
        await asyncio.sleep(0)
        stats = manager.stats()
        assert sum(outcomes) == 8
        assert (stats.running, stats.pending) == (3, 5)
        assert manager.utilization() == 1.0
        gate.set()
        await manager.shutdown()

    async def test_mass_cancellation_leaves_nothing_behind(self) -> None:
        env = Environment(
            [agent("a")], {"a": lambda request: asyncio.sleep(3600, result=reply("never"))}
        )
        manager = TaskManager(max_active=100, max_queued=0)

        async def work() -> TaskOutput:
            return TaskOutput(await env.engine.run(workflow([step("a")]), WorkflowInput(input="x")))

        snapshots = [manager.submit("workflow", work) for _ in range(60)]
        await asyncio.sleep(0.05)
        results = await asyncio.gather(*(manager.cancel(s.task_id) for s in snapshots))
        await asyncio.sleep(0)
        assert {r.status.value for r in results} == {"cancelled"}
        assert not [t for t in _leftover() if t.get_name().startswith(("workflow-step-", "task-"))]
        await manager.shutdown()

    async def test_mass_timeouts_clean_up_after_themselves(self) -> None:
        class Hang:
            async def complete(self, request: LLMRequest) -> LLMResponse:
                await asyncio.sleep(3600)
                raise AssertionError

        reports = await asyncio.gather(
            *(
                AgentRuntime(Hang(), ToolRegistry()).execute(
                    make_request(
                        provider_timeout_seconds=0.02, max_provider_retries=0, timeout_seconds=5
                    )
                )
                for _ in range(50)
            )
        )
        assert {r.status.value for r in reports} == {"failed"}
        assert not _leftover()


class TestConcurrencyCorrectness:
    async def test_concurrent_workflows_do_not_mix_their_data(self) -> None:
        async def echo(request: LLMRequest) -> LLMResponse:
            await asyncio.sleep(0)
            return reply("ECHO:" + request.messages[-1].content.split("MARK-")[1][:6])

        env = Environment([agent("a")], {"a": echo})
        definition = workflow([step("a", include_input=True)])
        inputs = [f"MARK-{n:06d}" for n in range(80)]
        results = await asyncio.gather(
            *(env.engine.run(definition, WorkflowInput(input=i)) for i in inputs)
        )
        assert [r.output for r in results] == [f"ECHO:{i[5:]}" for i in inputs]
        assert len({r.run_id for r in results}) == 80

    async def test_sessions_under_contention_have_exactly_one_winner_per_version(self) -> None:
        store = InMemorySessionStore(ttl_seconds=None)
        await store.create("hot")
        outcomes = await asyncio.gather(
            *(store.append("hot", [Message.user("x")], expected_version=0) for _ in range(300)),
            return_exceptions=True,
        )
        assert sum(not isinstance(o, BaseException) for o in outcomes) == 1
        assert (await store.get("hot")).version == 1

    async def test_independent_sessions_proceed_in_parallel_without_conflicts(self) -> None:
        store = InMemorySessionStore(max_sessions=100, ttl_seconds=None)
        for n in range(60):
            await store.create(f"s{n}")

        async def writer(name: str) -> None:
            for version in range(15):
                await store.append(name, [Message.user("x")], expected_version=version)

        await asyncio.gather(*(writer(f"s{n}") for n in range(60)))
        versions = [(await store.get(f"s{n}")).version for n in range(60)]
        assert versions == [15] * 60

    async def test_workflow_budget_invariants_hold_under_randomized_contention(self) -> None:
        rng = random.Random(20261217)  # noqa: S311 - a seeded test schedule, not cryptography
        limits = WorkflowLimits(
            max_total_tokens=5000,
            max_steps=400,
            max_provider_requests=400,
            max_tool_calls=400,
            max_agent_invocations=500,
        )
        budget = WorkflowBudget(limits)
        reserved_now = 0
        peak = 0

        async def invoke() -> None:
            nonlocal reserved_now, peak
            agent_limits = ExecutionLimits(
                max_total_tokens=rng.randint(50, 900),
                max_steps=rng.randint(1, 5),
                max_provider_requests=rng.randint(1, 6),
                max_tool_calls=rng.randint(0, 4),
            )
            try:
                reservation = await budget.reserve(agent_limits, 60)
            except WorkflowBudgetExhausted:
                return
            reserved_now += reservation.tokens
            peak = max(peak, reserved_now + budget.tokens.total_tokens)
            await asyncio.sleep(rng.random() * 0.002)
            used = rng.randint(0, reservation.tokens)  # never more than reserved here
            reserved_now -= reservation.tokens
            budget.release(
                reservation,
                steps=1,
                provider_requests=1,
                tool_calls=0,
                usage=TokenUsage(completion_tokens=used),
            )

        async with asyncio.timeout(30):  # a deadlock would fail here instead of hanging CI
            await asyncio.gather(*(invoke() for _ in range(300)))
        assert peak <= limits.max_total_tokens
        assert budget.tokens.total_tokens <= limits.max_total_tokens
        assert budget.outstanding == 0
        assert budget.exceeded_dimension() is None


class TestApiUnderLocalLoad:
    async def test_a_burst_of_concurrent_requests_yields_only_expected_statuses(self) -> None:
        pytest.importorskip("fastapi")
        from ai_agent_engineering.api.app import create_app
        from tests.api_support import AUTH, api_settings, running

        app = create_app(
            api_settings(rate_limit_per_minute=60, rate_limit_burst=40, max_in_flight_requests=8)
        )
        async with running(app) as client:
            responses = await asyncio.gather(
                *(client.get("/api/v1/agents", headers=AUTH) for _ in range(150))
            )
            health = await asyncio.gather(*(client.get("/health") for _ in range(100)))
            snapshot = app.state.services.metrics.snapshot()
        codes = {r.status_code for r in responses}
        assert codes <= {200, 429, 503}  # admitted, rate limited, or shed: never an error
        assert 200 in codes
        assert {r.status_code for r in health} == {200}  # probes stay available under load
        assert app.state.services.metrics.series_count() < 100
        assert snapshot["http_in_flight_requests"]["series"][0]["value"] == 0

    async def test_a_burst_of_runs_respects_the_task_queue_and_drains(self) -> None:
        pytest.importorskip("fastapi")
        from ai_agent_engineering.api.app import create_app
        from tests.api_support import AUTH, api_settings, running, wait_for_task

        app = create_app(
            api_settings(rate_limit_per_minute=0, max_active_tasks=2, max_queued_tasks=6)
        )
        async with running(app) as client:
            responses = await asyncio.gather(
                *(
                    client.post(
                        "/api/v1/workflows/parallel-survey/run",
                        headers=AUTH,
                        json={"input": "x " * 20},
                    )
                    for _ in range(40)
                )
            )
            codes = [r.status_code for r in responses]
            ids = [r.json()["task_id"] for r in responses if r.status_code == 202]
            assert set(codes) <= {202, 429}
            assert 2 <= len(ids) <= 40
            for task_id in ids:
                await wait_for_task(client, task_id, 10)
            assert app.state.services.tasks.stats().running == 0


class TestBenchmarkHarness:
    async def test_the_benchmark_suite_runs_end_to_end_at_smoke_scale_and_reports_invariants(
        self,
    ) -> None:
        pytest.importorskip("fastapi")
        results = await run_benchmarks.run_all(scale=0.03)
        benchmarks = results["benchmarks"]
        assert results["environment"]["provider_mode"].startswith("simulated")
        queue = benchmarks["task_queue_saturation"]
        assert queue["accepted"] == queue["capacity_expected"]
        assert benchmarks["session_concurrency"]["contended_winners"] == 1
        assert benchmarks["cancellation_and_timeout_cleanup"]["leftover_tasks"] == 0
        assert benchmarks["cancellation_and_timeout_cleanup"]["timeouts"]["leftover_tasks"] == 0
        assert all(v["all_succeeded"] for v in benchmarks["concurrent_workflows"].values())
        assert {"in_process_asgi_agents", "loopback_http_agents"} <= set(benchmarks["api_latency"])
        assert "Benchmark results" in run_benchmarks.markdown(results)
