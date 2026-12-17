"""Offline reliability and performance benchmarks.

WHAT THIS MEASURES: the overhead of this project's own orchestration code (runtime, policy,
workflow engine, task manager, session store, ASGI/HTTP layer) with **simulated, zero-latency
providers**. WHAT IT DOES NOT MEASURE: real LLM latency, network time, provider throughput or
cost. Real model calls take orders of magnitude longer than anything reported here.

Numbers depend on the machine and are only comparable between runs on the same machine under
similar load. No pass/fail thresholds are applied to timings.

    uv run python benchmarks/run_benchmarks.py --json out.json --markdown out.md [--scale 1.0]
"""

import argparse
import asyncio
import gc
import json
import os
import platform
import secrets
import statistics
import sys
import time
import tracemalloc
from collections.abc import Awaitable, Callable
from typing import Any

from ai_agent_engineering import __version__
from ai_agent_engineering.agents import AgentExecutor
from ai_agent_engineering.demo import (
    PARALLEL,
    SEQUENTIAL,
    build_demo_environment,
)
from ai_agent_engineering.domain import AgentRequest, ExecutionContext, ExecutionLimits, Message
from ai_agent_engineering.infrastructure import FakeLLMProvider, text_response
from ai_agent_engineering.memory import InMemorySessionStore
from ai_agent_engineering.runtime import AgentRuntime
from ai_agent_engineering.tasks import TaskManager, TaskOutput
from ai_agent_engineering.tools import ToolRegistry
from ai_agent_engineering.tools.builtin import register_builtin_tools
from ai_agent_engineering.workflow import WorkflowEngine, WorkflowInput

Result = dict[str, Any]


def make_request(**limits: Any) -> AgentRequest:
    return AgentRequest(
        messages=(Message.user("benchmark"),),
        context=ExecutionContext(limits=ExecutionLimits(**limits)),
    )


async def _await_task(client: Any, task_id: str, headers: dict[str, str]) -> None:
    while True:
        body = (await client.get(f"/api/v1/tasks/{task_id}", headers=headers)).json()
        if body["status"] not in {"pending", "running"}:
            return
        await asyncio.sleep(0)


async def _until_idle(manager: TaskManager) -> None:
    while manager.stats().pending or manager.stats().running:  # noqa: ASYNC110 - bench polling
        await asyncio.sleep(0)


def _stats(samples: list[float]) -> Result:
    ordered = sorted(samples)

    def pct(p: float) -> float:
        return ordered[min(len(ordered) - 1, int(p * len(ordered)))]

    return {
        "n": len(ordered),
        "median_ms": round(statistics.median(ordered) * 1000, 4),
        "p95_ms": round(pct(0.95) * 1000, 4),
        "p99_ms": round(pct(0.99) * 1000, 4),
        "max_ms": round(ordered[-1] * 1000, 4),
        "mean_ms": round(statistics.fmean(ordered) * 1000, 4),
    }


async def _timed(n: int, make: Callable[[], Awaitable[Any]], warmup: int = 10) -> list[float]:
    for _ in range(min(warmup, n)):
        await make()
    samples: list[float] = []
    for _ in range(n):
        start = time.perf_counter()
        await make()
        samples.append(time.perf_counter() - start)
    return samples


def _leftover_tasks() -> int:
    current = asyncio.current_task()
    return len([t for t in asyncio.all_tasks() if t is not current and not t.done()])


async def bench_single_agent(scale: float) -> Result:
    n = max(20, int(500 * scale))
    registry = ToolRegistry()
    register_builtin_tools(registry)

    async def plain() -> Any:
        return await AgentRuntime(FakeLLMProvider([text_response("ok")]), registry).execute(
            make_request()
        )

    async def with_tool() -> Any:
        from ai_agent_engineering.infrastructure import tool_call_response

        provider = FakeLLMProvider(
            [tool_call_response("c1", "text_stats", {"text": "hello world"}), text_response("ok")]
        )
        return await AgentRuntime(provider, registry).execute(make_request())

    return {
        "no_tools": _stats(await _timed(n, plain)),
        "one_tool_call": _stats(await _timed(n, with_tool)),
    }


async def bench_workflows(scale: float) -> Result:
    n = max(10, int(150 * scale))
    env = build_demo_environment()
    text = "Our service retries with backoff and deadlines " * 4

    async def seq() -> Any:
        return await env.engine.run(SEQUENTIAL, WorkflowInput(input=text))

    async def par() -> Any:
        return await env.engine.run(PARALLEL, WorkflowInput(input=text))

    sequential = _stats(await _timed(n, seq))
    parallel = _stats(await _timed(n, par))
    return {
        "sequential_3_agents": sequential,
        "parallel_survey_4_agents": parallel,
        "per_agent_overhead_ms_sequential": round(sequential["median_ms"] / 3, 4),
    }


async def bench_concurrent_workflows(scale: float) -> Result:
    env = build_demo_environment()
    out: Result = {}
    for concurrency in (10, 50, max(60, int(200 * scale))):
        start = time.perf_counter()
        results = await asyncio.gather(
            *(
                env.engine.run(PARALLEL, WorkflowInput(input=f"run {i} " * 10))
                for i in range(concurrency)
            )
        )
        elapsed = time.perf_counter() - start
        out[f"concurrency_{concurrency}"] = {
            "workflows": concurrency,
            "all_succeeded": all(r.status.value == "succeeded" for r in results),
            "wall_seconds": round(elapsed, 4),
            "workflows_per_second": round(concurrency / elapsed, 1),
            "leftover_tasks": _leftover_tasks(),
        }
    return out


async def bench_task_queue(scale: float) -> Result:
    manager = TaskManager(max_active=4, max_queued=16, max_stored_results=100)
    gate = asyncio.Event()

    async def blocked() -> TaskOutput:
        await gate.wait()
        return TaskOutput()

    attempts = 200
    accepted = rejected = 0
    for _ in range(attempts):
        try:
            manager.submit("agent", blocked)
            accepted += 1
        except Exception:
            rejected += 1
    for _ in range(3):
        await asyncio.sleep(0)  # let the first tasks start, as they would under real load
    saturated = manager.stats()
    start = time.perf_counter()
    gate.set()
    await _until_idle(manager)
    drain = time.perf_counter() - start

    async def quick() -> TaskOutput:
        return TaskOutput()

    n = max(200, int(2000 * scale))
    start = time.perf_counter()
    for _ in range(n):
        while True:
            try:
                manager.submit("agent", quick)
                break
            except Exception:
                await asyncio.sleep(0)
    await _until_idle(manager)
    throughput = n / (time.perf_counter() - start)
    stored = manager.stats().stored_results
    await manager.shutdown()
    return {
        "burst_attempts": attempts,
        "accepted": accepted,
        "rejected_at_capacity": rejected,
        "capacity_expected": 4 + 16,
        "pending_at_saturation": saturated.pending,
        "running_at_saturation": saturated.running,
        "drain_seconds": round(drain, 6),
        "sustained_tasks_per_second": round(throughput, 1),
        "stored_results_after": stored,
        "stored_results_limit": 100,
        "leftover_tasks": _leftover_tasks(),
    }


async def bench_sessions(scale: float) -> Result:
    store = InMemorySessionStore(max_sessions=1000, max_messages_per_session=1000, ttl_seconds=None)
    sessions, appends = 100, max(5, int(20 * scale))
    for s in range(sessions):
        await store.create(f"s{s}")

    async def writer(name: str) -> None:
        for version in range(appends):
            await store.append(name, [Message.user("x")], expected_version=version)

    start = time.perf_counter()
    await asyncio.gather(*(writer(f"s{s}") for s in range(sessions)))
    elapsed = time.perf_counter() - start
    await store.create("hot")
    outcomes = await asyncio.gather(
        *(store.append("hot", [Message.user("x")], expected_version=0) for _ in range(200)),
        return_exceptions=True,
    )
    winners = sum(not isinstance(o, BaseException) for o in outcomes)
    return {
        "independent_sessions": sessions,
        "appends_each": appends,
        "appends_per_second": round(sessions * appends / elapsed, 1),
        "contended_writers": 200,
        "contended_winners": winners,
        "contended_conflicts": 200 - winners,
        "final_hot_version": (await store.get("hot")).version,
    }


class _Hang:
    async def complete(self, request: Any) -> Any:
        await asyncio.sleep(3600)


async def bench_cancellation(scale: float) -> Result:
    env = build_demo_environment()

    def hanging(definition: Any) -> Any:
        return _Hang()

    engine = WorkflowEngine(AgentExecutor(env.agents, hanging))
    manager = TaskManager(max_active=200, max_queued=0)
    count = max(20, int(100 * scale))

    async def work() -> TaskOutput:
        return TaskOutput(await engine.run(SEQUENTIAL, WorkflowInput(input="x")))

    snapshots = [manager.submit("workflow", work) for _ in range(count)]
    await asyncio.sleep(0.05)
    start = time.perf_counter()
    results = await asyncio.gather(*(manager.cancel(s.task_id) for s in snapshots))
    elapsed = time.perf_counter() - start
    await asyncio.sleep(0)
    out: Result = {
        "workflows_cancelled": count,
        "all_cancelled": all(r.status.value == "cancelled" for r in results),
        "seconds_to_cancel_all": round(elapsed, 4),
        "leftover_tasks": _leftover_tasks(),
    }
    # timeout cleanup: a provider that never answers, bounded by the per-request timeout
    start = time.perf_counter()
    reports = await asyncio.gather(
        *(
            AgentRuntime(_Hang(), ToolRegistry()).execute(
                make_request(
                    provider_timeout_seconds=0.05, max_provider_retries=0, timeout_seconds=5
                )
            )
            for _ in range(count)
        )
    )
    out["timeouts"] = {
        "executions": count,
        "all_failed_cleanly": all(r.status.value == "failed" for r in reports),
        "wall_seconds": round(time.perf_counter() - start, 4),
        "leftover_tasks": _leftover_tasks(),
    }
    await manager.shutdown()
    return out


async def bench_memory(scale: float) -> Result:
    env = build_demo_environment()
    registry = ToolRegistry()
    register_builtin_tools(registry)
    total = max(300, int(3000 * scale))
    checkpoints = {total // 5, total // 2, total}
    gc.collect()
    tracemalloc.start()
    samples: dict[int, Result] = {}
    for i in range(1, total + 1):
        await AgentRuntime(FakeLLMProvider([text_response("ok")]), registry).execute(make_request())
        if i % 10 == 0:
            await env.engine.run(SEQUENTIAL, WorkflowInput(input="memory probe " * 5))
        if i in checkpoints:
            gc.collect()
            current, peak = tracemalloc.get_traced_memory()
            samples[i] = {
                "executions": i,
                "traced_kib": round(current / 1024, 1),
                "peak_kib": round(peak / 1024, 1),
                "gc_objects": len(gc.get_objects()),
            }
    tracemalloc.stop()
    keys = sorted(samples)
    return {
        "checkpoints": [samples[k] for k in keys],
        "growth_kib_between_first_and_last_checkpoint": round(
            samples[keys[-1]]["traced_kib"] - samples[keys[0]]["traced_kib"], 1
        ),
        "growth_objects_between_first_and_last_checkpoint": samples[keys[-1]]["gc_objects"]
        - samples[keys[0]]["gc_objects"],
        "note": "tracemalloc adds overhead; absolute numbers are inflated, growth is what matters",
    }


async def bench_api(scale: float) -> Result:
    import httpx2
    import uvicorn
    from pydantic import SecretStr

    from ai_agent_engineering.api.app import create_app
    from ai_agent_engineering.api.settings import ApiSettings

    token = secrets.token_urlsafe(32)  # generated per run; never stored or printed
    settings = ApiSettings(
        _env_file=None,
        token=SecretStr(token),
        rate_limit_per_minute=0,
        auth_failure_limit=0,
        max_in_flight_requests=1000,
    )
    headers = {"Authorization": f"Bearer {token}"}
    app = create_app(settings)
    out: Result = {}

    async def run_load(
        client: httpx2.AsyncClient, path: str, total: int, concurrency: int
    ) -> Result:
        latencies: list[float] = []
        statuses: dict[int, int] = {}
        queue: asyncio.Queue[int] = asyncio.Queue()
        for i in range(total):
            queue.put_nowait(i)

        async def worker() -> None:
            while not queue.empty():
                queue.get_nowait()
                start = time.perf_counter()
                response = await client.get(path, headers=headers)
                latencies.append(time.perf_counter() - start)
                statuses[response.status_code] = statuses.get(response.status_code, 0) + 1

        began = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(concurrency)))
        wall = time.perf_counter() - began
        return {
            **_stats(latencies),
            "requests": total,
            "concurrency": concurrency,
            "requests_per_second": round(total / wall, 1),
            "statuses": statuses,
        }

    total = max(100, int(1000 * scale))
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app), base_url="http://bench"
        ) as client,
    ):
        out["in_process_asgi_health"] = await run_load(client, "/health", total, 20)
        out["in_process_asgi_agents"] = await run_load(client, "/api/v1/agents", total, 20)
        latencies: list[float] = []
        for _ in range(max(20, total // 10)):
            start = time.perf_counter()
            accepted = await client.post(
                "/api/v1/workflows/engineering-brief/run",
                headers=headers,
                json={"input": "latency probe " * 10},
            )
            task_id = accepted.json()["task_id"]
            await _await_task(client, task_id, headers)
            latencies.append(time.perf_counter() - start)
        out["in_process_asgi_workflow_submit_to_result"] = _stats(latencies)
    server = uvicorn.Server(
        uvicorn.Config(
            create_app(settings), host="127.0.0.1", port=0, log_config=None, access_log=False
        )
    )
    serving = asyncio.create_task(server.serve())
    while not server.started:  # noqa: ASYNC110 - uvicorn only exposes a polled flag
        await asyncio.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    try:
        async with httpx2.AsyncClient(base_url=f"http://127.0.0.1:{port}") as client:
            out["loopback_http_health"] = await run_load(client, "/health", total, 20)
            out["loopback_http_agents"] = await run_load(client, "/api/v1/agents", total, 20)
    finally:
        server.should_exit = True
        await serving
    return out


def environment() -> Result:
    return {
        "package_version": __version__,
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "provider_mode": "simulated (rule-based/scripted, zero latency). Not real LLM latency.",
        "http_client": "httpx2 (in-process ASGI transport and a real loopback socket to uvicorn)",
        "event_loop": "asyncio default (single process, single thread)",
    }


async def run_all(scale: float = 1.0, skip_api: bool = False) -> Result:
    results: Result = {"environment": environment(), "scale": scale, "benchmarks": {}}
    plan: list[tuple[str, Callable[[float], Awaitable[Result]]]] = [
        ("single_agent_execution", bench_single_agent),
        ("workflow_orchestration", bench_workflows),
        ("concurrent_workflows", bench_concurrent_workflows),
        ("task_queue_saturation", bench_task_queue),
        ("session_concurrency", bench_sessions),
        ("cancellation_and_timeout_cleanup", bench_cancellation),
        ("repeated_execution_memory", bench_memory),
    ]
    if not skip_api:
        plan.append(("api_latency", bench_api))
    for name, bench in plan:
        results["benchmarks"][name] = await bench(scale)
    return results


def markdown(results: Result) -> str:
    env = results["environment"]
    lines = [
        "# Benchmark results",
        "",
        "Offline, simulated providers. See docs/performance.md for methodology.",
        "",
        "## Environment",
        "",
    ]
    lines += [f"- **{k}**: {v}" for k, v in env.items()]
    lines += [
        "",
        f"Scale factor: {results['scale']}",
        "",
        "```json",
        json.dumps(results["benchmarks"], indent=2),
        "```",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scale", type=float, default=1.0, help="1.0 = full size; use 0.05 for a smoke run"
    )
    parser.add_argument("--json")
    parser.add_argument("--markdown")
    parser.add_argument("--skip-api", action="store_true")
    args = parser.parse_args(argv)
    results = asyncio.run(run_all(args.scale, args.skip_api))
    if args.json:
        with open(args.json, "w") as handle:
            json.dump(results, handle, indent=2)
    if args.markdown:
        with open(args.markdown, "w") as handle:
            handle.write(markdown(results))
    if not (args.json or args.markdown):
        print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
