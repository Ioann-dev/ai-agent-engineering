"""End-to-end offline flows: the default demo environment through the real ASGI app,
the runnable demonstrations, and a real local HTTP server on a loopback socket."""

import runpy
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastapi")

import httpx2

from ai_agent_engineering.api.app import create_app
from tests.api_support import AUTH, TOKEN, api_settings, running, submit_and_wait

LONG = (
    "Our payment service retries failed calls with exponential backoff and strict deadlines, "
    "and every endpoint must be idempotent so a repeated request never charges a customer twice."
)
ROOT = Path(__file__).parents[2]


@pytest.fixture
def app() -> Any:
    return create_app(api_settings())  # default wiring: demo agents, simulated model, no network


async def test_the_default_application_lists_the_demo_agents_and_workflows(app: Any) -> None:
    async with running(app) as client:
        agents = (await client.get("/api/v1/agents", headers=AUTH)).json()["agents"]
        workflows = (await client.get("/api/v1/workflows", headers=AUTH)).json()["workflows"]
    assert {a["id"]: a["allowed_tools"] for a in agents} == {
        "analysis": ["calculator", "text_stats"],
        "research": ["reference_lookup"],
        "review": ["calculator"],
    }
    assert [w["id"] for w in workflows] == ["engineering-brief", "parallel-survey", "routed-review"]


async def test_sequential_parallel_and_routed_workflows_over_http(app: Any) -> None:
    async with running(app) as client:
        sequential = await submit_and_wait(
            client, "/api/v1/workflows/engineering-brief/run", {"input": LONG}
        )
        parallel = await submit_and_wait(
            client, "/api/v1/workflows/parallel-survey/run", {"input": LONG}
        )
        approved = await submit_and_wait(
            client, "/api/v1/workflows/routed-review/run", {"input": LONG}
        )
        rejected = await submit_and_wait(
            client, "/api/v1/workflows/routed-review/run", {"input": "short"}
        )
    assert sequential["result"]["output"].startswith("APPROVED")
    assert [s["status"] for s in sequential["result"]["steps"]] == ["succeeded"] * 3
    assert [h["source_step"] for h in sequential["result"]["handoffs"]] == ["research", "analyze"]
    assert parallel["result"]["stats"]["peak_parallelism"] == 2
    steps = {s["step_id"]: s["status"] for s in approved["result"]["steps"]}
    assert (steps["publish"], steps["supplement"]) == ("succeeded", "skipped")
    steps = {s["step_id"]: s["status"] for s in rejected["result"]["steps"]}
    assert (steps["publish"], steps["supplement"]) == ("skipped", "succeeded")
    for task in (sequential, parallel, approved, rejected):
        assert task["status"] == "succeeded"
        assert task["result"]["usage"]["total_tokens"] > 0


async def test_an_agent_run_with_a_session_over_http(app: Any) -> None:
    async with running(app) as client:
        session = (await client.post("/api/v1/sessions", headers=AUTH)).json()["session_id"]
        task = await submit_and_wait(
            client,
            "/api/v1/agents/research/run",
            {"input": "What is a circuit breaker?", "session_id": session},
        )
    assert task["status"] == "succeeded"
    assert task["result"]["output"].startswith("RESEARCH term=circuit_breaker")
    assert task["result"]["session"]["persisted"] is True
    assert task["result"]["stats"]["tool_calls_succeeded"] == 1


async def test_side_effecting_tools_are_not_part_of_the_demo_surface(app: Any) -> None:
    async with running(app):
        services = app.state.services
    for definition in services.agents.list():
        for name in definition.allowed_tools:
            assert services.agents.tools.get(name).side_effect.value == "read_only"


def test_the_multi_agent_demo_runs_and_shows_each_capability(
    capsys: pytest.CaptureFixture[str],
) -> None:
    runpy.run_path(str(ROOT / "examples" / "multi_agent_demo.py"), run_name="__main__")
    output = capsys.readouterr().out
    assert "SIMULATED" in output
    assert "peak_parallelism=2" in output
    assert "trust=untrusted_model_output" in output
    assert "-> branch 'supplement' ran" in output
    assert "-> branch 'publish' ran" in output
    assert "status=cancelled; background tasks left: 0" in output
    assert "status=limit_exceeded (budget_exceeded)" in output


def test_the_api_demo_talks_to_a_real_local_server(capsys: pytest.CaptureFixture[str]) -> None:
    runpy.run_path(str(ROOT / "examples" / "api_demo.py"), run_name="__main__")
    output = capsys.readouterr().out
    assert "Serving on http://127.0.0.1:" in output
    assert "no token  -> 401 unauthorized" in output
    assert "task: succeeded | RESEARCH term=idempotency" in output
    assert "workflow: succeeded" in output
    assert "server stopped cleanly" in output
    assert "Bearer" not in output


async def _raw_http(port: int, head: str, body: bytes) -> bytes:
    import asyncio

    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(head.encode() + body)
    await writer.drain()
    raw = await asyncio.wait_for(reader.read(65536), 5)
    writer.close()
    return raw


async def test_body_limits_on_a_real_loopback_socket() -> None:
    import asyncio

    import uvicorn

    server = uvicorn.Server(
        uvicorn.Config(
            create_app(api_settings(max_body_bytes=512)),
            host="127.0.0.1",
            port=0,
            log_config=None,
            access_log=False,
        )
    )
    serving = asyncio.create_task(server.serve())
    async with asyncio.timeout(10):
        while not server.started:  # noqa: ASYNC110 - uvicorn only exposes a polled flag
            await asyncio.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    head = (
        f"POST /api/v1/agents/research/run HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {TOKEN}\r\n"
        "Content-Type: application/json\r\nConnection: close\r\n"
    )
    try:
        declared = await _raw_http(port, head + "Content-Length: 2000\r\n\r\n", b"x" * 2000)
        chunked_body = b"".join(b"100\r\n" + b"y" * 256 + b"\r\n" for _ in range(8)) + b"0\r\n\r\n"
        chunked = await _raw_http(port, head + "Transfer-Encoding: chunked\r\n\r\n", chunked_body)
        async with httpx2.AsyncClient(base_url=f"http://127.0.0.1:{port}") as client:
            health = await client.get("/health")
    finally:
        server.should_exit = True
        await serving
    assert declared.startswith(b"HTTP/1.1 413")  # honest oversized length: rejected up front
    assert chunked.startswith(b"HTTP/1.1 413")  # no Content-Length at all: counted on actual bytes
    assert health.status_code == 200
