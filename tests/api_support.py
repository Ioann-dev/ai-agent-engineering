"""Helpers for driving the real ASGI application in-process."""

import asyncio
import json
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from typing import Any

import httpx2
from fastapi import FastAPI
from pydantic import SecretStr

from ai_agent_engineering.api.services import AppServices
from ai_agent_engineering.api.settings import ApiSettings
from ai_agent_engineering.config import Settings
from ai_agent_engineering.memory import SessionLeases
from ai_agent_engineering.metrics import MetricsRegistry
from ai_agent_engineering.tasks import TaskManager
from ai_agent_engineering.tracing import StructuredLogger
from ai_agent_engineering.workflow import WorkflowDefinition, WorkflowRegistry
from tests.workflow_support import Environment

TOKEN = "synthetic-token-0123456789abcdef"  # noqa: S105 - synthetic test credential
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def api_settings(**overrides: Any) -> ApiSettings:
    return ApiSettings(_env_file=None, token=SecretStr(TOKEN), **overrides)


def make_services(
    settings: ApiSettings,
    env: Environment,
    workflows: Sequence[WorkflowDefinition] = (),
    core: Settings | None = None,
    metrics: MetricsRegistry | None = None,
) -> AppServices:
    registry = WorkflowRegistry(env.registry)
    for definition in workflows:
        registry.register(definition)
    log = StructuredLogger()
    metrics = metrics or MetricsRegistry()
    return AppServices(
        api_settings=settings,
        agents=env.registry,
        workflows=registry,
        executor=env.executor,
        engine=env.engine,
        sessions=(core or Settings(_env_file=None)).session_store(),
        leases=SessionLeases(),
        tasks=TaskManager(
            max_active=settings.max_active_tasks,
            max_queued=settings.max_queued_tasks,
            max_stored_results=settings.max_stored_results,
            result_ttl_seconds=settings.result_ttl_seconds,
            logger=log,
            metrics=metrics,
        ),
        logger=log,
        metrics=metrics,
    )


@asynccontextmanager
async def running(
    app: FastAPI, peer: tuple[str, int] = ("127.0.0.1", 123)
) -> AsyncIterator[httpx2.AsyncClient]:
    """Run the app's lifespan (startup/shutdown) and talk to it over real ASGI."""
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app, client=peer), base_url="http://test"
        ) as client,
    ):
        yield client


async def wait_for_task(
    client: httpx2.AsyncClient, task_id: str, limit_seconds: float = 5.0
) -> dict[str, Any]:
    async with asyncio.timeout(limit_seconds):
        while True:
            response = await client.get(f"/api/v1/tasks/{task_id}", headers=AUTH)
            body: dict[str, Any] = response.json()
            if body["status"] in {"succeeded", "failed", "cancelled"}:
                return body
            await asyncio.sleep(0.005)


async def submit_and_wait(
    client: httpx2.AsyncClient, path: str, payload: dict[str, Any]
) -> dict[str, Any]:
    response = await client.post(path, headers=AUTH, json=payload)
    assert response.status_code == 202, response.text
    return await wait_for_task(client, response.json()["task_id"])


async def raw_request(
    app: FastAPI,
    method: str,
    path: str,
    headers: dict[str, str],
    chunks: Sequence[bytes],
) -> tuple[int, dict[str, Any]]:
    """Send a request at the ASGI level, with full control over headers and body chunks."""
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
        "client": ("127.0.0.1", 50000),
        "server": ("test", 80),
        "state": {},
    }
    pending = list(chunks) or [b""]
    sent: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        if pending:
            body = pending.pop(0)
            return {"type": "http.request", "body": body, "more_body": bool(pending)}
        await asyncio.sleep(3600)
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    await app(scope, receive, send)  # type: ignore[arg-type]
    status = next(m["status"] for m in sent if m["type"] == "http.response.start")
    body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return status, json.loads(body) if body else {}


class Gate:
    """A provider handler that blocks until released; records starts and cancellations."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.calls = 0
        self.cancelled = 0

    async def __call__(self, request: Any) -> Any:
        from tests.workflow_support import reply

        self.calls += 1
        self.started.set()
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        return reply("gated-result")
