"""Middleware, entrypoint and service wiring paths that ordinary requests do not reach."""

import asyncio
import logging
import sys
from typing import Any

import pytest
from pydantic import SecretStr

pytest.importorskip("fastapi")

import httpx2

from ai_agent_engineering.api import __main__ as entrypoint
from ai_agent_engineering.api.app import create_app
from ai_agent_engineering.api.middleware import BodyLimitMiddleware, RequestContextMiddleware
from ai_agent_engineering.api.services import build_services
from ai_agent_engineering.config import Settings
from ai_agent_engineering.tasks import TaskManager
from ai_agent_engineering.tracing import StructuredLogger
from tests.api_support import (
    AUTH,
    TOKEN,
    Gate,
    api_settings,
    make_services,
    running,
    submit_and_wait,
    wait_for_task,
)
from tests.workflow_support import Environment, agent, constant


async def _drive(
    app: Any, scope_type: str = "http", body: list[dict[str, Any]] | None = None
) -> list[dict[str, Any]]:
    messages = list(body or [{"type": "http.request", "body": b"", "more_body": False}])
    sent: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        if messages:
            return messages.pop(0)
        await asyncio.sleep(3600)
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    scope = {
        "type": scope_type,
        "method": "POST",
        "path": "/x",
        "headers": [(b"content-length", b"0")],
        "state": {},
    }
    await app(scope, receive, send)
    return sent


class TestMiddleware:
    async def test_non_http_scopes_pass_straight_through(self) -> None:
        seen: list[str] = []

        async def app(scope: Any, receive: Any, send: Any) -> None:
            seen.append(scope["type"])

        logger = StructuredLogger()
        await _drive(RequestContextMiddleware(app, logger), "lifespan")
        await _drive(BodyLimitMiddleware(app, 10), "websocket")
        assert seen == ["lifespan", "websocket"]

    async def test_an_exception_before_any_response_becomes_a_sanitized_500(self) -> None:
        async def app(scope: Any, receive: Any, send: Any) -> None:
            raise RuntimeError("SECRET-BODY")

        sent = await _drive(RequestContextMiddleware(app, StructuredLogger()))
        assert sent[0]["status"] == 500
        assert b"SECRET-BODY" not in b"".join(m.get("body", b"") for m in sent)
        assert any(h[0] == b"x-request-id" for h in sent[0]["headers"])

    async def test_an_exception_after_the_response_started_adds_nothing(self) -> None:
        async def app(scope: Any, receive: Any, send: Any) -> None:
            await send({"type": "http.response.start", "status": 200, "headers": []})
            raise RuntimeError("late failure")

        sent = await _drive(RequestContextMiddleware(app, StructuredLogger()))
        assert [m["type"] for m in sent] == ["http.response.start"]

    async def test_a_client_that_disconnects_mid_body_is_dropped_quietly(self) -> None:
        called = False

        async def app(scope: Any, receive: Any, send: Any) -> None:
            nonlocal called
            called = True

        sent = await _drive(
            BodyLimitMiddleware(app, 100),
            body=[
                {"type": "http.request", "body": b"ab", "more_body": True},
                {"type": "http.disconnect"},
            ],
        )
        assert sent == []
        assert not called

    async def test_the_app_may_keep_listening_after_the_body_was_replayed(self) -> None:
        async def app(scope: Any, receive: Any, send: Any) -> None:
            first = await receive()
            assert first["body"] == b"hello"
            follow_up = await receive()  # Starlette waits for a disconnect like this
            await send({"type": "http.response.start", "status": 204, "headers": []})
            await send({"type": "http.response.body", "body": follow_up["type"].encode()})

        sent = await _drive(
            BodyLimitMiddleware(app, 100),
            body=[
                {"type": "http.request", "body": b"hello", "more_body": False},
                {"type": "http.disconnect"},
            ],
        )
        assert sent[1]["body"] == b"http.disconnect"


class TestServiceNotReady:
    async def test_requests_before_startup_get_503(self) -> None:
        app = create_app(api_settings())
        async with httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app), base_url="http://t"
        ) as client:
            response = await client.get("/api/v1/agents", headers=AUTH)
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "unavailable"


class TestServicesWiring:
    async def test_default_wiring_is_offline_and_uses_the_demo_agents(self) -> None:
        services = build_services(api_settings(), Settings(_env_file=None))
        assert [a.id for a in services.agents.list()] == ["analysis", "research", "review"]
        assert services.closers == []
        assert await services.shutdown() == 0

    async def test_an_explicitly_selected_provider_is_shared_and_closed_on_shutdown(self) -> None:
        pytest.importorskip("openai")
        core = Settings(
            _env_file=None,
            llm_provider="openai",
            openai_api_key=SecretStr("sk-synthetic-xyz"),
            openai_model="some-model",
        )
        services = build_services(api_settings(), core)
        assert len(services.closers) == 1
        first = services.executor.runtime_for(services.agents.get("research"))
        second = services.executor.runtime_for(services.agents.get("review"))
        assert first._provider is second._provider
        assert await services.shutdown() == 0  # closes the provider without any request being made

    async def test_a_session_deleted_while_the_task_was_queued_fails_the_task_cleanly(self) -> None:
        gate = Gate()
        env = Environment(
            [agent("gated"), agent("quick")], {"gated": gate, "quick": constant("ok")}
        )
        config = api_settings(max_active_tasks=1)
        app = create_app(config, services=make_services(config, env))
        async with running(app) as client:
            session = (await client.post("/api/v1/sessions", headers=AUTH)).json()["session_id"]
            await client.post("/api/v1/agents/gated/run", headers=AUTH, json={"input": "block"})
            queued = await client.post(
                "/api/v1/agents/quick/run", headers=AUTH, json={"input": "x", "session_id": session}
            )
            await gate.started.wait()
            await client.delete(f"/api/v1/sessions/{session}", headers=AUTH)
            gate.release.set()
            task = await wait_for_task(client, queued.json()["task_id"])
        assert task["status"] == "failed"
        assert task["error"]["code"] == "session_not_found"
        assert task["result"] is None

    async def test_workflow_tasks_report_workflow_failures_as_task_failures(self) -> None:
        from ai_agent_engineering.exceptions import ProviderAuthenticationError
        from tests.workflow_support import step, workflow

        async def failing(request: Any) -> Any:
            raise ProviderAuthenticationError("SECRET-BODY")

        env = Environment([agent("bad")], {"bad": failing})
        config = api_settings()
        app = create_app(
            config, services=make_services(config, env, [workflow([step("bad")], workflow_id="wf")])
        )
        async with running(app) as client:
            task = await submit_and_wait(client, "/api/v1/workflows/wf/run", {"input": "x"})
        assert task["status"] == "failed"
        assert task["error"]["code"] == "workflow_step_failed"
        assert task["result"]["status"] == "failed"
        assert "SECRET-BODY" not in str(task)


class TestEntrypoint:
    def test_module_execution_exits_with_the_status_of_main(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
    ) -> None:
        import runpy

        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("AGENT_API_TOKEN", raising=False)
        monkeypatch.delitem(sys.modules, "ai_agent_engineering.api.__main__")
        with pytest.raises(SystemExit) as info:
            runpy.run_module("ai_agent_engineering.api.__main__", run_name="__main__")
        assert info.value.code == 2

    def test_missing_token_is_a_configuration_error_not_a_crash(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Any
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("AGENT_API_TOKEN", raising=False)
        assert entrypoint.main() == 2
        assert "AGENT_API_TOKEN" in capsys.readouterr().err

    def test_serves_on_the_configured_loopback_address_without_access_logs(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import uvicorn

        captured: dict[str, Any] = {}
        monkeypatch.setenv("AGENT_API_TOKEN", TOKEN)
        monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: captured.update(kwargs, app=app))
        package_logger = logging.getLogger("ai_agent_engineering")
        before = list(package_logger.handlers)
        try:
            assert entrypoint.main() == 0
        finally:
            package_logger.handlers[:] = before
            package_logger.propagate = True
        assert captured["host"] == "127.0.0.1"
        assert captured["port"] == 8000
        assert captured["access_log"] is False
        assert captured["log_config"] is None
        assert captured["server_header"] is False
        assert captured["proxy_headers"] is False

    def test_a_missing_api_extra_gives_an_actionable_message(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setenv("AGENT_API_TOKEN", TOKEN)
        monkeypatch.setitem(sys.modules, "uvicorn", None)
        assert entrypoint.main() == 2
        assert "ai-agent-engineering[api]" in capsys.readouterr().err


async def test_task_manager_keeps_one_terminal_state_even_if_finished_twice() -> None:
    from ai_agent_engineering.tasks import TaskOutput, TaskStatus

    manager = TaskManager()

    async def work() -> TaskOutput:
        return TaskOutput()

    snapshot = manager.submit("k", work)
    await asyncio.sleep(0.01)
    record = manager._records[snapshot.task_id]
    manager._finish(record, TaskStatus.CANCELLED)  # a late, conflicting finish
    assert manager.get(snapshot.task_id).status is TaskStatus.SUCCEEDED


def test_gauges_are_skipped_until_the_services_exist() -> None:
    from ai_agent_engineering.metrics import MetricsRegistry

    registry = MetricsRegistry()
    create_app(api_settings(), metrics=registry)
    assert registry.snapshot()["tasks_active"]["series"] == []  # type: ignore[index]
