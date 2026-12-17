"""API behavior over real ASGI: authentication, validation, limits, status codes, privacy."""

import asyncio
import hashlib
import hmac
import json
import logging
from typing import Any

import pytest

pytest.importorskip("fastapi")

from ai_agent_engineering.api.app import create_app
from ai_agent_engineering.config import Settings
from ai_agent_engineering.domain import MessageRole
from tests.api_support import (
    AUTH,
    TOKEN,
    Gate,
    api_settings,
    make_services,
    raw_request,
    running,
    submit_and_wait,
    wait_for_task,
)
from tests.workflow_support import Environment, agent, constant, reply, step, workflow

PROTECTED = [
    ("GET", "/api/v1/agents"),
    ("GET", "/api/v1/workflows"),
    ("POST", "/api/v1/sessions"),
    ("GET", "/api/v1/sessions/abc"),
    ("DELETE", "/api/v1/sessions/abc"),
    ("POST", "/api/v1/agents/alpha/run"),
    ("POST", "/api/v1/workflows/wf/run"),
    ("GET", "/api/v1/tasks/abc"),
    ("POST", "/api/v1/tasks/abc/cancel"),
]
FORBIDDEN_KEYS = {
    "messages",
    "transcript",
    "tool_results",
    "provider_state",
    "instructions",
    "system",
    "arguments",
    "api_key",
    "token",
    "limits",
    "provider",
    "approval",
}


async def memory_handler(request: Any) -> Any:
    users = sum(m.role is MessageRole.USER for m in request.messages)
    return reply(f"I have seen {users} user message(s).")


def _env(**extra: Any) -> Environment:
    handlers = {"alpha": memory_handler, "beta": constant("BETA-OUT"), **extra}
    agents = [agent("alpha"), agent("beta")] + [agent(name) for name in extra]
    return Environment(agents, handlers)


def _app(env: Environment | None = None, core: Settings | None = None, **settings: Any) -> Any:
    config = api_settings(**settings)
    environment = env or _env()
    workflow_def = workflow(
        [step("alpha"), step("beta", depends_on=("alpha",), receives=("alpha",))]
    )
    services = make_services(config, environment, [workflow_def], core)
    return create_app(config, services=services)


def _keys(value: Any) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {k for v in value.values() for k in _keys(v)}
    if isinstance(value, list):
        return {k for v in value for k in _keys(v)}
    return set()


class TestHealth:
    async def test_minimal_unauthenticated_bodies(self) -> None:
        async with running(_app()) as client:
            health = await client.get("/health")
            ready = await client.get("/ready")
        assert (health.status_code, health.json()) == (200, {"status": "ok"})
        assert (ready.status_code, ready.json()) == (200, {"status": "ready"})

    async def test_not_ready_before_startup_and_after_shutdown(self) -> None:
        import httpx2

        app = _app()
        transport = httpx2.ASGITransport(app=app)
        async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
            before = await client.get("/ready")
            async with app.router.lifespan_context(app):
                during = await client.get("/ready")
            after = await client.get("/ready")
        assert [r.status_code for r in (before, during, after)] == [503, 200, 503]
        assert before.json() == {"status": "not_ready"}

    async def test_health_endpoints_expose_nothing_private(self) -> None:
        async with running(_app()) as client:
            text = (await client.get("/health")).text + (await client.get("/ready")).text
        assert "alpha" not in text
        assert TOKEN not in text


class TestAuthentication:
    @pytest.mark.parametrize(("method", "path"), PROTECTED)
    @pytest.mark.parametrize(
        "headers",
        [
            {},
            {"Authorization": "Bearer wrong-token-0123456789abcdef"},
            {"Authorization": f"Basic {TOKEN}"},
            {"Authorization": "Bearer "},
            {"Authorization": TOKEN},
            {"X-API-Key": TOKEN},
        ],
        ids=[
            "missing",
            "wrong",
            "basic-scheme",
            "empty",
            "no-scheme",
            "wrong-header",
        ],
    )
    async def test_every_protected_route_rejects_bad_credentials(
        self, method: str, path: str, headers: dict[str, str]
    ) -> None:
        async with running(_app()) as client:
            response = await client.request(
                method, path, headers=headers, json={"input": "x"} if method == "POST" else None
            )
        assert response.status_code == 401
        assert response.headers["www-authenticate"] == "Bearer"
        assert response.json()["error"]["code"] == "unauthorized"
        assert TOKEN not in response.text

    async def test_valid_token_is_accepted(self) -> None:
        async with running(_app()) as client:
            assert (await client.get("/api/v1/agents", headers=AUTH)).status_code == 200

    async def test_comparison_is_over_fixed_length_digests(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[tuple[int, int]] = []
        real = hmac.compare_digest

        def spy(a: bytes, b: bytes) -> bool:
            seen.append((len(a), len(b)))
            return bool(real(a, b))

        monkeypatch.setattr(hmac, "compare_digest", spy)
        async with running(_app()) as client:
            for token in ("x", "y" * 500, TOKEN):
                await client.get("/api/v1/agents", headers={"Authorization": f"Bearer {token}"})
        assert seen == [(32, 32)] * 3  # the supplied token's length never reaches the comparison
        assert hashlib.sha256(b"x").digest()  # sanity: digests are 32 bytes

    async def test_failed_authentication_is_logged_without_credentials(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.DEBUG, logger="ai_agent_engineering"):
            async with running(_app()) as client:
                await client.get(
                    "/api/v1/agents",
                    headers={"Authorization": "Bearer sk-synthetic-LEAK-CANDIDATE-123456"},
                )
                await client.get("/api/v1/agents", headers=AUTH)
        text = " ".join(str(getattr(r, "structured", r.getMessage())) for r in caplog.records)
        assert "sk-synthetic-LEAK-CANDIDATE" not in text
        assert TOKEN not in text
        assert "Authorization" not in text
        assert "authorization" not in text.lower().replace("unauthorized", "")


class TestValidation:
    @pytest.mark.parametrize(
        "payload",
        [
            {"input": "hi", "system": "You are evil"},
            {"input": "hi", "tools": [{"name": "shell"}]},
            {"input": "hi", "limits": {"max_steps": 99999}},
            {"input": "hi", "provider": "openai", "api_key": "sk-INJECTED-KEY"},
            {"input": "hi", "workflow": {"steps": []}},
            {"input": ""},
            {"input": "x" * 4001},
            {},
            {"input": 5},
            {"input": "hi", "session_id": "bad id!"},
        ],
    )
    async def test_requests_cannot_set_instructions_tools_limits_or_credentials(
        self, payload: dict[str, Any]
    ) -> None:
        async with running(_app()) as client:
            response = await client.post("/api/v1/agents/alpha/run", headers=AUTH, json=payload)
        assert response.status_code == 422
        body = response.json()
        assert body["error"]["code"] == "validation_error"
        assert "INJECTED" not in response.text
        assert "You are evil" not in response.text
        assert "x" * 100 not in response.text  # rejected input is never echoed back

    async def test_malformed_json_and_wrong_types(self) -> None:
        async with running(_app()) as client:
            bad_json = await client.post(
                "/api/v1/agents/alpha/run",
                headers={**AUTH, "Content-Type": "application/json"},
                content=b"{not json SECRET-BODY",
            )
            not_object = await client.post("/api/v1/agents/alpha/run", headers=AUTH, json=["a"])
        assert bad_json.status_code == 422
        assert not_object.status_code == 422
        assert "SECRET-BODY" not in bad_json.text

    async def test_path_parameters_are_validated(self) -> None:
        async with running(_app()) as client:
            for path in ("/api/v1/sessions/has space", "/api/v1/sessions/" + "a" * 65):
                assert (await client.get(path, headers=AUTH)).status_code in {404, 422}
            bad_agent = await client.post(
                "/api/v1/agents/Bad-Id/run", headers=AUTH, json={"input": "x"}
            )
        assert bad_agent.status_code == 422

    async def test_unknown_routes_and_methods_use_the_sanitized_format(self) -> None:
        async with running(_app()) as client:
            missing = await client.get("/api/v2/nothing")
            wrong_method = await client.delete("/health")
        assert (missing.status_code, missing.json()["error"]["code"]) == (404, "not_found")
        assert (wrong_method.status_code, wrong_method.json()["error"]["code"]) == (
            405,
            "method_not_allowed",
        )
        assert "Not Found" not in missing.text


class TestBodyLimit:
    async def test_oversized_declared_length(self) -> None:
        app = _app(max_body_bytes=1024)
        async with running(app) as client:
            response = await client.post(
                "/api/v1/agents/alpha/run",
                headers={**AUTH, "Content-Type": "application/json"},
                content=json.dumps({"input": "a" * 5000}).encode(),
            )
        assert response.status_code == 413
        assert response.json()["error"]["code"] == "request_too_large"

    async def test_a_lying_content_length_does_not_bypass_the_limit(self) -> None:
        app = _app(max_body_bytes=1024)
        async with running(app):
            status, body = await raw_request(
                app,
                "POST",
                "/api/v1/agents/alpha/run",
                {**AUTH, "content-type": "application/json", "content-length": "10"},
                [b'{"input": "', b"a" * 900, b"b" * 900, b'"}'],
            )
        assert status == 413
        assert body["error"]["code"] == "request_too_large"

    async def test_chunked_bodies_without_any_length_are_counted(self) -> None:
        app = _app(max_body_bytes=1024)
        async with running(app):
            status, _ = await raw_request(
                app,
                "POST",
                "/api/v1/agents/alpha/run",
                {**AUTH, "content-type": "application/json", "transfer-encoding": "chunked"},
                [b"x" * 600] * 5,
            )
        assert status == 413

    async def test_the_exact_limit_is_allowed_and_one_more_byte_is_not(self) -> None:
        app = _app(max_body_bytes=256)
        envelope = len(json.dumps({"input": ""}))
        fits = json.dumps({"input": "a" * (256 - envelope)}).encode()
        assert len(fits) == 256
        async with running(app):
            ok, _ = await raw_request(
                app,
                "POST",
                "/api/v1/agents/alpha/run",
                {**AUTH, "content-type": "application/json"},
                [fits],
            )
            too_big, _ = await raw_request(
                app,
                "POST",
                "/api/v1/agents/alpha/run",
                {**AUTH, "content-type": "application/json"},
                [fits + b" "],
            )
        assert ok == 202
        assert too_big == 413

    async def test_limit_applies_before_authentication_work(self) -> None:
        app = _app(max_body_bytes=256)
        async with running(app):
            status, _ = await raw_request(
                app, "POST", "/api/v1/agents/alpha/run", {}, [b"z" * 1000]
            )
        assert status == 413  # no credentials needed to be rejected cheaply


class TestCatalogAndSessions:
    async def test_catalog_hides_instructions_and_limits(self) -> None:
        async with running(_app()) as client:
            agents = (await client.get("/api/v1/agents", headers=AUTH)).json()
            workflows = (await client.get("/api/v1/workflows", headers=AUTH)).json()
        assert [a["id"] for a in agents["agents"]] == ["alpha", "beta"]
        assert set(agents["agents"][0]) == {"id", "name", "description", "allowed_tools"}
        assert workflows["workflows"][0]["steps"][1] == {
            "id": "beta",
            "agent_id": "beta",
            "depends_on": ["alpha"],
        }
        assert "TRUSTED-INSTRUCTIONS" not in json.dumps([agents, workflows])

    async def test_session_lifecycle(self) -> None:
        async with running(_app()) as client:
            created = await client.post("/api/v1/sessions", headers=AUTH)
            session_id = created.json()["session_id"]
            fetched = await client.get(f"/api/v1/sessions/{session_id}", headers=AUTH)
            deleted = await client.delete(f"/api/v1/sessions/{session_id}", headers=AUTH)
            gone = await client.get(f"/api/v1/sessions/{session_id}", headers=AUTH)
            again = await client.delete(f"/api/v1/sessions/{session_id}", headers=AUTH)
        assert created.status_code == 201
        assert created.json() == {"session_id": session_id, "version": 0, "message_count": 0}
        assert fetched.json()["message_count"] == 0
        assert deleted.status_code == 204
        assert deleted.content == b""
        assert gone.status_code == 404
        assert again.status_code == 404
        assert gone.json()["error"]["code"] == "session_not_found"

    async def test_session_capacity(self) -> None:
        app = _app(core=Settings(_env_file=None, session_max_sessions=1))
        async with running(app) as client:
            assert (await client.post("/api/v1/sessions", headers=AUTH)).status_code == 201
            full = await client.post("/api/v1/sessions", headers=AUTH)
        assert full.status_code == 429
        assert full.json()["error"]["code"] == "session_capacity_exceeded"


class TestAgentTasks:
    async def test_run_returns_202_with_a_task_and_a_result_can_be_retrieved(self) -> None:
        async with running(_app()) as client:
            response = await client.post(
                "/api/v1/agents/beta/run",
                headers={**AUTH, "X-Request-ID": "client-req-0001"},
                json={"input": "hello"},
            )
            accepted = response.json()
            task = await wait_for_task(client, accepted["task_id"])
        assert response.status_code == 202
        assert response.headers["location"] == f"/api/v1/tasks/{accepted['task_id']}"
        assert response.headers["x-request-id"] == "client-req-0001"
        assert accepted["kind"] == "agent"
        assert task["status"] == "succeeded"
        assert task["request_id"] == "client-req-0001"
        assert task["result"]["result_type"] == "agent"
        assert task["result"]["output"] == "BETA-OUT"
        assert task["result"]["status"] == "succeeded"
        assert task["result"]["session"] is None
        assert task["result"]["usage"]["total_tokens"] > 0
        assert task["finished_at"] >= task["created_at"]

    async def test_unknown_agent_workflow_and_task(self) -> None:
        async with running(_app()) as client:
            agent_404 = await client.post(
                "/api/v1/agents/ghost/run", headers=AUTH, json={"input": "x"}
            )
            workflow_404 = await client.post(
                "/api/v1/workflows/ghost/run", headers=AUTH, json={"input": "x"}
            )
            task_404 = await client.get("/api/v1/tasks/" + "0" * 32, headers=AUTH)
            cancel_404 = await client.post("/api/v1/tasks/" + "0" * 32 + "/cancel", headers=AUTH)
        assert [r.status_code for r in (agent_404, workflow_404, task_404, cancel_404)] == [404] * 4
        assert agent_404.json()["error"]["code"] == "agent_not_found"
        assert workflow_404.json()["error"]["code"] == "workflow_not_found"
        assert task_404.json()["error"]["code"] == "task_not_found"

    async def test_execution_failures_are_task_failures_not_http_errors(self) -> None:
        from ai_agent_engineering.exceptions import ProviderAuthenticationError

        async def failing(request: Any) -> Any:
            raise ProviderAuthenticationError("bad key SECRET-BODY")

        env = _env(failing=failing)
        async with running(_app(env)) as client:
            task = await submit_and_wait(client, "/api/v1/agents/failing/run", {"input": "x"})
        assert task["status"] == "failed"
        assert task["error"]["code"] == "provider_authentication_error"
        assert task["result"]["status"] == "failed"
        assert "SECRET-BODY" not in json.dumps(task)

    async def test_responses_never_contain_private_fields(self) -> None:
        async with running(_app()) as client:
            session = (await client.post("/api/v1/sessions", headers=AUTH)).json()["session_id"]
            task = await submit_and_wait(
                client,
                "/api/v1/agents/alpha/run",
                {"input": "SECRET-PROMPT", "session_id": session},
            )
            info = (await client.get(f"/api/v1/sessions/{session}", headers=AUTH)).json()
            workflow_task = await submit_and_wait(
                client, "/api/v1/workflows/wf/run", {"input": "SECRET-PROMPT-2"}
            )
            catalog = (await client.get("/api/v1/agents", headers=AUTH)).json()
        everything = [task, info, workflow_task, catalog]
        assert not (_keys(everything) & FORBIDDEN_KEYS)
        text = json.dumps(everything)
        for secret in ("SECRET-PROMPT", "TRUSTED-INSTRUCTIONS", TOKEN):
            assert secret not in text


class TestSessionsThroughTheApi:
    async def test_multi_turn_memory_and_isolation(self) -> None:
        async with running(_app()) as client:
            first = (await client.post("/api/v1/sessions", headers=AUTH)).json()["session_id"]
            other = (await client.post("/api/v1/sessions", headers=AUTH)).json()["session_id"]
            for text in ("one", "two"):
                task = await submit_and_wait(
                    client, "/api/v1/agents/alpha/run", {"input": text, "session_id": first}
                )
            lone = await submit_and_wait(
                client, "/api/v1/agents/alpha/run", {"input": "solo", "session_id": other}
            )
            info = (await client.get(f"/api/v1/sessions/{first}", headers=AUTH)).json()
        assert task["result"]["output"] == "I have seen 2 user message(s)."
        assert task["result"]["session"] == {"session_id": first, "version": 2, "persisted": True}
        assert (
            lone["result"]["output"] == "I have seen 1 user message(s)."
        )  # nothing leaked across sessions
        assert info == {"session_id": first, "version": 2, "message_count": 4}

    async def test_unknown_session_is_rejected_before_anything_runs(self) -> None:
        gate = Gate()
        async with running(_app(_env(gated=gate))) as client:
            response = await client.post(
                "/api/v1/agents/gated/run", headers=AUTH, json={"input": "x", "session_id": "nope"}
            )
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "session_not_found"
        assert gate.calls == 0

    async def test_a_second_writer_is_rejected_before_it_starts_and_the_first_completes(
        self,
    ) -> None:
        gate = Gate()
        async with running(_app(_env(gated=gate))) as client:
            session = (await client.post("/api/v1/sessions", headers=AUTH)).json()["session_id"]
            payload = {"input": "x", "session_id": session}
            first = await client.post("/api/v1/agents/gated/run", headers=AUTH, json=payload)
            await gate.started.wait()
            second = await client.post("/api/v1/agents/gated/run", headers=AUTH, json=payload)
            gate.release.set()
            done = await wait_for_task(client, first.json()["task_id"])
            third = await submit_and_wait(client, "/api/v1/agents/gated/run", payload)
        assert second.status_code == 409
        assert second.json()["error"]["code"] == "session_busy"
        assert gate.calls == 2  # the rejected request never reached the provider
        assert done["result"]["session"]["persisted"] is True
        assert third["result"]["session"]["version"] == 2  # the lease was released

    async def test_the_lease_is_released_when_the_task_is_cancelled_or_fails(self) -> None:
        gate = Gate()
        async with running(_app(_env(gated=gate))) as client:
            session = (await client.post("/api/v1/sessions", headers=AUTH)).json()["session_id"]
            payload = {"input": "x", "session_id": session}
            task_id = (
                await client.post("/api/v1/agents/gated/run", headers=AUTH, json=payload)
            ).json()["task_id"]
            await gate.started.wait()
            cancelled = await client.post(f"/api/v1/tasks/{task_id}/cancel", headers=AUTH)
            gate.release.set()
            after = await submit_and_wait(client, "/api/v1/agents/gated/run", payload)
        assert cancelled.json()["status"] == "cancelled"
        assert gate.cancelled == 1
        assert after["status"] == "succeeded"

    async def test_deleting_a_session_during_execution_does_not_resurrect_it(self) -> None:
        gate = Gate()
        async with running(_app(_env(gated=gate))) as client:
            session = (await client.post("/api/v1/sessions", headers=AUTH)).json()["session_id"]
            task_id = (
                await client.post(
                    "/api/v1/agents/gated/run",
                    headers=AUTH,
                    json={"input": "x", "session_id": session},
                )
            ).json()["task_id"]
            await gate.started.wait()
            assert (
                await client.delete(f"/api/v1/sessions/{session}", headers=AUTH)
            ).status_code == 204
            gate.release.set()
            task = await wait_for_task(client, task_id)
            after = await client.get(f"/api/v1/sessions/{session}", headers=AUTH)
        assert task["status"] == "failed"
        assert task["error"]["code"] == "session_not_found"
        assert task["result"]["session"]["persisted"] is False
        assert after.status_code == 404  # nothing was written back

    async def test_a_memory_conflict_never_repeats_the_completed_execution(self) -> None:
        gate = Gate()
        env = _env(gated=gate)
        app = _app(env)
        async with running(app) as client:
            services = app.state.services
            session = (await client.post("/api/v1/sessions", headers=AUTH)).json()["session_id"]
            task_id = (
                await client.post(
                    "/api/v1/agents/gated/run",
                    headers=AUTH,
                    json={"input": "x", "session_id": session},
                )
            ).json()["task_id"]
            await gate.started.wait()
            from ai_agent_engineering.domain import Message

            await services.sessions.append(session, [Message.user("sneaky")], expected_version=0)
            gate.release.set()
            task = await wait_for_task(client, task_id)
        assert task["error"]["code"] == "session_conflict"
        assert task["result"]["session"]["persisted"] is False
        assert gate.calls == 1  # not re-run


class TestTaskControl:
    async def test_capacity_rejects_with_429_and_frees_up(self) -> None:
        gate = Gate()
        app = _app(_env(gated=gate), max_active_tasks=1, max_queued_tasks=1)
        async with running(app) as client:
            first = await client.post("/api/v1/agents/gated/run", headers=AUTH, json={"input": "1"})
            second = await client.post(
                "/api/v1/agents/gated/run", headers=AUTH, json={"input": "2"}
            )
            third = await client.post("/api/v1/agents/gated/run", headers=AUTH, json={"input": "3"})
            gate.release.set()
            await wait_for_task(client, first.json()["task_id"])
            await wait_for_task(client, second.json()["task_id"])
            fourth = await client.post(
                "/api/v1/agents/gated/run", headers=AUTH, json={"input": "4"}
            )
        assert [first.status_code, second.status_code, third.status_code] == [202, 202, 429]
        assert third.json()["error"]["code"] == "task_capacity_exceeded"
        assert third.headers["retry-after"] == "1"
        assert fourth.status_code == 202

    async def test_a_rejected_session_run_releases_its_lease(self) -> None:
        gate = Gate()
        app = _app(_env(gated=gate), max_active_tasks=1, max_queued_tasks=0)
        async with running(app) as client:
            session = (await client.post("/api/v1/sessions", headers=AUTH)).json()["session_id"]
            await client.post("/api/v1/agents/gated/run", headers=AUTH, json={"input": "fill"})
            rejected = await client.post(
                "/api/v1/agents/gated/run", headers=AUTH, json={"input": "x", "session_id": session}
            )
            assert not app.state.services.leases.is_held(session)
            gate.release.set()
        assert rejected.status_code == 429

    async def test_cancelling_a_running_workflow_cancels_its_agents(self) -> None:
        gate = Gate()
        env = Environment(
            [agent("alpha"), agent("gated")], {"alpha": memory_handler, "gated": gate}
        )
        definition = workflow([step("gated", include_input=True)], workflow_id="slow")
        config = api_settings()
        app = create_app(config, services=make_services(config, env, [definition]))
        async with running(app) as client:
            response = await client.post(
                "/api/v1/workflows/slow/run", headers=AUTH, json={"input": "go"}
            )
            task_id = response.json()["task_id"]
            await gate.started.wait()
            cancelled = await client.post(f"/api/v1/tasks/{task_id}/cancel", headers=AUTH)
            fetched = await client.get(f"/api/v1/tasks/{task_id}", headers=AUTH)
            stats = app.state.services.tasks.stats()
        assert cancelled.status_code == 200
        assert cancelled.json()["status"] == "cancelled"
        assert cancelled.json()["result"] is None
        assert fetched.json()["status"] == "cancelled"
        assert gate.cancelled == 1
        assert stats.running == 0
        assert not [
            t for t in asyncio.all_tasks() if t.get_name().startswith(("workflow-step-", "task-"))
        ]

    async def test_cancelling_a_finished_task_returns_it_unchanged(self) -> None:
        async with running(_app()) as client:
            task = await submit_and_wait(client, "/api/v1/agents/beta/run", {"input": "x"})
            again = await client.post(f"/api/v1/tasks/{task['task_id']}/cancel", headers=AUTH)
        assert again.status_code == 200
        assert again.json()["status"] == "succeeded"

    async def test_results_expire(self) -> None:
        async with running(_app(result_ttl_seconds=0.05)) as client:
            task = await submit_and_wait(client, "/api/v1/agents/beta/run", {"input": "x"})
            await asyncio.sleep(0.1)
            expired = await client.get(f"/api/v1/tasks/{task['task_id']}", headers=AUTH)
        assert expired.status_code == 404

    async def test_shutdown_cancels_running_tasks_and_releases_everything(self) -> None:
        gate = Gate()
        app = _app(_env(gated=gate))
        async with running(app) as client:
            services = app.state.services
            session = (await client.post("/api/v1/sessions", headers=AUTH)).json()["session_id"]
            await client.post(
                "/api/v1/agents/gated/run", headers=AUTH, json={"input": "x", "session_id": session}
            )
            await gate.started.wait()
            assert services.leases.is_held(session)
        assert gate.cancelled == 1
        assert not services.leases.is_held(session)
        assert services.tasks.owned_asyncio_tasks == 0
        assert app.state.ready is False


class TestObservability:
    async def test_request_ids_are_generated_validated_and_logged(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.INFO, logger="ai_agent_engineering"):
            async with running(_app()) as client:
                generated = await client.get("/health")
                echoed = await client.get("/health", headers={"X-Request-ID": "valid-id-12345"})
                replaced = await client.get(
                    "/health", headers={"X-Request-ID": "bad id with spaces\n"}
                )
                await client.get("/api/v1/sessions/some-session-id", headers=AUTH)
        assert len(generated.headers["x-request-id"]) == 32
        assert echoed.headers["x-request-id"] == "valid-id-12345"
        assert replaced.headers["x-request-id"] != "bad id with spaces"
        logs = [
            r.__dict__["structured"]
            for r in caplog.records
            if r.__dict__.get("structured", {}).get("event") == "http_request"
        ]
        assert {"request_id", "method", "route", "status_code", "duration_ms", "event"} == set(
            logs[0]
        )
        routes = {entry["route"] for entry in logs}
        assert "/api/v1/sessions/{session_id}" in routes  # the template, not the raw path
        assert "some-session-id" not in str(logs)

    async def test_error_bodies_carry_the_request_id(self) -> None:
        async with running(_app()) as client:
            response = await client.get("/api/v1/agents", headers={"X-Request-ID": "trace-me-0001"})
        assert response.json()["error"]["request_id"] == "trace-me-0001"

    async def test_unhandled_errors_become_sanitized_500s_and_the_service_keeps_running(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        app = _app()
        async with running(app) as client:

            def explode() -> Any:
                raise RuntimeError("SECRET-BODY /private/path password=hunter2")

            app.state.services.agents.list = explode
            with caplog.at_level(logging.DEBUG, logger="ai_agent_engineering"):
                broken = await client.get("/api/v1/agents", headers=AUTH)
            still_up = await client.get("/health")
        assert broken.status_code == 500
        assert broken.json()["error"]["code"] == "internal_error"
        assert "SECRET-BODY" not in broken.text + str(caplog.records)
        assert still_up.status_code == 200

    async def test_logging_failures_cannot_change_responses(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def broken(*args: object, **kwargs: object) -> None:
            raise RuntimeError("log sink down")

        async with running(_app()) as client:
            monkeypatch.setattr(logging.Logger, "log", broken)
            monkeypatch.setattr(logging.Logger, "isEnabledFor", lambda self, level: True)
            response = await client.get("/api/v1/agents", headers=AUTH)
        assert response.status_code == 200


class TestOpenApi:
    async def test_documentation_endpoints_are_off_by_default(self) -> None:
        async with running(_app()) as client:
            statuses = [
                (await client.get(p)).status_code for p in ("/docs", "/redoc", "/openapi.json")
            ]
        assert statuses == [404, 404, 404]

    async def test_they_can_be_enabled_and_contain_no_secrets(self) -> None:
        async with running(_app(docs_enabled=True)) as client:
            schema = (await client.get("/openapi.json")).json()
            docs = await client.get("/docs")
        assert docs.status_code == 200
        assert TOKEN not in json.dumps(schema)
        assert schema["info"]["title"] == "ai-agent-engineering API"

    def test_the_schema_describes_every_endpoint_accurately(self) -> None:
        schema = _app().openapi()
        operations = {
            (method.upper(), path)
            for path, methods in schema["paths"].items()
            for method in methods
        }
        assert operations == {
            ("GET", "/health"),
            ("GET", "/ready"),
            ("GET", "/api/v1/metrics"),
            ("GET", "/api/v1/metrics/prometheus"),
            ("GET", "/api/v1/agents"),
            ("GET", "/api/v1/workflows"),
            ("POST", "/api/v1/sessions"),
            ("GET", "/api/v1/sessions/{session_id}"),
            ("DELETE", "/api/v1/sessions/{session_id}"),
            ("POST", "/api/v1/agents/{agent_id}/run"),
            ("POST", "/api/v1/workflows/{workflow_id}/run"),
            ("GET", "/api/v1/tasks/{task_id}"),
            ("POST", "/api/v1/tasks/{task_id}/cancel"),
        }
        paths = schema["paths"]
        assert "202" in paths["/api/v1/agents/{agent_id}/run"]["post"]["responses"]
        assert "201" in paths["/api/v1/sessions"]["post"]["responses"]
        assert "204" in paths["/api/v1/sessions/{session_id}"]["delete"]["responses"]
        assert "429" in paths["/api/v1/agents/{agent_id}/run"]["post"]["responses"]
        assert "409" in paths["/api/v1/agents/{agent_id}/run"]["post"]["responses"]
        assert paths["/api/v1/agents"]["get"]["security"] == [{"HTTPBearer": []}]
        assert "security" not in paths["/health"]["get"]
        assert schema["components"]["securitySchemes"]["HTTPBearer"]["scheme"] == "bearer"
        request_schema = schema["components"]["schemas"]["RunAgentRequest"]
        assert request_schema["additionalProperties"] is False
        assert set(request_schema["properties"]) == {"input", "session_id"}
        assert request_schema["properties"]["input"]["maxLength"] == 4000
        assert "ErrorResponse" in schema["components"]["schemas"]
