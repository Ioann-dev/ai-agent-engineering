"""API resource protection, consistent failures and sensitive-response handling."""

import asyncio
import json
from collections.abc import MutableMapping
from typing import Any

import pytest

pytest.importorskip("httpx2")
pytest.importorskip("fastapi")

import httpx2

from ai_agent_engineering.api.app import create_app
from ai_agent_engineering.api.guards import InFlightCounter
from ai_agent_engineering.api.middleware import AdmissionMiddleware
from ai_agent_engineering.metrics import MetricsRegistry
from tests.api_support import (
    AUTH,
    TOKEN,
    Gate,
    api_settings,
    make_services,
    raw_request,
    running,
    submit_and_wait,
)
from tests.workflow_support import Environment, agent, constant

pytestmark = pytest.mark.security

REQUIRED_HEADERS = {
    "cache-control": "no-store",
    "x-content-type-options": "nosniff",
    "referrer-policy": "no-referrer",
}


def _app(**settings: Any) -> Any:
    metrics = MetricsRegistry()
    env = Environment([agent("echo")], {"echo": constant("MODEL-GENERATED-TEXT")}, metrics=metrics)
    config = api_settings(**settings)
    return create_app(config, services=make_services(config, env, metrics=metrics))


class TestResponseHeaders:
    async def test_every_kind_of_response_is_uncacheable_and_not_sniffable(self) -> None:
        app = _app(max_body_bytes=256, auth_failure_limit=0)
        async with running(app) as client:
            responses = {
                "200": await client.get("/api/v1/agents", headers=AUTH),
                "health": await client.get("/health"),
                "401": await client.get("/api/v1/agents"),
                "404": await client.get("/nothing"),
                "405": await client.delete("/health"),
                "413": await client.post(
                    "/api/v1/agents/echo/run", headers=AUTH, content=b"x" * 1000
                ),
                "422": await client.post("/api/v1/agents/echo/run", headers=AUTH, json={}),
                "202": await client.post(
                    "/api/v1/agents/echo/run", headers=AUTH, json={"input": "i"}
                ),
            }
        assert {k: r.status_code for k, r in responses.items()} == {
            "200": 200,
            "health": 200,
            "401": 401,
            "404": 404,
            "405": 405,
            "413": 413,
            "422": 422,
            "202": 202,
        }
        for name, response in responses.items():
            for header, value in REQUIRED_HEADERS.items():
                assert response.headers[header] == value, (name, header)
            assert "default-src 'none'" in response.headers["content-security-policy"], name
            assert response.headers["x-frame-options"] == "DENY"

    async def test_task_results_with_model_output_are_not_cacheable(self) -> None:
        async with running(_app()) as client:
            accepted = await client.post(
                "/api/v1/agents/echo/run", headers=AUTH, json={"input": "i"}
            )
            await submit_and_wait(client, "/api/v1/agents/echo/run", {"input": "i"})
            fetched = await client.get(f"/api/v1/tasks/{accepted.json()['task_id']}", headers=AUTH)
        assert "MODEL-GENERATED-TEXT" in fetched.text or fetched.status_code == 200
        assert fetched.headers["cache-control"] == "no-store"

    async def test_interactive_docs_keep_no_store_but_not_the_json_only_csp(self) -> None:
        async with running(_app(docs_enabled=True)) as client:
            docs = await client.get("/docs")
        assert docs.status_code == 200
        assert docs.headers["cache-control"] == "no-store"
        assert "content-security-policy" not in docs.headers


class TestRateLimiting:
    async def test_a_peer_that_exceeds_its_burst_is_refused_with_retry_after(self) -> None:
        app = _app(rate_limit_per_minute=1, rate_limit_burst=3)
        async with running(app) as client:
            codes = [
                (await client.get("/api/v1/agents", headers=AUTH)).status_code for _ in range(5)
            ]
            refused = await client.get("/api/v1/agents", headers=AUTH)
            health = await client.get("/health")
        assert codes == [200, 200, 200, 429, 429]
        assert refused.json()["error"]["code"] == "rate_limited"
        assert int(refused.headers["retry-after"]) >= 1
        assert health.status_code == 200  # probes are exempt

    async def test_forwarded_headers_cannot_be_used_to_dodge_or_spoof_a_client_identity(
        self,
    ) -> None:
        app = _app(rate_limit_per_minute=1, rate_limit_burst=2)
        async with running(app) as client:
            codes = []
            for n in range(5):
                spoofed = {
                    **AUTH,
                    "X-Forwarded-For": f"10.9.8.{n}",
                    "X-Real-IP": f"10.1.1.{n}",
                    "Forwarded": f"for=192.0.2.{n}",
                }
                codes.append((await client.get("/api/v1/agents", headers=spoofed)).status_code)
        assert codes == [200, 200, 429, 429, 429]

    async def test_each_transport_peer_has_its_own_budget(self) -> None:
        app = _app(rate_limit_per_minute=1, rate_limit_burst=1)
        async with running(app, peer=("10.0.0.1", 5)) as first:
            assert (await first.get("/api/v1/agents", headers=AUTH)).status_code == 200
            assert (await first.get("/api/v1/agents", headers=AUTH)).status_code == 429
            async with httpx2.AsyncClient(
                transport=httpx2.ASGITransport(app=app, client=("10.0.0.2", 5)), base_url="http://t"
            ) as second:
                assert (await second.get("/api/v1/agents", headers=AUTH)).status_code == 200

    async def test_rate_limiting_can_be_disabled_explicitly(self) -> None:
        app = _app(rate_limit_per_minute=0)
        async with running(app) as client:
            codes = {
                (await client.get("/api/v1/agents", headers=AUTH)).status_code for _ in range(150)
            }
        assert codes == {200}

    async def test_refusals_are_counted_as_metrics_without_client_identity(self) -> None:
        app = _app(rate_limit_per_minute=1, rate_limit_burst=1)
        async with running(app, peer=("203.0.113.9", 1)) as client:
            await client.get("/api/v1/agents", headers=AUTH)
            await client.get("/api/v1/agents", headers=AUTH)
            snapshot = app.state.services.metrics.snapshot()
        series = snapshot["rejected_requests_total"]["series"]
        assert series == [{"labels": {"reason": "rate_limit"}, "value": 1.0}]
        assert "203.0.113.9" not in json.dumps(snapshot)


class TestAdmission:
    async def test_requests_beyond_the_in_flight_limit_get_503(self) -> None:
        release = asyncio.Event()
        entered = asyncio.Event()

        async def slow_app(scope: Any, receive: Any, send: Any) -> None:
            entered.set()
            await release.wait()
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok"})

        middleware = AdmissionMiddleware(
            slow_app, in_flight=InFlightCounter(1), limiter=None, metrics=MetricsRegistry()
        )
        scope = {"type": "http", "path": "/api/v1/x", "client": ("127.0.0.1", 1), "state": {}}

        async def call() -> list[dict[str, Any]]:
            sent: list[dict[str, Any]] = []

            async def send(message: MutableMapping[str, Any]) -> None:
                sent.append(dict(message))

            async def receive() -> dict[str, Any]:
                return {"type": "http.request", "body": b"", "more_body": False}

            await middleware(scope, receive, send)
            return sent

        first = asyncio.create_task(call())
        await entered.wait()
        refused = await call()
        assert refused[0]["status"] == 503
        assert (b"retry-after", b"1") in refused[0]["headers"]
        release.set()
        assert (await first)[0]["status"] == 200
        assert (await call())[0]["status"] == 200  # capacity returned after the first finished

    async def test_probes_are_not_subject_to_admission(self) -> None:
        app = _app(max_in_flight_requests=1, rate_limit_per_minute=1, rate_limit_burst=1)
        async with running(app) as client:
            statuses = {(await client.get("/ready")).status_code for _ in range(20)}
        assert statuses == {200}

    async def test_task_queue_capacity_protects_execution(self) -> None:
        gate = Gate()
        env = Environment([agent("gated")], {"gated": gate})
        config = api_settings(max_active_tasks=1, max_queued_tasks=1)
        app = create_app(config, services=make_services(config, env))
        async with running(app) as client:
            codes = [
                (
                    await client.post("/api/v1/agents/gated/run", headers=AUTH, json={"input": "x"})
                ).status_code
                for _ in range(5)
            ]
            utilization = app.state.services.tasks.utilization()
            gate.release.set()
        assert codes == [202, 202, 429, 429, 429]
        assert utilization == 1.0


class TestAuthenticationFailures:
    async def test_failures_look_identical_whatever_was_wrong(self) -> None:
        async with running(_app(auth_failure_limit=0)) as client:
            attempts = [
                {},
                {"Authorization": "Bearer wrong-token-0123456789abcdef"},
                {"Authorization": "Bearer "},
                {"Authorization": "Basic Zm9vOmJhcg=="},
                {"Authorization": "Bearer " + "x" * 5000},
                {"Authorization": f"Bearer {TOKEN[:-1]}"},  # almost correct
            ]
            responses = [await client.get("/api/v1/agents", headers=h) for h in attempts]
        bodies = []
        for response in responses:
            body = response.json()
            body["error"].pop("request_id")
            bodies.append(body)
            assert response.status_code == 401
            assert response.headers["www-authenticate"] == "Bearer"
        assert all(body == bodies[0] for body in bodies)
        assert bodies[0] == {
            "error": {"code": "unauthorized", "message": "Missing or invalid credentials."}
        }

    async def test_repeated_failures_lock_a_peer_out_even_for_the_right_token(self) -> None:
        app = _app(auth_failure_limit=3, auth_failure_window_seconds=3600)
        async with running(app) as client:
            for _ in range(3):
                assert (
                    await client.get(
                        "/api/v1/agents", headers={"Authorization": "Bearer nope-nope-nope-nope"}
                    )
                ).status_code == 401
            locked = await client.get("/api/v1/agents", headers=AUTH)
            snapshot = app.state.services.metrics.snapshot()
        assert locked.status_code == 429
        assert locked.json()["error"]["code"] == "too_many_failed_attempts"
        assert int(locked.headers["retry-after"]) >= 1
        assert {"labels": {"reason": "auth_lockout"}, "value": 1.0} in snapshot[
            "rejected_requests_total"
        ]["series"]

    async def test_lockout_is_per_peer_and_success_resets_the_count(self) -> None:
        app = _app(auth_failure_limit=3, auth_failure_window_seconds=3600)
        bad = {"Authorization": "Bearer nope-nope-nope-nope"}
        async with running(app, peer=("10.0.0.1", 1)) as noisy:
            for _ in range(3):
                await noisy.get("/api/v1/agents", headers=bad)
            async with httpx2.AsyncClient(
                transport=httpx2.ASGITransport(app=app, client=("10.0.0.2", 1)), base_url="http://t"
            ) as quiet:
                for _ in range(2):
                    await quiet.get("/api/v1/agents", headers=bad)
                assert (
                    await quiet.get("/api/v1/agents", headers=AUTH)
                ).status_code == 200  # resets
                for _ in range(2):
                    await quiet.get("/api/v1/agents", headers=bad)
                assert (await quiet.get("/api/v1/agents", headers=AUTH)).status_code == 200
            assert (await noisy.get("/api/v1/agents", headers=AUTH)).status_code == 429

    async def test_lockout_can_be_disabled(self) -> None:
        async with running(_app(auth_failure_limit=0)) as client:
            for _ in range(30):
                await client.get(
                    "/api/v1/agents", headers={"Authorization": "Bearer nope-nope-nope-nope"}
                )
            assert (await client.get("/api/v1/agents", headers=AUTH)).status_code == 200


class TestMalformedRequests:
    @pytest.mark.parametrize(
        ("content", "content_type"),
        [
            (b"\xff\xfe\x00 not utf8", "application/json"),
            (b'{"input": "bad \xc3\x28 utf8"}', "application/json"),
            (b"[" * 5000 + b"]" * 5000, "application/json"),
            (b'{"input": "' + b"\\u0000" * 10 + b'"}', "application/json"),
            (b'{"input": "a", "input": "b"}', "application/json"),
            (b'{"input": 1e999999}', "application/json"),
            (b"input=hello", "application/x-www-form-urlencoded"),
            (b"", "application/json"),
            (b"null", "application/json"),
            (b"{" * 2000, "application/json"),
        ],
    )
    async def test_hostile_bodies_never_cause_a_server_error(
        self, content: bytes, content_type: str
    ) -> None:
        async with running(_app(auth_failure_limit=0)) as client:
            response = await client.post(
                "/api/v1/agents/echo/run",
                headers={**AUTH, "Content-Type": content_type},
                content=content,
            )
        assert response.status_code in {202, 400, 413, 415, 422}
        if response.status_code != 202:
            assert response.json()["error"]["code"] in {
                "validation_error",
                "request_too_large",
                "bad_request",
            }
            assert "Traceback" not in response.text

    @pytest.mark.parametrize(
        "path",
        [
            "/api/v1/sessions/%00",
            "/api/v1/sessions/..%2f..%2fetc%2fpasswd",
            "/api/v1/tasks/" + "a" * 5000,
            "/api/v1/agents/%e0%a4%a/run",
            "/api/v1/sessions/" + "%25" * 200,
        ],
    )
    async def test_hostile_paths_never_cause_a_server_error(self, path: str) -> None:
        async with running(_app(auth_failure_limit=0)) as client:
            response = await client.get(path, headers=AUTH)
            posted = await client.post(path, headers=AUTH, json={"input": "x"})
        assert response.status_code < 500
        assert posted.status_code < 500

    async def test_hostile_request_ids_and_headers_are_replaced_not_echoed(self) -> None:
        async with running(_app()) as client:
            response = await client.get(
                "/health", headers={"X-Request-ID": "<script>alert(1)</script>\r\nSet-Cookie: x=1"}
            )
        assert "script" not in response.headers["x-request-id"]
        assert "set-cookie" not in response.headers

    async def test_invalid_content_length_is_refused_without_reaching_the_application(self) -> None:
        app = _app(max_body_bytes=1024)
        async with running(app):
            status, body = await raw_request(
                app,
                "POST",
                "/api/v1/agents/echo/run",
                {
                    **AUTH,
                    "content-type": "application/json",
                    "content-length": "99999999999999999999",
                },
                [b"{}"],
            )
        assert status == 413
        assert body["error"]["code"] == "request_too_large"


class TestMetricsEndpoints:
    async def test_they_require_the_token(self) -> None:
        async with running(_app(auth_failure_limit=0)) as client:
            statuses = [
                (await client.get(path)).status_code
                for path in ("/api/v1/metrics", "/api/v1/metrics/prometheus", "/metrics")
            ]
        assert statuses == [401, 401, 404]  # no unauthenticated /metrics exists

    async def test_they_expose_counts_only_never_content_or_identifiers(self) -> None:
        async with running(_app()) as client:
            session = (await client.post("/api/v1/sessions", headers=AUTH)).json()["session_id"]
            await submit_and_wait(
                client,
                "/api/v1/agents/echo/run",
                {
                    "input": "TOP-SECRET-PROMPT sk-synthetic-live-ABCDEFGHIJKLMNOP",
                    "session_id": session,
                },
            )
            as_json = await client.get("/api/v1/metrics", headers=AUTH)
            as_text = await client.get("/api/v1/metrics/prometheus", headers=AUTH)
        for text in (as_json.text, as_text.text):
            for forbidden in (
                "TOP-SECRET",
                "sk-synthetic-live",
                session,
                TOKEN,
                "MODEL-GENERATED-TEXT",
                "127.0.0.1",
            ):
                assert forbidden not in text
        assert as_text.headers["content-type"].startswith("text/plain; version=0.0.4")
        data = as_json.json()
        assert data["agent_executions_total"]["series"] == [
            {"labels": {"status": "succeeded"}, "value": 1.0}
        ]
        assert data["tasks_total"]["series"] == [
            {"labels": {"kind": "agent", "status": "succeeded"}, "value": 1.0}
        ]
        assert "agent_eng_agent_executions_total" in as_text.text
        assert data["task_queue_utilization"]["series"][0]["value"] == 0.0
