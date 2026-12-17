"""Real HTTP smoke test: starts the API as a subprocess on loopback and exercises it.

Standard library only (no HTTP client dependency), so CI can run it with just the ``api`` extra.
Uses the offline simulated agents; no credentials, no external network. A throwaway token is
generated per run and never printed.

    uv run python scripts/api_smoke.py
"""

import json
import os
import secrets
import signal
import socket
import subprocess  # nosec B404
import sys
import time
import urllib.error
import urllib.request
from typing import Any

TIMEOUT = 15.0


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class Smoke:
    def __init__(self, port: int, token: str) -> None:
        self.base = f"http://127.0.0.1:{port}"
        self.token = token
        self.results: list[tuple[str, bool, str]] = []

    def call(
        self,
        method: str,
        path: str,
        body: Any = None,
        *,
        auth: bool = True,
        raw: bytes | None = None,
    ) -> tuple[int, dict[str, str], Any]:
        headers = {"Content-Type": "application/json"}
        if auth:
            headers["Authorization"] = f"Bearer {self.token}"
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        url = self.base + path
        req = urllib.request.Request(url, data=data, method=method, headers=headers)  # noqa: S310  # nosec B310
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as response:  # noqa: S310  # nosec B310
                text = response.read().decode()
                return (
                    response.status,
                    {k.lower(): v for k, v in response.headers.items()},
                    _parse(text),
                )
        except urllib.error.HTTPError as error:
            text = error.read().decode()
            return error.code, {k.lower(): v for k, v in error.headers.items()}, _parse(text)

    def check(self, name: str, condition: bool, detail: str = "") -> None:
        self.results.append((name, condition, detail))
        print(f"  {'ok  ' if condition else 'FAIL'} {name}{'' if condition else f' ({detail})'}")

    def wait_task(self, task_id: str) -> dict[str, Any]:
        deadline = time.monotonic() + TIMEOUT
        while time.monotonic() < deadline:
            _, _, body = self.call("GET", f"/api/v1/tasks/{task_id}")
            if body["status"] in {"succeeded", "failed", "cancelled"}:
                return dict(body)
            time.sleep(0.02)
        raise TimeoutError("task did not finish")


def _parse(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        return text


def run_checks(smoke: Smoke) -> None:
    status, headers, body = smoke.call("GET", "/health", auth=False)
    smoke.check("health is public and minimal", status == 200 and body == {"status": "ok"})
    smoke.check("responses are not cacheable", headers.get("cache-control") == "no-store")
    smoke.check("responses carry a request id", len(headers.get("x-request-id", "")) >= 8)
    smoke.check("ready", smoke.call("GET", "/ready", auth=False)[0] == 200)
    smoke.check("missing token is 401", smoke.call("GET", "/api/v1/agents", auth=False)[0] == 401)
    status, _, agents = smoke.call("GET", "/api/v1/agents")
    smoke.check("agents listed", status == 200 and len(agents["agents"]) == 3)
    status, _, session = smoke.call("POST", "/api/v1/sessions")
    smoke.check("session created", status == 201 and session["version"] == 0)
    status, headers, accepted = smoke.call(
        "POST",
        "/api/v1/agents/research/run",
        {"input": "What is a deadline?", "session_id": session["session_id"]},
    )
    smoke.check("run accepted with 202 and Location", status == 202 and "location" in headers)
    task = smoke.wait_task(accepted["task_id"])
    smoke.check(
        "task result retrieved",
        task["status"] == "succeeded"
        and task["result"]["output"].startswith("RESEARCH term=deadline"),
    )
    status, _, info = smoke.call("GET", f"/api/v1/sessions/{session['session_id']}")
    smoke.check(
        "session history stored but not returned",
        status == 200 and info["message_count"] == 4 and "messages" not in info,
    )
    status, _, accepted = smoke.call(
        "POST", "/api/v1/workflows/parallel-survey/run", {"input": "retry design notes " * 4}
    )
    workflow = smoke.wait_task(accepted["task_id"])
    smoke.check(
        "parallel workflow completed",
        workflow["status"] == "succeeded" and workflow["result"]["stats"]["peak_parallelism"] >= 2,
    )
    status, _, error = smoke.call(
        "POST", "/api/v1/agents/research/run", {"input": "x", "system": "evil"}
    )
    smoke.check(
        "unknown request fields rejected (422)",
        status == 422 and error["error"]["code"] == "validation_error",
    )
    status, _, _ = smoke.call("POST", "/api/v1/agents/research/run", raw=b"{" + b" " * 40000 + b"}")
    smoke.check("oversized body rejected (413)", status == 413)
    status, headers, text = smoke.call("GET", "/api/v1/metrics/prometheus")
    smoke.check(
        "metrics exposed to the token holder only",
        status == 200 and "agent_eng_agent_executions_total" in text,
    )
    smoke.check(
        "metrics require the token", smoke.call("GET", "/api/v1/metrics", auth=False)[0] == 401
    )
    status, _, schema = smoke.call("GET", "/openapi.json", auth=False)
    smoke.check(
        "openapi generated", status == 200 and "/api/v1/agents/{agent_id}/run" in schema["paths"]
    )
    smoke.check(
        "session deleted",
        smoke.call("DELETE", f"/api/v1/sessions/{session['session_id']}")[0] == 204,
    )


def main() -> int:
    token = secrets.token_urlsafe(32)
    port = _free_port()
    env = {
        **os.environ,
        "AGENT_API_TOKEN": token,
        "AGENT_API_PORT": str(port),
        "AGENT_API_DOCS_ENABLED": "true",
        "AGENT_LLM_PROVIDER": "fake",
    }
    server = subprocess.Popen(  # nosec B603
        [sys.executable, "-m", "ai_agent_engineering.api"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    smoke = Smoke(port, token)
    try:
        deadline = time.monotonic() + TIMEOUT
        while time.monotonic() < deadline:
            try:
                if smoke.call("GET", "/health", auth=False)[0] == 200:
                    break
            except OSError:
                time.sleep(0.1)
        else:
            print("server did not start", file=sys.stderr)
            return 1
        print(f"API smoke test against 127.0.0.1:{port} (token not shown)")
        run_checks(smoke)
    finally:
        server.send_signal(signal.SIGTERM)
        try:
            _, logs = server.communicate(timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            server.kill()
            _, logs = server.communicate()
    # uvicorn finishes a graceful shutdown and then re-raises SIGTERM, so a signal exit is normal.
    smoke.check(
        "server shut down gracefully on SIGTERM",
        server.returncode in (0, -signal.SIGTERM) and '"event":"service_stopped"' in logs,
        f"exit code {server.returncode}",
    )
    smoke.check("logs never contain the token", token not in logs)
    smoke.check(
        "logs never contain the prompt text",
        "What is a deadline" not in logs and "retry design" not in logs,
    )
    failed = [name for name, ok, _ in smoke.results if not ok]
    print(f"{len(smoke.results) - len(failed)}/{len(smoke.results)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
