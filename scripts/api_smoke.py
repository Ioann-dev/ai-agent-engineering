"""Real HTTP smoke test for the API.

Standard library only (no HTTP client dependency). Uses the offline simulated agents; no
credentials, no external network.

Two modes:

* default: start the API as a subprocess on loopback with a throwaway token and exercise it::

      uv run python scripts/api_smoke.py

* ``--url``: exercise an ALREADY RUNNING server (for example the Docker container published on
  localhost). The token is read from the environment variable named by ``--token-env`` (never
  from the command line, so it cannot appear in a process listing) and is never printed::

      AGENT_API_TOKEN=... python scripts/api_smoke.py --url http://127.0.0.1:8000

``--rate-limit`` additionally requires the server to be configured with a tiny rate limit and
checks that excess requests are rejected with 429 and ``Retry-After``.
"""

import argparse
import concurrent.futures
import json
import os
import secrets
import signal
import socket

# B404/B603 reviewed: launches this project's own server module with a fixed argv, no shell.
import subprocess  # nosec B404
import sys
import tempfile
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
        self.docs_expected = True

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
        # B310 reviewed: URLs are built from a loopback base the script itself chose.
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
            code, headers, body = self.call("GET", f"/api/v1/tasks/{task_id}")
            if code == 429:  # our own polling hit the rate limit: wait as instructed, then retry
                time.sleep(min(float(headers.get("retry-after", "1")), 5.0))
                continue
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
    if smoke.docs_expected:
        smoke.check(
            "openapi generated",
            status == 200 and "/api/v1/agents/{agent_id}/run" in schema["paths"],
        )
    else:
        smoke.check("docs and openapi are disabled by default", status == 404)
    smoke.check(
        "session deleted",
        smoke.call("DELETE", f"/api/v1/sessions/{session['session_id']}")[0] == 204,
    )


def run_extended(smoke: Smoke) -> None:
    """Cancellation semantics and a concurrent burst against the task capacity limits."""
    status, _, accepted = smoke.call(
        "POST", "/api/v1/workflows/engineering-brief/run", {"input": "cancel me " * 4}
    )
    smoke.check("workflow accepted for the cancel test", status == 202)
    task_id = accepted["task_id"]
    cancel_status, _, cancelled = smoke.call("POST", f"/api/v1/tasks/{task_id}/cancel")
    smoke.check(
        "cancel returns the task (cancelled, or unchanged if it had already finished)",
        cancel_status == 200 and cancelled["status"] in {"cancelled", "succeeded"},
        f"{cancel_status} {cancelled}",
    )
    final = smoke.wait_task(task_id)
    smoke.check("cancelled task stays terminal", final["status"] in {"cancelled", "succeeded"})
    missing, _, _ = smoke.call("POST", "/api/v1/tasks/does-not-exist/cancel")
    smoke.check("cancelling an unknown task is 404", missing == 404)

    def submit(_: int) -> tuple[int, str | None]:
        code, _headers, body = smoke.call("POST", "/api/v1/agents/analysis/run", {"input": "2 + 2"})
        return code, body.get("task_id") if code == 202 else None

    with concurrent.futures.ThreadPoolExecutor(max_workers=60) as pool:
        outcomes = list(pool.map(submit, range(120)))
    codes = {code for code, _ in outcomes}
    smoke.check(
        "burst of 120 concurrent submissions is only ever accepted (202) or refused (429/503)",
        codes <= {202, 429, 503},
        f"statuses seen: {sorted(codes)}",
    )
    stuck = [t for _, t in outcomes if t and smoke.wait_task(t)["status"] not in {"succeeded"}]
    smoke.check("every accepted burst task reached a terminal state", not stuck)
    accepted_count = sum(1 for code, _ in outcomes if code == 202)
    print(f"        (burst: {accepted_count} accepted, {120 - accepted_count} refused)")
    _, _, metrics = smoke.call("GET", "/api/v1/metrics")
    smoke.check("metrics still served after the burst", isinstance(metrics, dict))


def run_rate_limit(smoke: Smoke) -> None:
    results = [smoke.call("GET", "/api/v1/agents") for _ in range(60)]
    limited = [headers for status, headers, _ in results if status == 429]
    smoke.check("excess requests are rejected with 429", bool(limited), "no 429 seen")
    smoke.check("429 carries a Retry-After header", bool(limited) and "retry-after" in limited[0])
    _, _, text = smoke.call("GET", "/health", auth=False)
    smoke.check("rate-limit rejections do not break the service", text in ({"status": "ok"}, ""))


def run_external(args: argparse.Namespace) -> int:
    token = os.environ.get(args.token_env, "")
    if not token:
        print(f"environment variable {args.token_env} is empty", file=sys.stderr)
        return 2
    base = args.url.rstrip("/")
    port = int(base.rsplit(":", 1)[1])
    smoke = Smoke(port, token)
    smoke.base = base
    smoke.docs_expected = args.docs
    print(f"API smoke test against {base} (token not shown)")
    if args.rate_limit:
        run_rate_limit(smoke)
    else:
        run_checks(smoke)
        run_extended(smoke)
    failed = [name for name, ok, _ in smoke.results if not ok]
    print(f"{len(smoke.results) - len(failed)}/{len(smoke.results)} checks passed")
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--url", help="test an already running server, e.g. http://127.0.0.1:8000")
    parser.add_argument("--token-env", default="AGENT_API_TOKEN")
    parser.add_argument("--docs", action="store_true", help="the external server has docs enabled")
    parser.add_argument("--rate-limit", action="store_true", help="run only the rate-limit checks")
    args = parser.parse_args()
    if args.url:
        return run_external(args)
    token = secrets.token_urlsafe(32)
    port = _free_port()
    env = {
        **os.environ,
        "AGENT_API_TOKEN": token,
        "AGENT_API_PORT": str(port),
        "AGENT_API_DOCS_ENABLED": "true",
        "AGENT_LLM_PROVIDER": "fake",
    }
    # Logs go to a file, not a pipe: an unread pipe fills up (~64 KiB) and blocks the server.
    with tempfile.TemporaryFile("w+") as log_file:
        server = subprocess.Popen(  # nosec B603
            [sys.executable, "-m", "ai_agent_engineering.api"],
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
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
            run_extended(smoke)
        finally:
            server.send_signal(signal.SIGTERM)
            try:
                server.wait(timeout=TIMEOUT)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
        log_file.seek(0)
        logs = log_file.read()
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
