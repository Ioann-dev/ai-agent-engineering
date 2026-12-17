"""Regression: a client must not be able to choose its own identity with forwarded headers.

Found in the Phase 6 audit: uvicorn rewrites the peer address from ``X-Forwarded-For`` for peers
in ``--forwarded-allow-ips`` (default: loopback). Because the API keys its rate limit and
authentication lockout by peer address, a local caller could mint a fresh identity per request
and never be limited. The entrypoint now disables proxy-header handling; this test starts the
real entrypoint and the real uvicorn on a loopback socket to prove it.
"""

import os
import signal
import socket
import subprocess  # nosec B404 - launches this project's own server module
import sys
import tempfile
import time
import urllib.error
import urllib.request

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")

pytestmark = pytest.mark.security

TOKEN = "forwarded-header-test-token-0123456789"  # noqa: S105  # nosec B105
LIMIT = 3


def _port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _get(port: int, headers: dict[str, str]) -> int:
    request = urllib.request.Request(  # nosec B310 - loopback URL built here
        f"http://127.0.0.1:{port}/api/v1/agents", headers=headers
    )
    try:
        with urllib.request.urlopen(request, timeout=5) as response:  # noqa: S310  # nosec B310
            return int(response.status)
    except urllib.error.HTTPError as error:
        return int(error.code)


@pytest.fixture
def server() -> "tuple[int, subprocess.Popen[str]]":  # type: ignore[misc]
    port = _port()
    env = {
        **os.environ,
        "AGENT_API_TOKEN": TOKEN,
        "AGENT_API_PORT": str(port),
        "AGENT_API_AUTH_FAILURE_LIMIT": str(LIMIT),
        "AGENT_API_RATE_LIMIT_PER_MINUTE": "0",
        "AGENT_LLM_PROVIDER": "fake",
        # Even an operator-supplied allowlist must not re-enable header trust.
        "FORWARDED_ALLOW_IPS": "*",
    }
    with tempfile.TemporaryFile("w+") as log:
        process = subprocess.Popen(  # nosec B603 - fixed argv, own module
            [sys.executable, "-m", "ai_agent_engineering.api"],
            env=env, stdout=log, stderr=subprocess.STDOUT, text=True,
        )  # fmt: skip
        try:
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                try:
                    with urllib.request.urlopen(  # nosec B310
                        f"http://127.0.0.1:{port}/health", timeout=1
                    ):
                        break
                except OSError:
                    time.sleep(0.1)
            else:
                pytest.fail("server did not start")
            yield port, process
        finally:
            process.send_signal(signal.SIGTERM)
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


class TestForwardedHeadersAreNotTrusted:
    def test_spoofed_forwarded_for_cannot_evade_the_authentication_lockout(
        self, server: "tuple[int, subprocess.Popen[str]]"
    ) -> None:
        port, _ = server
        statuses = [
            _get(
                port,
                {
                    "Authorization": "Bearer wrong-wrong-wrong-wrong",
                    "X-Forwarded-For": f"10.9.8.{i}",
                },
            )
            for i in range(LIMIT + 4)
        ]
        assert statuses[:LIMIT] == [401] * LIMIT
        assert statuses[LIMIT:] == [429] * 4, statuses

    @pytest.mark.parametrize("header", ["X-Forwarded-For", "X-Real-IP", "Forwarded"])
    def test_no_forwarded_header_variant_changes_the_identity(
        self, server: "tuple[int, subprocess.Popen[str]]", header: str
    ) -> None:
        port, _ = server
        value = "for=203.0.113.7" if header == "Forwarded" else "203.0.113.7"
        statuses = [
            _get(port, {"Authorization": "Bearer wrong-wrong-wrong-wrong", header: value})
            for _ in range(LIMIT + 2)
        ]
        assert 429 in statuses
