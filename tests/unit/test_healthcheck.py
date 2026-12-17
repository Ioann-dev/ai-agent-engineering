"""The container health probe: pure stdlib, exercised against a real loopback server."""

import http.server
import threading
from collections.abc import Iterator

import pytest

from ai_agent_engineering.api import healthcheck


class _Handler(http.server.BaseHTTPRequestHandler):
    status = 200

    def do_GET(self) -> None:
        self.send_response(type(self).status)
        self.end_headers()
        self.wfile.write(b"x")

    def log_message(self, format: str, *args: object) -> None:
        return


@pytest.fixture
def server() -> Iterator[tuple[int, type[_Handler]]]:
    handler = type("H", (_Handler,), {"status": 200})
    httpd = http.server.HTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield httpd.server_address[1], handler
    httpd.shutdown()
    httpd.server_close()


class TestProbe:
    def test_healthy_only_on_200(self, server: tuple[int, type[_Handler]]) -> None:
        port, _ = server
        assert healthcheck.check(port) is True

    def test_non_200_is_unhealthy(self, server: tuple[int, type[_Handler]]) -> None:
        port, handler = server
        handler.status = 503
        assert healthcheck.check(port) is False

    def test_connection_refused_is_unhealthy(self) -> None:
        import socket

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            free = sock.getsockname()[1]
        assert healthcheck.check(free, timeout=0.5) is False

    @pytest.mark.parametrize(
        ("environ", "expected"),
        [
            ({}, 8000),
            ({"AGENT_API_PORT": "9123"}, 9123),
            ({"AGENT_API_PORT": "0"}, 8000),
            ({"AGENT_API_PORT": "70000"}, 8000),
            ({"AGENT_API_PORT": "abc"}, 8000),
            ({"AGENT_API_PORT": "-5"}, 8000),
        ],
    )
    def test_port_selection_never_trusts_malformed_values(
        self, environ: dict[str, str], expected: int
    ) -> None:
        assert healthcheck.probe_port(environ) == expected

    def test_default_environment_is_the_process_environment(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("AGENT_API_PORT", "8123")
        assert healthcheck.probe_port() == 8123

    def test_main_exit_codes(
        self, server: tuple[int, type[_Handler]], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        port, handler = server
        monkeypatch.setenv("AGENT_API_PORT", str(port))
        assert healthcheck.main() == 0
        handler.status = 500
        assert healthcheck.main() == 1


class TestModuleEntryPoint:
    def test_running_the_module_exits_with_the_probe_result(
        self, server: tuple[int, type[_Handler]], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import runpy
        import sys
        import warnings

        port, handler = server
        monkeypatch.setenv("AGENT_API_PORT", str(port))
        monkeypatch.delitem(sys.modules, "ai_agent_engineering.api.healthcheck", raising=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            with pytest.raises(SystemExit) as healthy:
                runpy.run_module("ai_agent_engineering.api.healthcheck", run_name="__main__")
            handler.status = 500
            with pytest.raises(SystemExit) as unhealthy:
                runpy.run_module("ai_agent_engineering.api.healthcheck", run_name="__main__")
        assert healthy.value.code == 0
        assert unhealthy.value.code == 1
