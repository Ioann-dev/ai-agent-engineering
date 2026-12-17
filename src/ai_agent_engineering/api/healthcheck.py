"""Container health probe: ``python -m ai_agent_engineering.api.healthcheck``.

Standard library only. Requests ``/ready`` on the loopback interface (the probe runs inside the
same container as the server) and exits 0 only for HTTP 200. It needs no token because ``/ready``
is public and returns nothing but a status word. Exit codes: 0 healthy, 1 unhealthy.
"""

import os
import sys
import urllib.error
import urllib.request

DEFAULT_PORT = 8000
TIMEOUT_SECONDS = 3.0


def probe_port(environ: dict[str, str] | None = None) -> int:
    """Port to probe: ``AGENT_API_PORT`` when it is a valid port number, else the default."""
    raw = (os.environ if environ is None else environ).get("AGENT_API_PORT", "")
    return int(raw) if raw.isdecimal() and 1 <= int(raw) <= 65535 else DEFAULT_PORT


def check(port: int, timeout: float = TIMEOUT_SECONDS) -> bool:
    """True only when ``GET /ready`` on 127.0.0.1 answers 200."""
    url = f"http://127.0.0.1:{port}/ready"
    try:
        # B310 reviewed: the scheme is the literal "http" and the host the literal loopback address.
        with urllib.request.urlopen(url, timeout=timeout) as response:  # nosec B310
            return bool(response.status == 200)
    except (urllib.error.URLError, OSError, ValueError):
        return False


def main() -> int:
    return 0 if check(probe_port()) else 1


if __name__ == "__main__":
    sys.exit(main())
