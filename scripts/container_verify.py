"""Build and verify the Docker image against its security and functional claims.

Standard library only; drives the ``docker`` CLI. Uses throwaway tokens that are generated per run,
published on 127.0.0.1 only, and never printed. No image is pushed and no external network
service is contacted by the application (it runs the offline simulated provider).

    uv run python scripts/container_verify.py --build
"""

import argparse
import hashlib
import json
import secrets
import socket
import subprocess  # nosec B404
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "aae-verify"
results: list[tuple[str, bool]] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    results.append((name, condition))
    print(f"  {'ok  ' if condition else 'FAIL'} {name}{'' if condition else f' ({detail})'}")


def docker(
    *args: str, timeout: int = 600, stdin: str | None = None, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    # B603/B607 reviewed: fixed docker argv without a shell; docker is resolved on PATH on purpose.
    return subprocess.run(  # noqa: S603  # nosec B603 B607
        ["docker", *args],  # noqa: S607
        capture_output=True,
        text=True,
        timeout=timeout,
        input=stdin,
        env=env,
        check=False,
    )


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_healthy(name: str, seconds: int = 90) -> str:
    deadline = time.monotonic() + seconds
    status = "unknown"
    while time.monotonic() < deadline:
        status = docker("inspect", name, "--format", "{{.State.Health.Status}}").stdout.strip()
        if status in {"healthy", "unhealthy"}:
            return status
        time.sleep(1)
    return status


def cleanup() -> None:
    names = docker("ps", "-aq", "--filter", f"name={PREFIX}").stdout.split()
    if names:
        docker("rm", "-f", *names)


def hardened(name: str, port: int | None, token: str, *extra: str) -> list[str]:
    publish = ["-p", f"127.0.0.1:{port}:8000"] if port else ["--network", "none"]
    return [
        "run",
        "-d",
        "--name",
        name,
        *publish,
        "--read-only",
        "--tmpfs",
        # B108 reviewed: this is a tmpfs mount point INSIDE the container, not a host temp file.
        "/tmp:size=16m",  # noqa: S108  # nosec B108
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--init",
        "-e",
        f"AGENT_API_TOKEN={token}",
        *extra,
    ]


def verify_image(image: str) -> None:
    print("image")
    config = json.loads(docker("image", "inspect", image).stdout)[0]
    check("runs as the dedicated non-root user", config["Config"]["User"] == "10001:10001")
    check("declares a health check", bool(config["Config"].get("Healthcheck", {}).get("Test")))
    env_names = {entry.split("=", 1)[0] for entry in config["Config"]["Env"]}
    check(
        "no token or provider key is baked into the environment",
        not {"AGENT_API_TOKEN", "AGENT_OPENAI_API_KEY", "AGENT_ANTHROPIC_API_KEY"} & env_names,
    )
    check("offline provider is the default", "AGENT_LLM_PROVIDER=fake" in config["Config"]["Env"])
    history = docker("history", "--no-trunc", image, "--format", "{{.CreatedBy}}").stdout
    check(
        "no secret-looking value in the build history",
        "AGENT_API_TOKEN=" not in history and "API_KEY=" not in history,
    )
    size_mb = config["Size"] / 1_000_000
    print(
        f"        image size: {config['Size']} bytes ({size_mb:.1f} MB), "
        f"{config['Architecture']}/{config['Os']}"
    )
    script = (
        "find / -xdev \\( -name '.env*' -o -name '.git' -o -name '.gitignore' -o -name tests "
        "-o -name '.venv' -o -name uv.lock -o -name Dockerfile -o -name compose.yaml "
        "-o -name benchmarks -o -name examples -o -name '.pytest_cache' -o -name '.mypy_cache' "
        "-o -name '.ruff_cache' -o -name '*.key' \\) "
        "-not -path '*/site-packages/*' -not -path '/proc/*' "
        "-not -path '/usr/share/doc/*' 2>/dev/null; "
        "find / -xdev -name '*.pem' -not -path '/etc/ssl/*' -not -path '/usr/lib/ssl/*' "
        "-not -path '/usr/share/ca-certificates/*' "
        "-not -path '*/site-packages/*' 2>/dev/null; "
        "for t in git curl wget gcc make uv pip3; do command -v $t; done; "
        "ls /app | wc -l"
    )
    out = docker("run", "--rm", "--entrypoint", "sh", image, "-c", script).stdout.split()
    leftovers = [line for line in out if line.startswith("/")]
    check(
        "no source-control, test, environment, key or build-tool files in the image",
        not [p for p in leftovers if "/pip3" not in p],
        str(leftovers),
    )
    check("the working directory is empty", bool(out) and out[-1] == "0")
    owner = docker(
        "run",
        "--rm",
        "--entrypoint",
        "sh",
        image,
        "-c",
        "stat -c '%U' "
        "/opt/venv/lib/python3.12/site-packages/ai_agent_engineering/__init__.py; "
        "find /opt/venv -user 10001 | wc -l",
    ).stdout.split()
    check(
        "application files are owned by root and not by the runtime user",
        owner[:1] == ["root"] and owner[-1] == "0",
        str(owner),
    )


def verify_running(image: str) -> None:
    print("running container (published on 127.0.0.1 only)")
    token = secrets.token_urlsafe(32)
    port = free_port()
    name = f"{PREFIX}-main"
    started = docker(*hardened(name, port, token, image))
    check("container starts", started.returncode == 0, started.stderr.strip())
    check("health check reports healthy", wait_healthy(name) == "healthy")
    bound = docker("port", name, "8000/tcp").stdout.strip()
    check("host port is published on 127.0.0.1 only", bound == f"127.0.0.1:{port}", bound)
    check(
        "process runs as a non-root uid", docker("exec", name, "id", "-u").stdout.strip() == "10001"
    )
    write = docker(
        "exec",
        name,
        "sh",
        "-c",
        "touch /x 2>&1; touch /app/x 2>&1; touch /opt/venv/lib/python3.12/site-packages/x 2>&1",
    )
    check(
        "root filesystem and application files are read-only",
        write.stdout.count("Read-only file system") == 3,
        write.stdout,
    )
    check(
        "only /tmp is writable", docker("exec", name, "sh", "-c", "touch /tmp/ok").returncode == 0
    )
    env = {"AGENT_API_TOKEN": token, "PATH": "/usr/bin:/bin:/usr/local/bin"}
    smoke = subprocess.run(  # noqa: S603  # nosec B603 - our own script, fixed argv
        [sys.executable, str(ROOT / "scripts/api_smoke.py"), "--url", f"http://127.0.0.1:{port}"],
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
        check=False,
    )
    lines = smoke.stdout.strip().splitlines()
    check("API smoke test against the published port", smoke.returncode == 0, "\n".join(lines[-6:]))
    print(f"        {lines[-1] if lines else 'no output'}")
    logs = docker("logs", name)
    text = logs.stdout + logs.stderr
    check(
        "logs never contain the token or prompt text",
        token not in text and "cancel me" not in text and "What is a deadline" not in text,
    )
    started_at = time.monotonic()
    stopped = docker("stop", "--time", "15", name)
    elapsed = time.monotonic() - started_at
    state = json.loads(docker("inspect", name).stdout)[0]["State"]
    final_logs = docker("logs", name)
    check(
        "graceful shutdown on SIGTERM",
        stopped.returncode == 0
        and elapsed < 15
        and not state["OOMKilled"]
        and state["ExitCode"] in (0, 143)
        and '"event":"service_stopped"' in final_logs.stdout + final_logs.stderr,
        f"{elapsed:.1f}s exit={state['ExitCode']}",
    )
    print(f"        stop took {elapsed:.2f}s, exit code {state['ExitCode']}")


def verify_limits(image: str) -> None:
    print("limits")
    token = secrets.token_urlsafe(32)
    port = free_port()
    name = f"{PREFIX}-limits"
    docker(
        *hardened(
            name,
            port,
            token,
            "-e",
            "AGENT_API_RATE_LIMIT_PER_MINUTE=60",
            "-e",
            "AGENT_API_RATE_LIMIT_BURST=5",
            image,
        )
    )
    wait_healthy(name)
    smoke = subprocess.run(  # noqa: S603  # nosec B603
        [
            sys.executable,
            str(ROOT / "scripts/api_smoke.py"),
            "--url",
            f"http://127.0.0.1:{port}",
            "--rate-limit",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        env={"AGENT_API_TOKEN": token},
    )
    check("excess requests get 429 with Retry-After", smoke.returncode == 0, smoke.stdout[-400:])
    docker("rm", "-f", name)


OFFLINE_PROBE = r"""
import json, socket, time, urllib.request
tok = open("/proc/self/environ").read().split("AGENT_API_TOKEN=")[1].split("\0")[0]
base = "http://127.0.0.1:8000"
def call(m, p, b=None):
    r = urllib.request.Request(base + p, data=json.dumps(b).encode() if b is not None else None,
        method=m, headers={"Authorization": "Bearer " + tok, "Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=5) as x:
        return json.loads(x.read() or b"null")
def finish(task):
    while True:
        r = call("GET", "/api/v1/tasks/" + task["task_id"])
        if r["status"] in ("succeeded", "failed", "cancelled"):
            return r
        time.sleep(0.02)
sess = call("POST", "/api/v1/sessions")
wf_body = {"input": "offline probe " * 4}
wf = finish(call("POST", "/api/v1/workflows/engineering-brief/run", wf_body))
ag_body = {"input": "What is a deadline?", "session_id": sess["session_id"]}
ag = finish(call("POST", "/api/v1/agents/research/run", ag_body))
try:
    socket.create_connection(("1.1.1.1", 443), timeout=2)
    egress = "possible"
except OSError:
    egress = "blocked"
print(json.dumps({"workflow": wf["status"], "agent": ag["status"], "egress": egress}))
"""


def verify_offline(image: str) -> None:
    print("offline operation (container has NO network)")
    token = secrets.token_urlsafe(32)
    name = f"{PREFIX}-offline"
    docker(*hardened(name, None, token, image))
    wait_healthy(name)
    probe = docker("exec", "-i", name, "python", "-", stdin=OFFLINE_PROBE)
    try:
        outcome = json.loads(probe.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        outcome = {}
    check(
        "agent and multi-agent workflow succeed with no network at all",
        outcome.get("workflow") == "succeeded" and outcome.get("agent") == "succeeded",
        probe.stderr[-300:],
    )
    check(
        "outbound connections are impossible and nothing needed one",
        outcome.get("egress") == "blocked",
    )
    docker("rm", "-f", name)


def verify_startup_guards(image: str) -> None:
    print("startup guards")
    no_token = docker("run", "--rm", image)
    check(
        "refuses to start without a token",
        no_token.returncode == 2 and "AGENT_API_TOKEN" in no_token.stderr,
    )
    short = docker("run", "--rm", "-e", "AGENT_API_TOKEN=short", image)
    check("refuses a weak token", short.returncode == 2 and "short" not in short.stderr)


def verify_compose() -> None:
    print("compose")
    base = ["compose", "-f", str(ROOT / "compose.yaml")]
    missing = docker(
        *base,
        "config",
        "-q",
        env={"PATH": "/usr/bin:/bin:/usr/local/bin", "HOME": str(Path.home())},
    )
    check(
        "compose refuses to run without AGENT_API_TOKEN",
        missing.returncode != 0 and "AGENT_API_TOKEN" in missing.stderr,
    )
    token = secrets.token_urlsafe(32)
    rendered = docker(
        *base,
        "config",
        "--format",
        "json",
        env={
            "AGENT_API_TOKEN": token,
            "PATH": "/usr/bin:/bin:/usr/local/bin",
            "HOME": str(Path.home()),
        },
    )
    service = json.loads(rendered.stdout)["services"]["api"]
    check(
        "published port is bound to 127.0.0.1",
        all(p.get("host_ip") == "127.0.0.1" for p in service["ports"]),
        str(service["ports"]),
    )
    check(
        "read-only root, all capabilities dropped, no privilege escalation",
        service["read_only"] is True
        and service["cap_drop"] == ["ALL"]
        and "no-new-privileges:true" in service["security_opt"],
    )
    check(
        "offline provider and non-root user",
        service["environment"]["AGENT_LLM_PROVIDER"] == "fake" and service["user"] == "10001:10001",
    )
    text = (ROOT / "compose.yaml").read_text()
    check(
        "no credential value is written in compose.yaml",
        "AGENT_API_TOKEN: ${" in text and "sk-" not in text,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--image", default=f"{PREFIX}:image")
    parser.add_argument("--build", action="store_true", help="build the image first")
    args = parser.parse_args()
    cleanup()
    try:
        if args.build:
            print("build")
            lock_before = hashlib.sha256((ROOT / "uv.lock").read_bytes()).hexdigest()
            built = docker("build", "-t", args.image, str(ROOT), timeout=1800)
            check(
                "image builds from the committed lockfile",
                built.returncode == 0,
                built.stderr[-500:],
            )
            lock_after = hashlib.sha256((ROOT / "uv.lock").read_bytes()).hexdigest()
            check("the build did not modify uv.lock", lock_before == lock_after)
        verify_image(args.image)
        verify_startup_guards(args.image)
        verify_running(args.image)
        verify_limits(args.image)
        verify_offline(args.image)
        verify_compose()
    finally:
        cleanup()
    failed = [name for name, ok in results if not ok]
    print(f"{len(results) - len(failed)}/{len(results)} container checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
