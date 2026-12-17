# Docker

The repository ships a multi-stage `Dockerfile` and a `compose.yaml` for **local development and
demonstration**. They run the optional HTTP API with the offline simulated provider. They are not a
production deployment recipe: the service is single-tenant, in-memory and single-process (see the
[threat model](threat-model.md)).

## Quick start

```bash
export AGENT_API_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
docker compose up --build
# in another terminal:
curl -s http://127.0.0.1:8000/health
curl -s -H "Authorization: Bearer $AGENT_API_TOKEN" http://127.0.0.1:8000/api/v1/agents
docker compose down
```

Compose refuses to start when `AGENT_API_TOKEN` is unset. The token is never stored in the image or in
`compose.yaml`. Without Compose:

```bash
docker build -t ai-agent-engineering:local .
docker run --rm --init -p 127.0.0.1:8000:8000 \
  --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges \
  -e AGENT_API_TOKEN="$AGENT_API_TOKEN" ai-agent-engineering:local
```

## Bind address inside the container vs. exposure on the host

These are two different things, and confusing them is the classic way to expose a service by accident.

| Layer | Setting | Value | Meaning |
| --- | --- | --- | --- |
| Inside the container | `AGENT_API_HOST` (+ `AGENT_API_ALLOW_REMOTE_BIND=true`) | `0.0.0.0` | The process listens on every interface **of the container's own network namespace**. Required: a process bound to the container's `127.0.0.1` could not be reached through a published port. |
| On the host | `ports: "127.0.0.1:8000:8000"` / `-p 127.0.0.1:8000:8000` | `127.0.0.1` | Only this machine can connect. The container is **not** reachable from the LAN. |

`-p 8000:8000` (no host address) would publish on all host interfaces, including the network. The
Compose file pins `127.0.0.1` and a test (`tests/security/test_repository_hygiene.py`) fails if that
changes. `scripts/container_verify.py` checks the actual published address (`docker port`). If you
need remote access, put a TLS-terminating, authenticating reverse proxy in front instead of widening
the mapping.

Because of Docker's port forwarding, the API sees the Docker gateway as the peer address of every
client, so its per-peer rate limit and lockout act on **all** clients of the published port together.
That is acceptable for the single-operator model; it is not per-client protection.

## What the image contains

- Base: `python:3.12-slim` (Debian 13, CPython 3.12.16), pinned by multi-architecture index digest; `uv` is
  copied from a digest-pinned `ghcr.io/astral-sh/uv:0.13.15` in the build stage only.
- A virtualenv built with `uv sync --locked --no-dev --no-editable --extra api`: exactly the versions in
  `uv.lock` (the build fails rather than re-resolving, and `scripts/container_verify.py` confirms the
  lockfile is byte-identical afterwards). Only the runtime dependencies are installed: no pytest, Ruff,
  mypy, no OpenAI/Anthropic SDKs, no `uv`, no compiler, no `git`, no `curl`.
- Only `pyproject.toml`, `uv.lock`, `README.md` and `src/` enter the build context (`.dockerignore` denies
  everything else), and only the finished virtualenv is copied into the final stage. No tests, examples,
  `.git`, `.env`, caches or local virtualenvs.
- User `agent` (uid/gid 10001, no shell, no home). Application files are owned by root and read-only to
  the process. `/app` (the working directory) is empty.
- The default environment is offline: `AGENT_LLM_PROVIDER=fake`. There is no default token; the server
  exits with code 2 without one. The upstream `GPG_KEY` variable in the environment is the Python
  project's *public* key fingerprint inherited from the base image, not a secret.
- `pip` from the base image is still present (it is part of `python:3.12-slim`); nothing in the image uses it.

Optional provider SDKs: `docker build --build-arg PROVIDER_EXTRAS="openai anthropic" .`. They are not
installed by default and live calls stay opt-in (see the README).

## Runtime hardening (Compose)

Read-only root filesystem with a small `noexec` tmpfs at `/tmp`; all Linux capabilities dropped;
`no-new-privileges`; non-root user; PID, memory and CPU limits; `init: true`; restart `unless-stopped`;
rotated logs; a health check that calls `GET /ready` through `python -m ai_agent_engineering.api.healthcheck`
(standard library only). Run a **single** container: sessions, tasks and metrics are in memory and are not
shared between replicas, so scaling out would silently split state.

## Shutdown

`docker stop` sends SIGTERM; uvicorn finishes the graceful shutdown, running tasks are cancelled and a
`service_stopped` log line is written. The container then exits with code **143** (128 + SIGTERM) because
the server re-raises the signal after cleanup: that is normal. `stop_grace_period` is 15 s.

## Verification

```bash
uv run python scripts/container_verify.py --build
```

builds the image and checks: unchanged lockfile, non-root user, health check, no credentials or
development files in the image or its history, read-only filesystem, loopback-only published port,
authentication and the full API smoke test against the published port (agents, workflows, sessions,
tasks, cancellation, metrics, error responses, a concurrent burst), rate limiting with `Retry-After`,
logs free of the token and prompts, graceful shutdown, refusal to start without a valid token,
agent and workflow execution in a container with **no network at all**, and the Compose settings.
CI runs it in the `docker` job. It does not push anything.

## Refreshing the pinned digests

```bash
docker buildx imagetools inspect python:3.12-slim          # copy the top-level "Digest:"
docker buildx imagetools inspect ghcr.io/astral-sh/uv:0.13.15
```

Edit `ARG PYTHON_IMAGE` / `ARG UV_IMAGE` in the `Dockerfile`, rebuild, rerun the verification, and run
`pip-audit`/image scanning of your choice. Digests change whenever the upstream image is rebuilt with
security fixes, so refresh them regularly; a pinned digest also pins its vulnerabilities.

## Platform scope

The image was built and tested on **linux/arm64** only (Docker Desktop on Apple silicon). The base
images are multi-architecture indexes, so `linux/amd64` should build, but that was **not** built or
tested here and is not claimed. The GitHub-hosted `docker` job (linux/amd64 runners) will be the first
amd64 build once the workflows have run.
