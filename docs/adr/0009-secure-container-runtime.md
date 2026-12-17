# 0009. Secure container runtime

## Context
A container is how many people will first run the API. Defaults decide whether the single-tenant service
ends up on the network by accident or running as root with development files inside.

## Decision
A multi-stage `Dockerfile` pinned by digest builds a virtualenv from the committed lockfile (`--locked`,
runtime dependencies only) and copies only that into a slim final stage that runs as uid 10001 with no
shell, no package manager use, no tests, no source tree and no credentials. A deny-by-default
`.dockerignore` limits the build context. `compose.yaml` publishes on `127.0.0.1` only, requires an explicit
token, runs read-only with `cap_drop: ALL`, `no-new-privileges`, resource limits and a stdlib health check,
and runs one process. `scripts/container_verify.py` checks these claims against the real image and CI runs it.

## Alternatives considered
- Distroless/scratch base: smaller, but harder to debug and not necessary for a reference project.
- Multiple workers or replicas: break in-memory state.
- Binding `0.0.0.0` on the host: convenient, unsafe by default.

## Consequences
The default `docker compose up` is reachable only from the local machine and cannot start without a token.
Image size is 230 MB (measured, linux/arm64).

## Remaining limitations
Not a production deployment: no TLS, no secrets manager, no image signing or SBOM, no vulnerability scan of
the base image in CI, and pinned digests go stale until refreshed. Only linux/arm64 was built and tested.
The container does not make tools sandboxed beyond ordinary container isolation.
