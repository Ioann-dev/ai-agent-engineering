#
# Production-minded reference image for the single-process, single-tenant API.
# Build:  docker build -t ai-agent-engineering:local .
# Both base images are pinned by digest. To refresh a digest (it changes with every upstream
# rebuild), see docs/docker.md.

# python:3.12-slim (Debian 13 "trixie", CPython 3.12.16), multi-architecture index digest.
ARG PYTHON_IMAGE=python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
# ghcr.io/astral-sh/uv:0.13.15 (the version CI uses), multi-architecture index digest.
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.13.15@sha256:9e1afff0fa28872489c48436636abdb8b81f1a7cb4ad2052e73cb28b834f0027

FROM ${UV_IMAGE} AS uv

# ---------------------------------------------------------------------------------------------
# Builder: resolves strictly from the committed lockfile into a self-contained virtualenv.
# Nothing from this stage except /opt/venv reaches the final image.
# ---------------------------------------------------------------------------------------------
FROM ${PYTHON_IMAGE} AS builder

# Optional live-provider SDKs are NOT installed by default. Opt in explicitly, e.g.:
#   docker build --build-arg PROVIDER_EXTRAS="openai anthropic" .
ARG PROVIDER_EXTRAS=""

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_NO_CACHE=1

COPY --from=uv /uv /usr/local/bin/uv

WORKDIR /build

# Dependencies first (cached until the lockfile changes). --locked fails instead of re-resolving,
# so the lockfile can never be modified by the build.
COPY pyproject.toml uv.lock ./
RUN set -eu; \
    extras="--extra api"; \
    for extra in ${PROVIDER_EXTRAS}; do extras="${extras} --extra ${extra}"; done; \
    uv sync --locked --no-dev --no-install-project ${extras}

# Then the project itself, installed non-editable so the venv does not reference /build.
COPY README.md ./
COPY src ./src
RUN set -eu; \
    extras="--extra api"; \
    for extra in ${PROVIDER_EXTRAS}; do extras="${extras} --extra ${extra}"; done; \
    uv sync --locked --no-dev --no-editable ${extras}; \
    rm -f /opt/venv/.gitignore

# ---------------------------------------------------------------------------------------------
# Runtime: minimal, non-root, no build tools, no package manager, no tests, no source tree.
# ---------------------------------------------------------------------------------------------
FROM ${PYTHON_IMAGE} AS runtime

LABEL org.opencontainers.image.title="ai-agent-engineering" \
      org.opencontainers.image.description="Single-tenant, offline-by-default API for the ai-agent-engineering reference project" \
      org.opencontainers.image.authors="Ioann Serediuk" \
      org.opencontainers.image.licenses="NOASSERTION"

# Fixed, unprivileged identity with no login shell and no home directory contents.
RUN groupadd --system --gid 10001 agent \
 && useradd --system --uid 10001 --gid 10001 --no-create-home --home-dir /nonexistent \
        --shell /usr/sbin/nologin agent

COPY --from=builder /opt/venv /opt/venv

ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONHASHSEED=random \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    AGENT_ENVIRONMENT=production \
    AGENT_LLM_PROVIDER=fake \
    AGENT_API_HOST=0.0.0.0 \
    AGENT_API_ALLOW_REMOTE_BIND=true \
    AGENT_API_PORT=8000
# AGENT_API_HOST=0.0.0.0 is the bind address INSIDE the container's network namespace; it is what
# lets the published port reach the process. Whether the host exposes it is decided only by the
# `-p`/`ports:` mapping (publish on 127.0.0.1 only). There is deliberately NO default token:
# the server refuses to start without AGENT_API_TOKEN.

WORKDIR /app
USER 10001:10001
EXPOSE 8000

# Liveness/readiness probe: stdlib-only, no curl or wget needed in the image.
HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
    CMD ["python", "-m", "ai_agent_engineering.api.healthcheck"]

# uvicorn handles SIGTERM with a graceful shutdown (in-flight tasks are cancelled and reported).
STOPSIGNAL SIGTERM
# Exec form: the Python process receives signals directly. Run it as a single process: sessions
# and tasks are in memory, so more workers or replicas would not share state.
CMD ["python", "-m", "ai_agent_engineering.api"]
