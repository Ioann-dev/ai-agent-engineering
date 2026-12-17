# Changelog

All notable changes are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and the project uses [Semantic Versioning](https://semver.org/).

The version below is **prepared but not released**: no tag, GitHub release, package upload or container
image has been published, and no release date is claimed. Add the date when the maintainer actually
publishes it.

## [1.0.0]

First complete version of the reference project. "1.0.0" marks a feature-complete, documented and
verified reference, **not** a claim of production readiness for multi-tenant or internet-facing use
(see [SECURITY.md](SECURITY.md) and [docs/threat-model.md](docs/threat-model.md)).

### Added

- Foundation (phase 1): immutable, validated domain models; async `LLMProvider` protocol; typed `Tool` and
  `ToolRegistry`; validated environment configuration.
- Agent runtime (phase 2): `AgentRuntime` step loop with a lifecycle state machine, sequential
  `ToolExecutor`, `ToolPolicy` with default denial of side-effecting tools and a trusted approval handler,
  execution budgets and deadlines, bounded retries, content-free tracing, demonstration tools.
- Providers, sessions and context (phase 3): OpenAI (Responses API) and Anthropic (Messages API) adapters
  behind the provider protocol, a deterministic offline provider, bounded versioned in-memory sessions,
  deterministic context trimming, pre-request and post-response token budgets.
- Multi-agent orchestration and API (phase 4): immutable agent definitions and registry, DAG workflows with
  sequential, parallel and conditional steps, handoffs, workflow-wide reservation-based budgets, a bounded
  in-memory task manager, an optional single-tenant FastAPI service, allowlist-based structured logging.
- Evaluation, hardening and CI (phase 5): a deterministic offline evaluation framework with a 50-case
  synthetic dataset; security regression suite; per-peer rate limiting, authentication lockout and
  in-flight admission control; strict token-usage policy and response-size bound; bounded metrics with
  JSON and Prometheus-text endpoints; offline benchmarks; GitHub Actions workflows (CI, security scans,
  CodeQL, manual benchmarks) and Dependabot configuration.
- Release preparation (phase 6): multi-stage, digest-pinned, non-root `Dockerfile` and a hardened
  `compose.yaml`; `python -m ai_agent_engineering.api.healthcheck`; `scripts/container_verify.py` and
  `scripts/api_smoke.py --url` for verifying a running container; a Docker job in CI; architecture decision
  records, API reference with executed examples, Docker guide, contribution guide, third-party notices.

### Changed

- The package version is `1.0.0` (previously `0.1.0` during development).
- `.gitleaks.toml` exception narrowed to one rule, one exact value and one file, with negative-control tests.

### Security

- The API server no longer honors `X-Forwarded-For`-style headers (`uvicorn` `proxy_headers=False`).
  Previously a client connecting from a loopback peer could present a different forwarded address per
  request and evade the per-peer rate limit and authentication lockout. A regression test starts the real
  server and proves the lockout holds under spoofed headers.

### Known limitations

- Prompt injection cannot be eliminated; tools are trusted in-process code without a sandbox.
- Token and cost caps are best-effort, not exact guarantees.
- Sessions, tasks and metrics are in memory and single-process; the API is single-tenant.
- OpenAI and Anthropic adapters have only been exercised over mocked HTTP transports; no live request has
  ever been made from this repository.
- GitHub Actions workflows were validated locally with actionlint but had not run on GitHub when this
  version was prepared.
- Only linux/arm64 images were built and tested; no other platform is claimed.
- No license has been chosen; see [README.md](README.md#license-and-copyright).
