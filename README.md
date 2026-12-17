# ai-agent-engineering

A production-minded reference implementation of typed, asynchronous AI agents in Python: a
provider-independent runtime with explicit tool permissions and resource budgets, multi-agent workflows,
bounded session memory, an optional single-tenant HTTP API, an offline evaluation harness and a hardened
container image.

It is an independent engineering reference, **not** a product, a framework to depend on, or a
production-ready multi-tenant AI platform. Everything runs offline by default, with no API keys and no
network access.

## Contents

[Purpose and scope](#purpose-and-scope) · [Features](#features) · [Technology](#technology-stack) ·
[Architecture](#architecture) · [Quick start](#quick-start) · [Docker](#docker-quick-start) ·
[Providers](#optional-openai-and-anthropic-configuration) · [HTTP API](#http-api) ·
[Evaluation](#evaluation) · [Testing](#testing) · [Security](#security-architecture) ·
[Performance](#performance) · [Repository layout](#repository-structure) ·
[Limitations](#known-limitations) · [Future work](#future-improvements) · [Copyright](#license-and-copyright)

## Purpose and scope

The project shows how to build the *engineering* around language-model agents so that it is testable and
bounded: typed data, deterministic control flow, deny-by-default tool authorization, explicit budgets,
reproducible evaluation and measured resource behavior. The language model is a replaceable component
behind a protocol.

In scope: the agent runtime, tool calling and policies, workflows of cooperating agents, in-memory
sessions and context trimming, optional OpenAI and Anthropic adapters, a small FastAPI service, metrics,
evaluation, CI configuration and a container image.

Out of scope by design: retrieval/RAG, persistent databases, Redis or distributed workers, multi-tenant
authorization, a frontend, billing, and public hosting.

**What "verified" means here.** Everything is verified offline against simulated providers. The OpenAI and
Anthropic adapters were exercised only against the real SDKs over a *mocked* HTTP transport; **no request
has ever been sent to either service**, so real-provider interoperability is unverified. A passing
evaluation shows that the runtime's mechanisms work, not that any language model is intelligent or safe.

## Features

- **Typed, immutable domain model** (Pydantic v2, frozen, unknown fields rejected) and strict mypy.
- **Async agent runtime** with a lifecycle state machine, sequential tool executor, bounded retries
  (including bounded `Retry-After` handling) and a structured `ExecutionReport`.
- **Explicit tool permissions:** allowlist, denylist, read-only vs side-effecting tools, default denial and
  a trusted approval handler. Authorization is application code, never model output.
- **Resource budgets:** steps, provider requests, tool calls, tokens (pre-request output cap and
  post-response enforcement), time, response size, nesting depth; optional strict usage reporting.
- **Multi-agent workflows:** validated DAGs with sequential, parallel and conditional steps, handoffs that
  pass data but not permissions, and workflow-wide reservation-based budgets.
- **Sessions and context:** bounded, expiring, versioned in-memory sessions; deterministic trimming that
  never splits tool-call groups.
- **Providers:** deterministic offline providers (default) and optional OpenAI (Responses API) and
  Anthropic (Messages API) adapters.
- **HTTP API (optional):** token-authenticated agent and workflow runs as background tasks, sessions,
  cancellation, metrics, rate limiting, lockout, body limits, security headers.
- **Observability:** allowlist-based structured logs, content-free traces, bounded metrics with Prometheus
  text output.
- **Evaluation and benchmarks:** deterministic 50-case evaluation, security regression suite, offline
  benchmarks.
- **Delivery:** digest-pinned multi-stage Dockerfile, hardened Compose file, GitHub Actions workflows,
  Dependabot, security scanning configuration.

## Technology stack

| Concern | Choice |
| --- | --- |
| Language | Python 3.12+ |
| Models, validation, settings | Pydantic 2, pydantic-settings |
| Concurrency | `asyncio` |
| HTTP API (optional extra `api`) | FastAPI, uvicorn |
| Providers (optional extras) | `openai` (Responses API), `anthropic` (Messages API) |
| Tests | pytest, pytest-asyncio, pytest-cov (90% branch-coverage gate) |
| Lint, format, types | Ruff, strict mypy (Pydantic plugin) |
| Packaging | uv with a committed `uv.lock`, Hatchling |
| Container | Docker (multi-stage, digest-pinned `python:3.12-slim`) |
| CI | GitHub Actions, CodeQL, Dependabot, pip-audit, gitleaks, bandit |

## Architecture

Dependencies point inward; there are no import cycles and no global mutable state. All collaborators
(provider, registry, policy, event sink, metrics, clock) are injected.

```mermaid
flowchart LR
    domain --> exceptions --> contracts["llm · tools · tracing · context"]
    contracts --> runtime["runtime · memory"] --> agents --> orchestration["workflow · tasks · demo"] --> api["api (optional)"]
    infrastructure["infrastructure: provider adapters + factory"] -.implements.-> contracts
    metrics["metrics · evaluation"] -.observe / exercise.-> runtime
```

`domain` holds all data models and depends on nothing. Only `infrastructure` imports a provider SDK
(lazily) and only `api` imports FastAPI. See [docs/architecture.md](docs/architecture.md) and the
[architecture decision records](docs/adr/README.md).

### Multi-agent orchestration

A workflow is a validated DAG. Steps with no dependency between them run concurrently; a step's output
reaches the next step as *untrusted data* inside a marked block of the user message, never as
instructions, and never widens that agent's tools or limits. The demo `parallel-survey` workflow joins two
concurrent research steps; `routed-review` adds conditional routing after the review step:

```mermaid
flowchart TD
    A["research_a<br/>(research agent)"] --> C["analyze<br/>(analysis agent)"]
    B["research_b<br/>(research agent)"] --> C
    C --> D["review<br/>(review agent)"]
    D -- "output starts with APPROVED" --> E["publish (analysis)"]
    D -- "output starts with REJECTED" --> F["supplement (research)"]
```

All steps draw on one shared `WorkflowBudget` (steps, provider requests, tool calls, tokens, parallelism,
deadline). Each agent has its own immutable definition: instructions, tool allowlist, limits. A failing or
over-budget step fails the workflow fast; steps whose condition is false are skipped, not failed.

### Agent execution lifecycle

```mermaid
stateDiagram-v2
    [*] --> PENDING
    PENDING --> RUNNING: start
    PENDING --> CANCELLED
    RUNNING --> SUCCEEDED: final_response
    RUNNING --> FAILED: provider_failure · invalid_provider_response · invalid_request
    RUNNING --> TIMED_OUT: deadline_exceeded
    RUNNING --> LIMIT_EXCEEDED: step · request · tool-call · token · context · usage_unreported
    RUNNING --> POLICY_DENIED: policy_denied
    RUNNING --> CANCELLED: cancelled
```

Each step: check deadline and step budget, prepare (trim) context, call the provider with a bounded
output-token cap, validate and account the response (size, usage, budget), then either finish or
authorize and run each requested tool in order and loop. Terminal states are final.

### Provider abstraction

```mermaid
flowchart LR
    R["AgentRuntime"] -->|"complete(LLMRequest) → LLMResponse"| P{{"LLMProvider protocol"}}
    P --> F["Fake / Echo / scripted<br/>(offline, default)"]
    P --> O["OpenAIProvider<br/>(extra: openai)"]
    P --> A["AnthropicProvider<br/>(extra: anthropic)"]
    O -.-> SDK1["openai SDK"]
    A -.-> SDK2["anthropic SDK"]
```

The runtime never sees SDK objects. Adapters translate messages and tool calls, normalize usage and
errors, and build their SDK clients with `max_retries=0` so the runtime's retry policy is the only
retry layer. Opaque provider state (for example reasoning items) is replayed only to the provider that
produced it.

### Session memory and context management

`InMemorySessionStore` holds conversations in process memory only: hard limits on sessions and messages,
idle expiry, optimistic versioning (a stale writer gets a conflict), random 128-bit ids and per-session
leases so one execution uses a session at a time. System messages are rejected from stored history.
`ContextManager` trims whole old turns deterministically (no model involved), never splitting a tool call
from its results, and fails explicitly if the mandatory part alone does not fit.

### Execution policies and resource budgets

| Mechanism | What it bounds | Outcome when exceeded |
| --- | --- | --- |
| `ToolPolicy` | which tools may run; side-effecting tools need trusted approval | `policy_denied`; the tool is not invoked |
| `ExecutionLimits` | steps, provider requests, retries, tool calls, tokens, deadline, response/tool sizes | typed termination reason, no further tools run |
| `WorkflowBudget` | the same dimensions across a whole workflow, with reservations | the workflow fails with the limiting dimension |
| Strict usage policy | providers that omit token usage (opt-in) | `usage_unreported` |
| API guards | request body, in-flight requests, per-peer rate, failed authentications, task and session capacity | 413, 503, 429 |

Token accounting is retrospective (providers report usage after the fact), so a single response can
exceed what remained, and there is no monetary cap. See the [threat model](docs/threat-model.md).

## Quick start

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Ioann-dev/ai-agent-engineering.git && cd ai-agent-engineering
uv sync --locked --all-extras      # reproducible install from uv.lock
uv run pytest                      # the whole suite, offline
uv run python -m ai_agent_engineering.evaluation
```

Core installation without optional extras (runtime library only): `uv sync --locked` (or `pip install .`).

### Offline demonstrations

All of these run with no credentials and no network:

```bash
uv run python examples/offline_demo.py           # single agent, tool calling, policy denial, limits
uv run python examples/session_memory_demo.py    # multi-turn memory and context trimming
uv run python examples/multi_agent_demo.py       # sequential, parallel, routed workflows and budgets
uv run python examples/api_demo.py               # starts the API in-process and drives it over HTTP
uv run python benchmarks/run_benchmarks.py --scale 0.2 --skip-api
```

Minimal library use:

```python
import asyncio

from ai_agent_engineering.demo import SEQUENTIAL, build_demo_environment
from ai_agent_engineering.workflow import WorkflowInput


async def main() -> None:
    environment = build_demo_environment()  # simulated agents; no provider, no network
    result = await environment.engine.run(
        SEQUENTIAL, WorkflowInput(input="retry budget notes " * 8)
    )
    print(result.status.value, result.stats.agent_invocations)  # succeeded 3


asyncio.run(main())
```

## Docker quick start

```bash
export AGENT_API_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
docker compose up --build            # offline provider; published on 127.0.0.1:8000 only
curl -s http://127.0.0.1:8000/health
curl -s -H "Authorization: Bearer $AGENT_API_TOKEN" http://127.0.0.1:8000/api/v1/agents
docker compose down
```

The container listens on `0.0.0.0` *inside* its own network namespace, while Compose publishes the port on
the host's `127.0.0.1` only. These are different things; read [docs/docker.md](docs/docker.md) before
changing the port mapping. The image runs as a non-root user with a read-only root filesystem, dropped
capabilities, no credentials and no development files, and refuses to start without a token. It was built
and verified on linux/arm64 (230 MB); other platforms are not claimed. It is a local/demo deployment, not a
production recipe. `uv run python scripts/container_verify.py --build` checks all of this.

## Optional OpenAI and Anthropic configuration

Live providers are opt-in and **unverified against the real services**. Nothing in the tests, CI,
evaluation, benchmarks or container uses them.

```bash
uv sync --locked --extra openai          # and/or --extra anthropic
export AGENT_LLM_PROVIDER=openai         # or anthropic; the default is "fake"
export AGENT_OPENAI_API_KEY=...          # your own key; never commit it
export AGENT_OPENAI_MODEL=...            # a model id you have access to; none is hardcoded
```

(`AGENT_ANTHROPIC_API_KEY` and `AGENT_ANTHROPIC_MODEL` for Anthropic.) Selecting a provider without its
key and model is a configuration error; there is no silent fallback. `examples/live_provider.py` is the
only script that can make a live call, and it makes one only when you run it deliberately. Anything sent
to a provider leaves your process and is subject to that provider's data policies. For the container:
`docker build --build-arg PROVIDER_EXTRAS="openai anthropic" .`. Details: [docs/reference.md](docs/reference.md).

## HTTP API

Single-tenant, trusted-operator service, localhost by default. One bearer token grants full access.

| Endpoint | Purpose |
| --- | --- |
| `GET /health`, `GET /ready` | liveness and readiness (public, minimal) |
| `GET /api/v1/agents`, `GET /api/v1/workflows` | discovery |
| `POST /api/v1/sessions`, `GET`/`DELETE /api/v1/sessions/{id}` | session lifecycle (metadata only) |
| `POST /api/v1/agents/{id}/run`, `POST /api/v1/workflows/{id}/run` | submit a run, answered with `202` and a task id |
| `GET /api/v1/tasks/{id}`, `POST /api/v1/tasks/{id}/cancel` | poll and cancel |
| `GET /api/v1/metrics`, `GET /api/v1/metrics/prometheus` | bounded metrics (authenticated) |

Run locally with `AGENT_API_TOKEN=... uv run python -m ai_agent_engineering.api`. The complete reference,
with executed examples, error shapes and configuration, is in [docs/api.md](docs/api.md).

## Evaluation

`python -m ai_agent_engineering.evaluation` runs a deterministic, offline suite through the real runtime,
workflow engine and sessions with simulated providers. No model judges anything: every check is an exact
comparison, and the report is byte-identical across runs. It evaluates runtime behavior (task completion,
tool selection and arguments, structured output, workflow routing, policy compliance, budget adherence,
error recovery, session isolation), **not** language-model quality. Negative-control tests show it can fail.

Recorded result (executed locally, 2026-12-17): **50 / 50 cases, 147 / 147 checks** across 13 scenario
categories. Treat this as a regression guard. See [docs/evaluation.md](docs/evaluation.md).

## Testing

```bash
uv lock --check && uv run ruff check . && uv run ruff format --check . && uv run mypy
uv run pytest                              # all suites, 90% branch-coverage gate
uv run pytest -m security --no-cov         # security invariants and repository hygiene
uv run python scripts/api_smoke.py         # real local HTTP server
uv run python scripts/container_verify.py --build   # Docker (needs Docker)
```

| Suite | Tests | Purpose |
| --- | ---: | --- |
| `tests/unit` | 983 | components in isolation; real SDKs over mocked HTTP for the adapters |
| `tests/integration` | 24 | offline workflows, real ASGI and loopback-socket servers |
| `tests/security` | 124 | prompt-injection, authorization, isolation, secrets, API hardening, scanner and CI hygiene |
| `tests/performance` | 12 | behavior under load (cleanup, bounds, no leaks); never timing thresholds |

Measured locally on macOS arm64 and in a Linux container (Python 3.12): 1,143 tests passed, 100.00 %
statement and branch coverage. Tests that need an optional extra skip cleanly when it is not installed
(in a core-only environment every other test passes). The adapters' tests are not interoperability tests.

## Security architecture

Design principles: untrusted by default (model output, tool results, handoff data, user input);
authorization by deterministic code at the point of use; everything bounded; nothing sensitive in logs,
metrics or errors; default denial.

- **Tool authorization:** policy before every invocation; model-supplied approval claims are ignored.
- **Prompt injection:** user text, tool results and handoffs never enter system instructions; defense
  rests on policy, not detection. **Prompt injection cannot be eliminated**; offline tests verify specific
  invariants against a simulated, fully compliant manipulated model, not real-model robustness.
- **API:** constant-time token comparison, per-peer rate limit and lockout (forwarded headers ignored),
  body-size and in-flight limits, minimal errors, `Cache-Control: no-store`, metrics behind auth.
- **Supply chain:** locked dependencies, `pip-audit`, Dependabot, SHA-pinned Actions, checksum-verified
  tool downloads, digest-pinned base images, secret scanning with a one-value exception.
- **Container:** non-root, read-only, capability-free, loopback-published, no baked credentials.

The final audit found and fixed one real defect (client-spoofable identity through `X-Forwarded-For`; see
the [changelog](CHANGELOG.md)). This is a reference, not a claim of being sandboxed or free of
vulnerabilities. Tools are trusted in-process code. Read [SECURITY.md](SECURITY.md) and the
[threat model](docs/threat-model.md); report vulnerabilities privately as described there.

## Performance

Measured on one macOS arm64 laptop (12 CPUs, Python 3.12.16) with **simulated, zero-latency providers**,
so these figures show this project's own orchestration overhead and **not** real LLM latency, which
dominates by orders of magnitude. Single runs on a busy machine vary noticeably.

| Measurement (one run) | Result |
| --- | --- |
| Agent run without tools / with one tool call (median) | about 1 ms / about 2 ms |
| Sequential 3-agent workflow (median) | about 4 ms (roughly 1.2 ms orchestration per agent) |
| 200 concurrent workflows | all succeeded, no leftover tasks |
| Queue saturation, 200-request burst against 20 slots | 20 accepted, 180 rejected, none leaked |
| Heap growth over 3,000 executions | about 1 KiB |

Methodology, variance and every table: [docs/performance.md](docs/performance.md). No timing threshold is
enforced anywhere.

## Repository structure

```
src/ai_agent_engineering/
  domain/ llm/ tools/ tracing/ context/ memory/   contracts, models, pure logic
  runtime/ agents/ workflow/ tasks/               execution, orchestration, background tasks
  infrastructure/                                 offline providers, OpenAI/Anthropic adapters, factory
  demo/                                           simulated demo agents and workflows
  api/                                            optional FastAPI service, guards, healthcheck
  metrics/ evaluation/                            bounded metrics; deterministic evaluation + dataset
tests/{unit,integration,security,performance}/
examples/  benchmarks/  scripts/                  demos, benchmark harness, smoke/container verification
docs/                                             architecture, api, docker, threat model, evaluation,
                                                  observability, performance, reference, adr/
.github/                                          workflows (ci, security, codeql, benchmarks), dependabot
Dockerfile  compose.yaml  .dockerignore  .gitleaks.toml  pyproject.toml  uv.lock
SECURITY.md  CHANGELOG.md  CONTRIBUTING.md  THIRD_PARTY_NOTICES.md
```

## Known limitations

- Prompt injection and malicious tools are not solved: tools are trusted in-process code with no sandbox,
  and cancellation is cooperative.
- Token and cost caps are best-effort; there is no monetary limit.
- State is in memory and single-process: no persistence, no horizontal scaling; the API has one shared
  token and no per-user isolation, quotas or TLS.
- Real OpenAI/Anthropic behavior is unverified; streaming, images, hosted tools and prompt-caching
  controls are not supported.
- Only linux/arm64 container images were built and tested.
- The GitHub Actions workflows were validated locally (actionlint) but **had not run on GitHub** when
  this was written; no remote CI result is claimed.
- No license has been selected.

## Future improvements

Authorized live-provider interoperability tests; streaming; durable session/task backends; per-user
authentication and quotas; export of traces and metrics (for example OpenTelemetry); tool sandboxing;
retrieval and summarizing memory; human-in-the-loop approval workflows; multi-architecture image builds;
image scanning, signing and SBOMs. None of these is implemented.

## License and copyright

Copyright © 2026 Ioann Serediuk.

No license file is included and no license has been granted: all rights are reserved until the author
chooses one. Third-party dependencies keep their own licenses; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
