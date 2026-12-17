# ai-agent-engineering

A production-minded reference project for building AI agents in Python: typed domain models, an asynchronous runtime with tool calling, execution policies and budgets, provider adapters for OpenAI and Anthropic (optional), bounded session memory, deterministic context management, and automated tests. It is an independent engineering demonstration, not a commercial product.

**Status: Phase 4 (multi-agent orchestration, workflows, task management and an optional FastAPI service).** The base installation and every test and demonstration run offline, with no API keys, network access or paid services. The OpenAI and Anthropic adapters are optional extras tested against their real SDKs over a **mocked** HTTP transport only; they have not been exercised against the live services. The HTTP API is a **single-tenant, trusted-operator** service for local use and is not production-hardened (see [Security assumptions](#security-assumptions-and-limitations)).

## Technology stack

| Concern | Choice |
| --- | --- |
| Language | Python 3.12+ |
| Models and validation | Pydantic 2 |
| Configuration | Pydantic Settings |
| Concurrency | `asyncio` |
| Provider SDKs (optional extras) | `openai` (Responses API), `anthropic` (Messages API) |
| HTTP API (optional extra) | FastAPI, uvicorn (served on localhost) |
| Tests | pytest, pytest-asyncio, pytest-cov (90% minimum coverage), `httpx2` mock transport |
| Lint and format | Ruff |
| Type checking | mypy (strict, with the Pydantic plugin) |
| Packaging | uv, `pyproject.toml`, `uv.lock`, Hatchling build backend |

## Implemented

Phase 1 foundation: immutable validated domain models; the async `LLMProvider` protocol; `Tool` and `ToolRegistry`; validated environment configuration.

Phase 2 runtime: `AgentRuntime` (async loop, structured `ExecutionReport`), lifecycle state machine, sequential `ToolExecutor`, `ToolPolicy` with trusted approvals, budgets and deadlines, bounded retries, content-free tracing, four read-only demonstration tools.

Phase 3:

- **Providers:** `OpenAIProvider` (Responses API) and `AnthropicProvider` (Messages API), both asynchronous, with typed message conversion, multiple tool calls, normalized usage, error classification and resource cleanup. A provider factory selects explicitly; the fake provider stays the default.
- **Session memory:** `InMemorySessionStore` (bounded, expiring, versioned, concurrency-safe) and `ConversationRunner` for multi-turn conversations.
- **Context management:** `ContextManager` trims whole old turns deterministically, never splitting tool-call/result groups, with no LLM involved.
- **Token budgets:** a pre-request output-token cap derived from the remaining budget, plus post-response enforcement that stops execution without running tools.
- **Reliability:** provider errors are no longer retryable by default; plain tool exception text is no longer shown to the model; deeply immutable nested data; isolated fake-provider scripts (`fork()`).

Phase 4:

- **Multi-agent layer:** immutable `AgentDefinition`s (id, role instructions, tool allowlist, limits, provider key) in a validated `AgentRegistry`; `AgentExecutor` runs each invocation in an isolated context with only that agent's tools.
- **Workflows:** typed DAG definitions validated before execution (cycles, unknown agents or steps, duplicate ids, invalid routing sources); `WorkflowEngine` runs sequential and parallel steps, deterministic conditional routing, explicit handoffs, deadlines and cancellation.
- **Aggregate budgets:** a shared `WorkflowBudget` with reservations across steps, agent invocations, provider requests, tool calls, tokens and parallelism.
- **Demonstration agents:** research, analysis and review agents with read-only tools and a stateless simulated model.
- **Task manager:** bounded in-memory background tasks with cancellation, expiry, storage limits and shutdown cleanup.
- **FastAPI service (optional):** token-authenticated sessions, agent and workflow runs as tasks, sanitized errors, body-size limits, OpenAPI.
- **Observability:** allowlist-based structured JSON logging with request, workflow, agent and task correlation.
- **Provider reliability:** bounded `Retry-After` handling for the documented cases; configurable OpenAI reasoning state.

Phase 5:

- **Evaluation:** a deterministic, offline, provider-independent harness with a 50-case synthetic dataset, per-case and per-dimension reports (JSON and Markdown, byte-reproducible) and negative controls. It tests runtime mechanisms, **not** LLM quality ([docs/evaluation.md](docs/evaluation.md)).
- **Security hardening:** regression suite (`pytest -m security`) for prompt-injection, forged-approval, escalation, secret-exposure, cross-session, malformed-output, oversized-payload and budget-bypass invariants, enforced by deterministic policy; a repository hygiene suite; [SECURITY.md](SECURITY.md) and a [threat model](docs/threat-model.md).
- **Resource protection:** per-peer token-bucket rate limiting, authentication-failure lockout, in-flight request cap, security headers (`Cache-Control: no-store`), bounded trackers; forwarded headers are never trusted.
- **Token accounting:** optional strict usage policy (`require_usage_reporting`), provider response-size bound, depth-limited data handling, reservation-aware workflow accounting for missing usage.
- **Metrics:** bounded in-process registry with a fixed catalog and enumerated labels, authenticated JSON and Prometheus-text endpoints ([docs/observability.md](docs/observability.md)).
- **Benchmarks:** offline harness for orchestration overhead, concurrency, saturation, cleanup and memory growth ([docs/performance.md](docs/performance.md)).
- **CI configuration:** GitHub Actions (quality gates, evaluation, build, core-only install, API smoke, actionlint), security scans (pip-audit, gitleaks, bandit), CodeQL, Dependabot. These workflows have been validated locally with actionlint but **have not yet run on GitHub**.

## Architecture

```
domain <─ exceptions <─ llm, tools, tracing, context <─ runtime, memory <─ agents <─ workflow, tasks, demo <─ api (optional)
   ▲                                                         ▲
   └───────────────────────── config ────────────────────────┘     infrastructure: adapters and factory
```

- `domain` has no project dependencies and holds all data models.
- `llm`, `tools`, `agents`, `tracing`, `context` define contracts and pure logic (context trimming needs no provider).
- `runtime` orchestrates a run; `memory` stores and replays conversations on top of it.
- `infrastructure` holds adapters: fake/echo providers, the OpenAI and Anthropic adapters, and the provider factory. Adapters are the only modules that import an SDK, and they are imported lazily.
- `agents` adds definitions, the registry and the executor on top of the runtime; `workflow` and `tasks` orchestrate agents and background work; `demo` wires example agents and a simulated model; `api` is the only package that imports FastAPI and is never imported by the others.
- Dependencies point inward; there are no import cycles and no global mutable state. All collaborators (provider, registry, policy, sink, context manager, clock, sleep) are injected.

See [docs/architecture.md](docs/architecture.md) for details.

### Multi-provider architecture

```
AgentRuntime ──▶ LLMProvider (protocol: async complete(LLMRequest) -> LLMResponse)
                   ├─ EchoLLMProvider / FakeLLMProvider   (offline, deterministic)
                   ├─ OpenAIProvider                      (extra: openai)
                   └─ AnthropicProvider                   (extra: anthropic)
```

The core never sees SDK objects. `LLMRequest`/`LLMResponse` are plain domain models; each adapter converts to and from its provider's wire format. Provider-specific data that must be replayed verbatim (OpenAI encrypted reasoning items, Anthropic thinking blocks) travels as JSON in `Message.provider_state`, keyed by provider name, and is never sent to a different provider.

**OpenAI: Responses API.** OpenAI's [migration guide](https://developers.openai.com/api/docs/guides/migrate-to-responses) (read during development, December 2026) says Chat Completions remains supported but Responses is recommended for all new projects, and that Chat Completions does not support tool calling for reasoning models from GPT-5.4 onward with reasoning enabled, and that some newer models require Responses for tool calling. Because this project is built around tool calling, the adapter uses Responses, statelessly (`store=False`), replaying encrypted reasoning items as the guide describes. Trade-off: the conversion is more involved than Chat Completions (items instead of messages).

**Anthropic: Messages API** with client-defined tools. Leading system messages become the top-level `system` parameter; parallel tool results are merged into a single user message; thinking blocks are replayed verbatim. Unsupported: streaming, images/documents, server tools, prompt-caching controls, thinking configuration, forced tool choice. Responses containing any other content block type are rejected as malformed.

Both adapters build their SDK client with `max_retries=0`: **the runtime's retry policy is the only retry layer.** Per-request timeouts come from `LLMRequest.timeout_seconds`.

### Provider configuration

Selection is explicit. With nothing configured you get the offline `EchoLLMProvider`.

| Variable | Meaning |
| --- | --- |
| `AGENT_LLM_PROVIDER` | `fake` (default), `openai` or `anthropic` |
| `AGENT_OPENAI_API_KEY`, `AGENT_OPENAI_MODEL` | required when `openai` is selected |
| `AGENT_ANTHROPIC_API_KEY`, `AGENT_ANTHROPIC_MODEL` | required when `anthropic` is selected |
| `AGENT_MAX_OUTPUT_TOKENS` | per-response output cap (default 4096) |
| `AGENT_MAX_CONTEXT_MESSAGES`, `AGENT_MAX_CONTEXT_TOKENS` | optional context limits |
| `AGENT_SESSION_MAX_SESSIONS`, `AGENT_SESSION_MAX_MESSAGES`, `AGENT_SESSION_TTL_SECONDS` | session store bounds |

Model identifiers are configuration; none is hardcoded (only their shape is validated). Selecting a provider without its key or model raises an actionable `ConfigurationError` naming the missing variables; there is no fallback to another provider. Constructing a provider makes no network request. API keys are `SecretStr`: they do not appear in `repr`, logs, traces or error messages.

```python
import asyncio

from ai_agent_engineering.config import load_settings
from ai_agent_engineering.infrastructure import close_provider, create_provider


async def main() -> None:
    provider = create_provider(
        load_settings(env_file=None)
    )  # fake unless AGENT_LLM_PROVIDER says otherwise
    print(type(provider).__name__)  # EchoLLMProvider
    await close_provider(provider)  # releases HTTP connections for live providers


asyncio.run(main())
```

### Message conversion flow

```
Message (domain) ──▶ adapter.build_request ──▶ SDK call ──▶ adapter.parse_response ──▶ LLMResponse
   system   ─▶ OpenAI `instructions` | Anthropic `system`   (leading system messages only)
   user     ─▶ user input             | user message
   assistant+tool_calls ─▶ [reasoning items] message + function_call items
                         | [thinking blocks] text + tool_use blocks
   tool     ─▶ function_call_output   | tool_result block (consecutive results share one user message)
```

A system message after the first non-system message is rejected before any request, because neither API can represent it faithfully. Tool call ids come from the provider and are never invented; malformed JSON arguments, missing ids, invalid tool names, unknown block/item types and inconsistent stop reasons all raise `ProviderMalformedResponseError` instead of being repaired.

### Session memory architecture

`InMemorySessionStore` keeps `SessionSnapshot`s (immutable) keyed by session id.

- Bounded: `max_sessions` (creation beyond it fails; nothing is silently evicted) and `max_messages_per_session` (an append that would exceed it fails and changes nothing).
- Expiry: a session expires `ttl_seconds` after its last *write*; reads do not extend it. Expired and deleted sessions are removed from the store.
- Concurrency: operations are serialized by an `asyncio.Lock`, and every write carries `expected_version`. A stale version raises `VersionConflictError`, so two simultaneous executions on one session cannot silently overwrite each other.
- Only user, assistant and tool messages are stored; system instructions are supplied by the application per request, so stored data can never reach the privileged channel. Tool calls and results must stay paired.
- `ConversationRunner` loads a snapshot, runs the agent, and appends the turn **only if the execution succeeded** (failed, limited, denied or cancelled runs can end in unanswered tool calls, which providers reject). A concurrent writer produces a `ConversationPersistenceError` carrying the finished `ExecutionReport`, so the work is not lost.

Session ids are lookup keys, **not authentication or authorization.** Anyone who can call the store can read any session; authenticate and authorize callers elsewhere.

### Context management strategy

`ContextManager.prepare(messages, tools)` is pure and deterministic:

1. Keep every leading system message and the **current turn** (the last user message and everything after it) untouched.
2. Drop whole older turns, oldest first, until `max_messages` and `max_context_tokens` are satisfied. Because turns are dropped whole, assistant tool calls and their results always stay together.
3. If the mandatory part alone exceeds a limit, raise `ContextBudgetExceededError` (the runtime ends with `LIMIT_EXCEEDED` / `CONTEXT_LIMIT`). Content is never truncated, summarized or rewritten, and nothing is ever added to system messages.

Token counts here are **estimates** (UTF-8 bytes / 3, deliberately conservative), used only for local decisions. They are distinct from provider-reported usage. Tool definitions count toward the estimate: the four built-in tools alone are estimated at about 1,000 tokens, so very small budgets are refused before any request.

### Token accounting and limits

- **Before a request:** the runtime requests `min(max_output_tokens, remaining budget - estimated prompt tokens)` output tokens from the provider; if that is below 1 the request is refused locally.
- **After a response:** actual provider-reported usage is recorded. If the cumulative total exceeds `max_total_tokens`, the execution ends as `LIMIT_EXCEEDED` (`TOKEN_LIMIT`); tools from that response are not run and the answer is not reported as a success. Truncation by the output limit ends the same way.
- **Failed attempts:** usage a provider reports on an error (`ProviderError.usage`) still counts.
- **Missing usage:** if a provider reports none, nothing is invented. The response is counted in `stats.responses_without_usage` and a trace attribute; a provider that never reports usage therefore cannot be bounded by the token budget (steps, requests, deadline and output caps still apply).
- Exact pre-request guarantees depend on the provider: the estimate can differ from the provider's own tokenization, so one response can still overshoot before it is caught.

### Execution lifecycle

```
PENDING ──▶ RUNNING ──┬─▶ SUCCEEDED       final response produced
                      ├─▶ FAILED          provider failure / invalid provider response / invalid request / internal error
                      ├─▶ TIMED_OUT       overall deadline exceeded
                      ├─▶ LIMIT_EXCEEDED  step, provider-request, tool-call, token or context limit
                      ├─▶ POLICY_DENIED   a tool call was denied by policy
                      └─▶ CANCELLED       task cancelled (CancelledError is re-raised)
```

Each terminal outcome has exactly one `TerminationReason`, from which the status is derived. Terminal states cannot change.

### Tool calling flow

```
provider response with tool calls
  ├─ duplicate call ids?                  ─▶ FAILED (nothing executed)
  └─ for each call, in model order:
       count attempt ─▶ size check ─▶ lookup ─▶ validate arguments
         ─▶ authorize (policy / approval) ─▶ invoke with timeout ─▶ validate result and size
       ├─ denied                          ─▶ POLICY_DENIED, tool never invoked
       ├─ recoverable failure             ─▶ error result sent back to the model, loop continues
       └─ success                         ─▶ result sent back to the model, loop continues
```

Tools run strictly sequentially; there is no concurrent tool execution.

### Execution policies and permissions

- Read-only tools are allowed unless denylisted or outside an allowlist.
- Side-effecting tools are **denied by default**. They run only if the `ApprovalHandler` supplied by the trusted application returns exactly `True` for that call.
- A denylist always wins; an allowlist restricts but never grants approval.
- Approval can never come from model output or tool results, and handler errors deny (fail closed).
- Authorization happens inside `ToolExecutor`, immediately before invocation. A denied call is never invoked.

### Execution limits and retries

`ExecutionLimits` (per request; defaults in parentheses; configurable via `AGENT_*` variables):

| Limit | Meaning |
| --- | --- |
| `max_steps` (10) | Model round trips |
| `max_provider_requests` (20) | Provider attempts, retries included |
| `max_provider_retries` (2) | Retries per provider request |
| `max_tool_calls` (20) | Attempted tool calls, rejected ones included |
| `max_total_tokens` (100000) | Cumulative provider-reported tokens |
| `max_output_tokens` (4096) | Requested output cap per response (also reduced to fit the budget) |
| `provider_timeout_seconds` (30) / `tool_timeout_seconds` (10) | Per provider attempt / per tool call |
| `timeout_seconds` (30) | Overall deadline (monotonic clock) |
| `max_tool_input_bytes` / `max_tool_output_bytes` | Serialized JSON size of tool arguments / results |

Budgets are checked before additional work starts and are never reset by retries.

### Error classification

Adapters normalize SDK failures. Only transient conditions are retryable; **anything unrecognized is not.**

| Condition | Error | Retryable |
| --- | --- | --- |
| Client timeout, HTTP 408 | `ProviderTimeoutError` | yes |
| Connection failure | `ProviderConnectionError` | yes |
| HTTP 429 (rate limit) | `ProviderRateLimitError` | yes |
| HTTP 500/502/503/504 (and 529 for Anthropic) | `ProviderUnavailableError` | yes |
| Quota/billing: OpenAI 429 `insufficient_quota`; Anthropic 402 and spend-limit errors | `ProviderQuotaError` | no |
| 401 | `ProviderAuthenticationError` | no |
| 403 | `ProviderPermissionError` | no |
| 400/404/422, system message after start | `ProviderInvalidRequestError` | no |
| Context length (OpenAI `context_length_exceeded`, Anthropic "prompt is too long" / `model_context_window_exceeded`, 413) | `ProviderContextLengthError` | no |
| Off-contract response (bad JSON arguments, unknown item/block, missing id, inconsistent stop reason) | `ProviderMalformedResponseError` | no |
| Refusal or content filter | `ProviderRefusalError` | no |
| Other statuses (e.g. 501, 409), key-management errors, unknown SDK errors, any non-SDK exception | `ProviderError` | no |

**Retry-After.** Where the providers document it (Anthropic 429; OpenAI 429 rate limits and 503 overload), the header's seconds value is carried on the error as a floor: the runtime waits `max(backoff, Retry-After)`, never longer than the remaining execution deadline, and stops retrying instead of waiting if the hint exceeds `RetryPolicy.max_retry_after_seconds` (30 s). Missing, non-numeric, negative or HTTP-date values are ignored, billing and quota 429s are never retried, and the runtime still owns every retry. Raw provider response bodies are never copied into errors; only the status code and a short, pattern-checked provider code are kept.

### Cancellation

Cancellation is cooperative: `CancelledError` is recorded and re-raised, which cannot stop blocking or cancellation-resistant code inside a provider or tool.

## Multi-agent orchestration

### Agents

An `AgentDefinition` is **trusted application configuration**, validated and immutable: `id`, `name`, `description`, role `instructions` (sent only as the system message), `allowed_tools`, per-agent `ExecutionLimits`, and a `provider` key resolved by the executor's provider factory (credentials never live in a definition). Neither a model nor an API client can create or change one. `AgentRegistry` rejects duplicate ids and tools that are not registered, and can be frozen after startup.

`AgentExecutor` builds a fresh runtime for each invocation with: a tool registry containing **only** the agent's allowed tools (the model is never even offered others), a policy allowlisting the same set, the agent's own message history, and `AgentResult` as its typed output (no transcript, tool results or provider state). Side-effecting tools stay denied unless a *trusted* `ApprovalHandler` is passed to the executor by application code; the demo workflows and the API register none.

### Workflow definitions and execution

```
WorkflowDefinition ──validate──▶ engine ──▶ steps (DAG)
  steps: id, agent_id, instruction (trusted), depends_on, receives, include_input,
         condition (deterministic predicate on one dependency), join (all | any)
  limits: WorkflowLimits (aggregate budgets, max_parallel, deadline, max_handoff_bytes)
  output_steps: the first one that succeeded provides the final output
```

```
 research ──────────────▶ analyze ──▶ review ──┬─ starts_with "APPROVED" ─▶ publish
 (independent steps run concurrently,          └─ starts_with "REJECTED" ─▶ supplement
  up to max_parallel)
```

Rules: a step starts when all dependencies are finished; ready steps start in definition order. A step is **skipped** when its join rule is unmet or its routing condition is false (`all`: every dependency must have succeeded; `any`: at least one). Conditions are plain predicates (`equals`, `contains`, `not_contains`, `starts_with`) on the stripped, case-sensitive output of a dependency; there is no expression language and nothing is evaluated. A model's output can therefore only choose between branches the author declared; it cannot name a destination, add a step or pick an agent. Definitions are checked before running: duplicate step ids, unknown agents, unknown/self/repeated dependencies, handoff or routing sources that are not dependencies, unknown output steps and **cycles** are rejected, so recursion and unbounded delegation are impossible by construction.

Failure policy is fail-fast: a failed step, an exhausted budget, an invalid handoff or the workflow deadline cancels running steps and reports unstarted ones as `not_run`. **The engine never retries a workflow or a completed step.** Cancelling the task that runs a workflow cancels every step, charges the usage already known, and leaves no child tasks behind.

### Handoffs and trust

A handoff is explicit: a step lists the dependencies it `receives`, and the workflow input is shared only with steps that set `include_input`. Upstream output is delivered inside a marked `<untrusted-data>` block of the receiver's **user** message (delimiter look-alikes in the payload are neutralized); it never enters system instructions and never changes the receiver's agent, tools or limits. Each `Handoff` record carries the workflow, run and correlation ids and a `Provenance` (source step, agent, execution id, `trust="untrusted_model_output"`). Payloads over `max_handoff_bytes` fail the workflow instead of being truncated, and the assembled step input is bounded.

### Aggregate budgets

`WorkflowBudget` bounds total runtime steps, agent invocations, provider requests, attempted tool calls (rejected ones included), reported tokens, parallelism and wall-clock time. Each invocation first **reserves** a slice of what is neither used nor reserved and runs with limits capped to it, so parallel invocations cannot spend the same remainder. If peers hold all of a resource, the next invocation waits for a release; if none do, it fails with a workflow limit error. On completion, failure or cancellation the reservation is replaced by the usage actually known (live counters are read even when a run is cancelled); missing usage is never estimated. An agent hitting a cap that came from the workflow budget ends the workflow as `limit_exceeded`; hitting its own limit is an ordinary step failure.

Limitations: token accounting stays retrospective. A reservation bounds an agent only through its own checks (pre-request estimate plus post-response enforcement), so one response can overshoot a reservation before it is caught; the engine then stops the workflow and records the actual figure. The pre-request estimate counts tool definitions, so very small workflow budgets are refused early.

## Task management

`TaskManager` is a **bounded, single-process, in-memory demonstration component, not a durable job queue**: tasks are lost on restart, nothing is retried, and nothing is shared between processes.

```
          submit                 slot free                    work returns
PENDING ──────────▶ (queued) ───────────▶ RUNNING ─┬──────────────────────▶ SUCCEEDED
   │                                         │      ├─ work reports failure ─▶ FAILED (result kept)
   │                                         │      └─ unexpected exception ─▶ FAILED (sanitized)
   └──────── cancel ─────────────────────────┴──────── cancel ──────────────▶ CANCELLED
```

At most `max_active` run and `max_queued` wait; further submissions get a capacity error. Finished tasks expire after `result_ttl_seconds` and at most `max_stored_results` are kept (oldest finished first); a pending or running task is never evicted. The manager owns every asyncio task it creates: `cancel` and `shutdown` cancel and await them. A task has exactly one terminal state: when cancellation races with completion, the first outcome the task observes wins and every reader sees it. `shutdown` returns the number of tasks that ignored cancellation (cooperative cancellation cannot stop blocking or cancellation-resistant code).

## HTTP API (optional)

Install the extra and serve on localhost:

```bash
uv sync --extra api
export AGENT_API_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
uv run python -m ai_agent_engineering.api          # binds 127.0.0.1:8000
```

The default application uses the simulated demo agents, so it needs no provider credentials. Setting `AGENT_LLM_PROVIDER=openai|anthropic` (with key and model) makes that provider serve the demo agents instead; that path is unverified against the live services.

### Access model

**Single-tenant, trusted-operator.** One server-configured bearer token grants full access to every agent, workflow, session and task. There are no users, roles or per-tenant isolation. Session ids are lookup keys, **not credentials**: any token holder can read or delete any session. Do not expose this service publicly.

| Variable | Default | Meaning |
| --- | --- | --- |
| `AGENT_API_TOKEN` | none (required, 16-256 chars) | Bearer token. Compared in constant time. Never logged or returned. |
| `AGENT_API_HOST` / `AGENT_API_PORT` | `127.0.0.1` / `8000` | Bind address. A non-loopback host additionally requires `AGENT_API_ALLOW_REMOTE_BIND=true`. |
| `AGENT_API_MAX_BODY_BYTES` | `16384` | Request body limit, counted on the bytes actually received. |
| `AGENT_API_DOCS_ENABLED` | `false` | Serve `/docs`, `/redoc`, `/openapi.json` (unauthenticated; no secrets). |
| `AGENT_API_MAX_ACTIVE_TASKS`, `_MAX_QUEUED_TASKS`, `_MAX_STORED_RESULTS`, `_RESULT_TTL_SECONDS` | `4`, `16`, `200`, `900` | Task bounds. |
| `AGENT_API_RATE_LIMIT_PER_MINUTE` / `_RATE_LIMIT_BURST` | `600` / `100` | Token bucket per transport peer address; `0` disables. Over the limit: 429 with `Retry-After`. |
| `AGENT_API_MAX_IN_FLIGHT_REQUESTS` | `64` | Concurrent requests admitted; excess get 503. |
| `AGENT_API_AUTH_FAILURE_LIMIT` / `_AUTH_FAILURE_WINDOW_SECONDS` | `10` / `60` | Failed authentications per peer per window before temporary lockout; `0` disables. |
| `AGENT_API_MAX_TRACKED_CLIENTS` | `1024` | Bound on per-peer tracking state. |

CORS is not enabled. Execution limits, instructions, tools, providers and workflow definitions are server-side only; request bodies reject unknown fields, so clients cannot supply them.

### Endpoints

| Method and path | Auth | Success | Notes |
| --- | --- | --- | --- |
| `GET /health` | no | 200 `{"status":"ok"}` | Liveness; nothing else. |
| `GET /ready` | no | 200 or 503 | `{"status":"ready"}` or `{"status":"not_ready"}`; 503 before startup completes and during shutdown. |
| `GET /api/v1/agents` | yes | 200 | id, name, description, allowed tool names (never instructions or limits). |
| `GET /api/v1/workflows` | yes | 200 | id, name, description, steps (id, agent, dependencies). |
| `POST /api/v1/sessions` | yes | 201 | `{"session_id","version","message_count"}`; 429 at capacity. |
| `GET /api/v1/sessions/{id}` | yes | 200 | Metadata only; history is never returned. 404 if unknown or expired. |
| `DELETE /api/v1/sessions/{id}` | yes | 204 | 404 if unknown. |
| `POST /api/v1/agents/{agent_id}/run` | yes | 202 + `Location` | Body `{"input","session_id"?}`. 404 unknown agent or session, 409 session in use, 429 task capacity. |
| `POST /api/v1/workflows/{workflow_id}/run` | yes | 202 + `Location` | Body `{"input"}`. 404, 429. |
| `GET /api/v1/tasks/{task_id}` | yes | 200 | Status and, when finished, the result. 404 if unknown or expired. |
| `POST /api/v1/tasks/{task_id}/cancel` | yes | 200 | Cancels and returns the task; a finished task is returned unchanged. |
| `GET /api/v1/metrics` | yes | 200 | Bounded metrics snapshot (JSON). |
| `GET /api/v1/metrics/prometheus` | yes | 200 | Prometheus text exposition of the same metrics. |

Other statuses: `400` malformed body, `401` (with `WWW-Authenticate: Bearer`), `413` body too large, `415` unsupported media type, `429` rate limited (with `Retry-After`), `503` overloaded, `422` validation (field locations and error types only; rejected input is never echoed), `500` generic. Execution failures are **not** HTTP errors: the task finishes as `failed` with a sanitized error code. Every response carries `X-Request-ID` (a valid client-supplied id is echoed, otherwise one is generated); error bodies include it.

### Examples

```bash
TOKEN=...   # the value of AGENT_API_TOKEN
curl -s -X POST localhost:8000/api/v1/sessions -H "Authorization: Bearer $TOKEN"
# 201 {"session_id":"9EjmY0g3-YLFL6J1Wz4MzQ","version":0,"message_count":0}

curl -s -X POST localhost:8000/api/v1/agents/research/run -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' -d '{"input":"What is a deadline?","session_id":"9EjmY0g3-YLFL6J1Wz4MzQ"}'
# 202 {"task_id":"7f26d06b...","kind":"agent","status":"pending"}   Location: /api/v1/tasks/7f26d06b...

curl -s localhost:8000/api/v1/tasks/7f26d06b... -H "Authorization: Bearer $TOKEN"
```

```json
{
  "task_id": "7f26d06ba2ea42489863c19018be41c6", "kind": "agent", "status": "succeeded",
  "created_at": "2026-12-17T12:26:21.348091Z", "started_at": "2026-12-17T12:26:21.348462Z",
  "finished_at": "2026-12-17T12:26:21.349390Z", "request_id": "6cd429acdd164d30a75f83746ccf5e2f",
  "result": {
    "result_type": "agent", "agent_id": "research", "status": "succeeded",
    "termination_reason": "final_response",
    "output": "RESEARCH term=deadline: An absolute point in time after which work is abandoned.",
    "error": null,
    "usage": {"prompt_tokens": 74, "completion_tokens": 14, "total_tokens": 88},
    "stats": {"steps": 2, "provider_requests": 2, "provider_retries": 0, "tool_calls_attempted": 1,
              "tool_calls_succeeded": 1, "tool_calls_failed": 0, "tool_calls_denied": 0,
              "elapsed_seconds": 0.0007},
    "session": {"session_id": "9EjmY0g3-YLFL6J1Wz4MzQ", "version": 1, "persisted": true}
  },
  "error": null
}
```

Errors share one shape:

```json
{"error": {"code": "validation_error", "message": "The request is invalid: body.system (extra_forbidden)", "request_id": "3afe7ad8..."}}
{"error": {"code": "unauthorized", "message": "Missing or invalid credentials.", "request_id": "0026b023..."}}
```

### Session consistency

Before returning 202, a run that names a `session_id` takes a per-session **lease**; a second run on the same session is rejected with `409 session_busy` before it does any work. The lease is released when the task finishes, fails, is cancelled or is rejected for capacity. Versioned storage remains the safety net: a turn is saved only if the session is unchanged and still exists, so deleting or expiring a session during execution can never resurrect it (the task fails with `session_not_found`), a conflicting write fails the task with `session_conflict`, and a completed execution is never repeated automatically. Only successful turns are stored.

### OpenAPI

Set `AGENT_API_DOCS_ENABLED=true`, then open `http://127.0.0.1:8000/docs` (or fetch `/openapi.json`). The schema documents bearer authentication, request models (`additionalProperties: false`, length limits), the 201/202/204 responses and the error model. Programmatically: `create_app(settings).openapi()`.

### Offline quick start

```bash
uv sync                                            # everything needed for tests and demos
uv run python examples/multi_agent_demo.py         # sequential, parallel, handoff, routing, cancellation, budget
uv run python examples/api_demo.py                 # starts the real API on 127.0.0.1 and calls it over HTTP
```

`api_demo.py` needs the API extra plus `httpx2` (installed with the dev group or either provider extra) and generates a throwaway token it never prints.

## Observability

See [docs/observability.md](docs/observability.md) for the metrics catalog and exposure rules. Logging goes through `StructuredLogger`: only fields on a fixed allowlist (`request_id`, `correlation_id`, `workflow_id`, `run_id`, `step_id`, `agent_id`, `execution_id`, `task_id`, `status`, durations, counters, error categories) are emitted, and only as numbers, booleans or short identifier-like strings. Free text cannot pass the filter, so prompts, histories, request bodies, tool data, provider state and credentials are never logged. HTTP logs use the matched **route template**, never headers, query strings or raw paths. A failure inside logging is swallowed and cannot change a result or a permission decision. Nothing is configured by default; `configure_json_logging()` (used by `python -m ai_agent_engineering.api`) attaches a JSON handler. Correlation flows request id, task, workflow run, step and agent execution events.

## Directory structure

```
src/ai_agent_engineering/
├── domain/           # models, enums, immutable containers (frozen.py), report
├── context/          # conversation structure rules, token estimation, ContextManager
├── memory/           # sessions: store, ConversationRunner, per-session leases
├── agents/           # Agent protocol, AgentDefinition, AgentRegistry, AgentExecutor
├── workflow/         # definitions, validation, WorkflowBudget, WorkflowEngine, registry
├── tasks/            # TaskManager (bounded in-memory background tasks)
├── demo/             # demonstration agents, workflows and the simulated model
├── api/              # optional FastAPI app: settings, security, middleware, routes, models
├── llm/              # LLMProvider protocol, request/response, provider configs
├── tools/            # Tool base class, ToolRegistry, builtin/ demonstration tools
├── runtime/          # AgentRuntime, ToolExecutor, ToolPolicy, budget, state, retry, tracer
├── tracing/          # execution events, sinks, structured logging
├── metrics/          # bounded metrics registry, Prometheus rendering, safe recording
├── evaluation/       # deterministic offline evaluation framework + synthetic dataset
├── infrastructure/   # fake/echo providers, OpenAI + Anthropic adapters, provider factory
├── config.py         # Settings and load_settings
└── exceptions.py     # typed exceptions
examples/             # offline_demo, session_memory_demo, multi_agent_demo, api_demo, live_provider (opt-in)
benchmarks/           # offline performance/reliability benchmark harness
scripts/              # API smoke test, core-install check (used by CI)
docs/                 # architecture, threat model, evaluation, observability, performance
.github/              # workflows (CI, security, CodeQL, manual benchmarks) and Dependabot
SECURITY.md           # security policy and vulnerability reporting
tests/unit/           # deterministic unit tests
tests/security/       # security invariant regression + repository hygiene (pytest -m security)
tests/performance/    # behavioral reliability checks (no timing thresholds)
tests/integration/    # offline workflows, real SDKs over mocked HTTP, real ASGI and loopback-socket tests
```

## Installation

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                      # Python 3.12, locked dependencies, dev tools and both SDKs for the tests
cp .env.example .env         # optional; every setting has a default
```

The **base package** depends only on `pydantic` and `pydantic-settings`. To use a live provider in your own project, install its extra:

```bash
pip install 'ai-agent-engineering[openai]'       # or: uv sync --extra openai
pip install 'ai-agent-engineering[anthropic]'    # or: uv sync --extra anthropic
```

The HTTP API needs `pip install 'ai-agent-engineering[api]'` (FastAPI and uvicorn).

Without an extra, selecting that provider fails with a message naming the extra to install; everything else keeps working.

## Example usage: provider and registry (Phase 1 API)

```python
import asyncio

from pydantic import BaseModel

from ai_agent_engineering.config import load_settings
from ai_agent_engineering.domain import Message, ToolCall, ToolSideEffect
from ai_agent_engineering.exceptions import ProviderTimeoutError
from ai_agent_engineering.infrastructure import (
    FakeLLMProvider,
    text_response,
    tool_call_response,
)
from ai_agent_engineering.llm import LLMRequest
from ai_agent_engineering.tools import Tool, ToolRegistry


class AddInput(BaseModel):
    a: int
    b: int


class AddOutput(BaseModel):
    total: int


class AddTool(Tool[AddInput, AddOutput]):
    name = "add"
    description = "Add two integers."
    input_model = AddInput
    output_model = AddOutput
    side_effect = ToolSideEffect.READ_ONLY

    async def execute(self, arguments: AddInput) -> AddOutput:
        return AddOutput(total=arguments.a + arguments.b)


async def main() -> None:
    limits = load_settings(env_file=None).execution_limits()
    registry = ToolRegistry()
    registry.register(AddTool())

    provider = FakeLLMProvider(
        [
            tool_call_response("call-1", "add", {"a": 2, "b": 3}),
            text_response("The sum is 5."),
            ProviderTimeoutError("simulated timeout"),
        ]
    )
    request = LLMRequest(
        messages=(Message.user("What is 2 + 3?"),),
        tools=registry.definitions(),
        timeout_seconds=limits.timeout_seconds,
    )

    first = await provider.complete(request)
    call: ToolCall = first.message.tool_calls[0]
    result = await registry.execute(call)
    print(result.output)  # {'total': 5}

    second = await provider.complete(request)
    print(second.message.content)  # The sum is 5.

    try:
        await provider.complete(request)
    except ProviderTimeoutError as exc:
        print(exc.to_error_info().code)  # provider_timeout


asyncio.run(main())
```

## Running an agent

```python
import asyncio

from ai_agent_engineering.domain import AgentRequest, Message
from ai_agent_engineering.infrastructure import FakeLLMProvider, text_response, tool_call_response
from ai_agent_engineering.runtime import AgentRuntime
from ai_agent_engineering.tools import ToolRegistry
from ai_agent_engineering.tools.builtin import register_builtin_tools


async def main() -> None:
    registry = ToolRegistry()
    register_builtin_tools(registry)
    provider = FakeLLMProvider(  # scripted, deterministic: not a real model
        [
            tool_call_response("c1", "calculator", {"operation": "add", "left": "2", "right": "3"}),
            text_response("The sum is 5."),
        ]
    )
    runtime = AgentRuntime(provider, registry)
    report = await runtime.execute(AgentRequest(messages=(Message.user("What is 2 + 3?"),)))
    print(report.status, report.termination_reason, report.stats.tool_calls_succeeded)


asyncio.run(main())
```

## Offline demonstrations

```bash
uv run python examples/offline_demo.py          # tool calling and a denied side-effecting tool
uv run python examples/multi_agent_demo.py      # multi-agent workflows (see above)
uv run python examples/api_demo.py              # real local API server plus HTTP client
uv run python examples/session_memory_demo.py   # provider selection, multi-turn memory, session
                                                # isolation, context trimming, token budget exhaustion
```

All model answers come from deterministic fake providers and are **simulated**, not real LLM inference. No network, API key or external service is used.

## Optional live provider usage

`examples/live_provider.py` sends one **real, billable** request. It refuses to run without `--live` and without explicit provider configuration:

```bash
uv sync --extra openai
export AGENT_LLM_PROVIDER=openai AGENT_OPENAI_API_KEY=... AGENT_OPENAI_MODEL=...   # your own values
uv run python examples/live_provider.py --live "What is 12.5 times 4?"
```

(Anthropic: `--extra anthropic`, `AGENT_LLM_PROVIDER=anthropic`, `AGENT_ANTHROPIC_API_KEY`, `AGENT_ANTHROPIC_MODEL`.) Tests and CI-style checks never run it.

## Verification

```bash
uv lock --check
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest          # unit + integration tests; coverage fails below 90%
uv run python examples/offline_demo.py
uv run python examples/session_memory_demo.py
uv run python examples/multi_agent_demo.py
uv run python examples/api_demo.py
uv run pytest -m security --no-cov                      # security regression suite
uv run python -m ai_agent_engineering.evaluation        # offline deterministic evaluation
uv run python benchmarks/run_benchmarks.py --scale 0.2  # offline benchmarks (see docs/performance.md)
uv run python scripts/api_smoke.py                      # real local HTTP smoke test
uv build               # sdist and wheel into dist/
```

Local security scans (versions used for the recorded results are pinned in `.github/workflows/security.yml`): `uv export --locked --all-extras --no-emit-project --no-hashes --format requirements-txt -o /tmp/r.txt && uvx pip-audit==2.10.1 -r /tmp/r.txt --no-deps --disable-pip`, `uvx bandit==1.9.4 -c pyproject.toml -r src examples benchmarks scripts`, and `gitleaks git --redact -c .gitleaks.toml .`.

**What the provider tests are, and are not.** The adapter tests drive the *real* `openai` and `anthropic` SDKs over a mocked HTTP transport (`httpx2.MockTransport`). They assert the exact serialized request bodies and parse representative response and error payloads, so request construction, SDK parsing and error classification are exercised. They are **not** real interoperability tests: no request has ever been sent to OpenAI or Anthropic from this repository, the fixture payloads are written from the SDK types and documentation, and live behavior (new response item types, model-specific parameter limits, `include=reasoning.encrypted_content` on non-reasoning models) is unverified. Treat the adapters as untested against the live services until you run `examples/live_provider.py` with your own credentials.

Without the extras installed, the SDK-dependent tests are skipped (`importorskip`) and the rest of the suite passes; coverage of the adapters then does not count.

## Privacy considerations

- **Traces are content-free:** identifiers, counters and error codes only. No prompts, histories, tool arguments or results, exception text or credentials.
- **Sensitive by design:** session history, `ExecutionReport` (transcript, tool results), `Message.provider_state` (may hold encrypted reasoning or signatures) and approval requests (include tool arguments) can contain private data. Handle them accordingly.
- **No disk persistence:** sessions live only in process memory. Deletion and expiry remove the store's record, but Python does not guarantee when memory is wiped, and copies already given to callers (snapshots, reports, provider SDK buffers) are outside the store's control.
- **Provider side:** anything sent to a live provider leaves your process and is subject to that provider's data policies. `store=False` is requested from OpenAI; consult each provider's retention terms.
- **Session isolation** is by id lookup within one process, not a security boundary.

## Security assumptions and limitations

- **API:** single-tenant, trusted operator; one shared bearer token (constant-time comparison, never logged). Not multi-tenant; rate limiting, lockout and admission control are keyed by the transport peer address only (best-effort, in-memory, not DDoS protection); no TLS (terminate it in front, or keep it on loopback); no CORS, and tokens are not cookies. Session ids are not credentials. Responses never include transcripts, tool arguments or results, provider state, system instructions, approval arguments or exception text.
- **Request bodies** are counted on the bytes actually received (not only `Content-Length`); uvicorn additionally enforces declared framing. Task, session and body limits bound memory, but there is no per-user quota.
- **Agents and workflows** are trusted configuration. Agent output is untrusted data wherever it flows; handoffs never widen tools or limits; tools remain trusted application code and the policy layer is not an operating-system sandbox.

- **Registered tools are trusted application code.** The policy layer decides whether a model-requested call may reach a tool; it is **not an operating-system sandbox** and does not restrict what a tool does once invoked.
- **Cancellation and timeouts are cooperative** and cannot forcibly stop blocking or cancellation-resistant code.
- **Plain tool exceptions are masked.** Only `PublicToolError` text reaches the model; its author must guarantee it is safe. Use `ToolModel` for tool input models so unknown arguments are rejected.
- The approval handler receives the call's arguments so a trusted approver can decide; do not log them there if they may be sensitive.
- **Estimated tokens are approximate**, and usage-less providers cannot be bounded by the token budget.

## Current limitations

- **Orchestration:** the task manager and sessions are single-process and in-memory; there is no durable queue, no distributed workers and no persistence. Workflows are static DAGs with fail-fast semantics; there is no human approval step, dynamic delegation or sub-workflow. Parallel agents share one event loop (CPU-bound tools block it).
- **API:** one token for everyone, localhost-oriented, no streaming, no per-user quotas, no audit log beyond structured logs. The demo agents' answers come from a rule-based simulation unless a live provider is explicitly selected (unverified).

- Live provider adapters are untested against the real services (see Verification); OpenAI/Anthropic features beyond text and function tools (streaming, images, hosted tools, caching controls, thinking configuration) are not supported.
- Sessions are in-memory and single-process; there is no persistence, sharing between processes, or summarization of dropped context.
- The runtime is sequential and single-agent; there is no concurrent tool execution.
- Backoff is fixed exponential without jitter; a provider `Retry-After` acts as a bounded floor.
- No containerization or release packaging yet (Phase 6). The GitHub workflows have not been run on GitHub.
- Prompt injection cannot be eliminated; token and cost caps are not exact guarantees (see [docs/threat-model.md](docs/threat-model.md)).

## Upgrade notes (Phase 4 to Phase 5)

- New optional limits: `ExecutionLimits.require_usage_reporting` (default `False`) and `max_response_bytes` (default 262,144); new error codes `USAGE_UNREPORTED`, `RESPONSE_TOO_LARGE`, `RATE_LIMITED`, `OVERLOADED`.
- Nested data deeper than 64 levels is rejected. API responses now send `Cache-Control: no-store`; malformed JSON returns 400 and non-JSON content types 415.
- The multi-agent demo's budget scenario uses 700 tokens (the earlier 550 was below the runtime's conservative pre-request estimate).

## Upgrade notes (Phase 3 to Phase 4)

- `ProviderError` gained `retry_after_seconds`; `RetryPolicy` gained `max_retry_after_seconds`; `AgentRuntime.execute` gained an optional read-only `observer` for live budget counters.
- `OpenAIConfig` gained `reasoning_state` (`encrypted` default; `none` stops requesting `reasoning.encrypted_content` and replaying reasoning items). Reasoning items without encrypted content are no longer stored, because they cannot be replayed statelessly.
- `ToolRegistry.restricted_to(names)` and new exceptions and error codes were added; the `agents` package now exports definitions, registry and executor in addition to the `Agent` protocol.
- New optional extra `api` (FastAPI, uvicorn); the base dependencies are unchanged.

## Upgrade notes (Phase 2 to Phase 3)

Intentional behavior changes:

- `ProviderError` is **no longer retryable by default**; the transient subclasses are. Code that raised a bare `ProviderError` expecting retries must use `ProviderUnavailableError`, `ProviderRateLimitError`, etc., or pass `retryable=True`.
- A plain `ToolExecutionError`'s message is no longer shown to the model or callers; raise `PublicToolError` for safe messages. The built-in tools do.
- A response whose usage exceeds the token budget now ends as `LIMIT_EXCEEDED` instead of being delivered; the token budget also gates requests up front.
- Nested data in domain models (tool arguments, results, schemas, details, metadata) is deeply immutable: read-only mappings and tuples instead of `dict`/`list`. Serialization still produces plain JSON types.
- `ProviderAuthenticationError`/`ProviderInvalidRequestError` now have their own error codes; `LLMResponse` must contain an assistant message (unchanged) and gains `usage_reported` and `stop_reason`; `LLMRequest` gains `max_output_tokens`.
- `AGENT_LLM_PROVIDER` now also accepts `openai` and `anthropic`.

## Roadmap

Implemented: Phases 1 to 4.

Planned, not implemented:

5. Live interoperability verification of the adapters with authorized credentials; streaming responses and endpoints; durable, shared session and task backends; per-client authentication, quotas and rate limits; metrics and tracing export.
6. Retrieval and richer memory (summarization); human-in-the-loop approval workflows.
7. Containerization, deployment infrastructure and CI.

Copyright © 2026 Ioann Serediuk.
