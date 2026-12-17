# Runtime architecture

This note describes how one execution flows through the runtime and which component owns which decision.

## Components

| Component | Responsibility |
| --- | --- |
| `AgentRuntime` | Orchestration: the step loop, provider calls, retries, final report. Holds no per-execution state. |
| `ExecutionState` | Lifecycle state machine, transcript, tool results, tool-call-id registry. One per execution. |
| `ExecutionBudget` | Counters and deadline for steps, provider requests, tool calls, tokens, time. One per execution. |
| `ToolExecutor` | Per-call pipeline: size checks, lookup, validation, authorization, timed invocation, output validation. |
| `ToolPolicy` | Allowlist, denylist, read-only vs. side-effecting, and the trusted `ApprovalHandler`. |
| `RetryPolicy` | Backoff schedule only. The retry count is the `max_provider_retries` limit. |
| `ExecutionTracer` + `EventSink` | Structured, content-free trace events. Observes; never mutates. |
| `ContextManager` | Deterministic per-request context preparation (Phase 3). No LLM calls. |
| `ConversationRunner` + `SessionStore` | Multi-turn conversations over bounded, versioned in-memory sessions (Phase 3). |
| `OpenAIProvider`, `AnthropicProvider` | Optional SDK adapters behind `LLMProvider` (Phase 3). |

`AgentRuntime` creates a fresh `ExecutionState`, `ExecutionBudget` and `ExecutionTracer` for every `execute()` call, so concurrent executions share only the injected (stateless) provider, registry and policy.

## Lifecycle

```
PENDING ──start──▶ RUNNING ──┬─▶ SUCCEEDED       (termination: final_response)
   │                         ├─▶ FAILED          (provider_failure | invalid_provider_response | invalid_request | internal_error)
   │                         ├─▶ TIMED_OUT       (deadline_exceeded)
   │                         ├─▶ LIMIT_EXCEEDED  (step_limit | provider_request_limit | tool_call_limit | token_limit | context_limit)
   │                         ├─▶ POLICY_DENIED   (policy_denied)
   │                         └─▶ CANCELLED       (cancelled)
   └──────────────────────────▶ CANCELLED
```

Terminal states are final. The status is derived from the `TerminationReason` (`reason.status`), so status and reason cannot disagree, and `ExecutionReport` validates that its response agrees too. `SUCCEEDED` is the "completed" state.

## One step

```
check deadline, step budget
  └─▶ prepare context (trim whole old turns; error if the mandatory part does not fit)
  └─▶ pre-request token check (output cap = min(max_output_tokens, remaining - estimated prompt))
  └─▶ provider request  (check request budget; timeout = min(provider_timeout, time left))
        ├─ retryable failure and retries left ─▶ backoff ─▶ provider request again (same budget)
        └─ response ─▶ record actual usage ─▶ over budget or cut off by max tokens? ─▶ LIMIT_EXCEEDED
              ├─ no tool calls ─▶ FINAL_RESPONSE
              └─ tool calls ─▶ reject duplicate ids ─▶ for each call, in model order:
                     count attempt (tool-call budget) ─▶ ToolExecutor
```

## Tool pipeline and failure handling

| Stage | Failure | Outcome |
| --- | --- | --- |
| Input size | too large | error result returned to the model |
| Lookup | unknown tool | error result returned to the model |
| Argument validation | malformed arguments | error result returned to the model |
| Authorization (immediately before invocation) | denied | **execution ends** with `POLICY_DENIED`; tool not invoked |
| Invocation | tool error / unexpected exception | sanitized error result returned to the model; the message is generic unless the tool raised `PublicToolError` |
| Invocation | tool timeout | error result returned to the model |
| Invocation | overall deadline reached | **execution ends** with `TIMED_OUT` |
| Output validation | wrong type / schema / too large | error result returned to the model |

Recoverable failures still consume the step and tool-call budgets, so a model cannot loop on failing calls. A policy denial ends the execution because a model that requests something forbidden should not get to probe the policy further.

## Trust boundaries

- **Model output is untrusted.** Tool names and arguments are validated; approval is never read from them.
- **Tool results are untrusted data.** They are returned to the model as tool messages and never influence policy.
- **Session history and `provider_state` are data, never instructions.** They are replayed to the model but never merged into system messages or consulted by policy.
- **Approvals come only from the `ApprovalHandler`** supplied by the application that constructs the runtime.
- **Registered tools are trusted application code.** The policy layer decides whether a call may reach a tool; it does not confine what the tool does. It is not an operating-system sandbox.

## Provider layer (Phase 3)

`LLMRequest` carries messages, tool definitions, a timeout and an optional `max_output_tokens`. `LLMResponse` carries one assistant message, `usage`, `usage_reported` (False when the provider sent none; usage is then zero, never estimated) and a normalized `stop_reason` (`end_turn`, `tool_use`, `max_tokens`).

Adapters live in `infrastructure/` and are the only code that imports an SDK. The factory imports them lazily, so the base install works without the extras and a missing extra yields an actionable `ConfigurationError`. Every adapter exposes pure `build_request` / `parse_response` / `map_error` functions, which is what the tests exercise (through the real SDKs over a mocked transport).

Opaque provider continuation data (OpenAI encrypted reasoning items, Anthropic thinking blocks) is stored as JSON in `Message.provider_state[<provider>]` and replayed only to the provider that produced it. It is sensitive, counts toward token estimates, and is kept with its message when context is trimmed or sessions are stored.

Ownership of reliability concerns:

| Concern | Owner |
| --- | --- |
| Retries and backoff | `AgentRuntime` only (SDK clients use `max_retries=0`) |
| Per-request timeout | Runtime (`asyncio.timeout`) and passed to the SDK as a request timeout |
| Error classification | The adapter (`map_error`); the runtime trusts `ProviderError.retryable` |
| Token budget | Runtime (estimate before, actual usage after) |
| Client lifecycle | Whoever created the provider (`close_provider`) |

Unknown failures are not retryable. Raw response bodies never enter errors.

## Sessions and context (Phase 3)

```
ConversationRunner.send(session, text)
  1. snapshot = store.get(session)                  (immutable, with a version)
  2. request  = [system prompt] + snapshot.messages + [user text]
  3. report   = runtime.execute(request)            (ContextManager trims per provider request)
  4. if succeeded: store.append(new messages, expected_version=snapshot.version)
        stale version -> ConversationPersistenceError (report attached), nothing overwritten
```

A turn is a user message plus everything up to the next user message. The context manager keeps leading system messages and the current turn, and drops older turns whole, oldest first, so tool calls and their results are never separated. If the mandatory part does not fit, execution ends with `CONTEXT_LIMIT` rather than sending a truncated or invalid request. No summarization is performed in this phase.

## Immutability

Domain models are frozen, and nested JSON-like fields (`ToolCall.arguments`, `ToolResult.output`, schemas, `ErrorInfo.details`, `ExecutionContext.metadata`, `Message.provider_state`, event attributes) are copied on construction into read-only mappings and tuples (`domain/frozen.py`). Callers cannot alter a validated message through an alias; serialization produces plain dicts and lists. Tool implementations receive their own validated input model, not the frozen mapping.

## Multi-agent orchestration (Phase 4)

```
AgentDefinition (trusted, immutable) ─▶ AgentRegistry ─▶ AgentExecutor ─▶ AgentRuntime (one per invocation)
                                                            │  tools: restricted_to(allowed_tools)
                                                            │  policy: allowlist = allowed_tools; approvals: trusted handler or deny
                                                            ▼
WorkflowDefinition ─▶ validate ─▶ WorkflowEngine ─▶ steps run as asyncio tasks ─▶ WorkflowResult
                                       │ WorkflowBudget: reserve ─▶ run with capped limits ─▶ release actual usage
                                       └ handoffs: untrusted data in the receiver's user message, with provenance
```

Responsibilities: the **registry** validates and freezes trusted configuration; the **executor** guarantees isolation (own context, own tools, own policy) and returns a typed result without transcript or provider state; the **engine** schedules, routes, enforces aggregate budgets and the deadline and cleans up; **tasks** and the **API** are outer layers and nothing below them imports them.

Concurrency model: one event loop, no threads. Budget bookkeeping is synchronous between awaits, so reservations need no locks; a waiter uses an event that is replaced on every release, so wake-ups cannot be lost. A reservation caps an invocation's limits (steps, provider requests, tool calls, tokens, time); on any exit path (success, failure, cancellation) it is replaced by the usage actually observed through the runtime's read-only `observer` hook.

Failure and cancellation: fail-fast. Cancelling `WorkflowEngine.run` cancels every step task and awaits them; a step that ignores cancellation and finishes anyway is still recorded and charged. Skipped steps (routing or join rules) are results, not failures.

## Task manager and API (Phase 4)

```
HTTP request ─▶ RequestContextMiddleware ─▶ BodyLimitMiddleware ─▶ FastAPI router ─▶ AppServices
 (request id,      (contains any exception,     (counts received      (auth dependency,   (registries, executor,
  route-template    logs one line)               bytes; 413)           typed models)       engine, sessions, leases, TaskManager)
  log line)
POST …/run ─▶ [session lease] ─▶ TaskManager.submit ─▶ 202 + task id ─▶ GET /tasks/{id} ─▶ public result model
```

- **Public models are separate from domain models.** `api/mapping.py` is the only place internal results become responses, which is what keeps transcripts, tool data, provider state and instructions out of the API.
- **Errors are sanitized at one boundary:** `ApiError` carries a fixed code and message; validation errors report locations and types only; unexpected exceptions become a fixed 500 inside the outermost middleware, so nothing escapes as a traceback body.
- **Leases and versions:** a lease rejects a second writer before it starts; versioned appends remain the safety net. A lease is released by the task manager's finish callback, which also runs when a still-queued task is cancelled or the manager shuts down.
- **Lifecycle:** services are created on startup and torn down on shutdown (tasks cancelled and awaited, providers closed); `/ready` reports 503 outside that window.
- **Token authentication** hashes both the supplied and expected tokens to fixed-length digests before `hmac.compare_digest`, so timing does not depend on token length or content.

## Provider reliability notes (Phase 4)

`Retry-After` is read only where official documentation describes it (Anthropic 429, OpenAI 429 rate limits and 503 overload) and only as seconds; it is a floor for the runtime's own backoff, bounded by `max_retry_after_seconds` and by the overall deadline. SDK clients keep `max_retries=0`. OpenAI's `reasoning.encrypted_content` is requested and replayed only when `reasoning_state="encrypted"`. Real-provider interoperability remains unverified: no live request was made.

## Phase 5 additions

- **Strict usage policy.** With `require_usage_reporting`, `AgentRuntime._accept` aborts with `USAGE_UNREPORTED` when a response lacks usage; workflows reserve and enforce the same policy across steps. Response size is checked first (`RESPONSE_TOO_LARGE`), then usage, then budgets.
- **Metrics** (`metrics/`): runtime, workflow engine, task manager and the API accept an optional `Metrics`; the default `NULL_METRICS` records nothing. See `docs/observability.md`.
- **API guards** (`api/guards.py`, `api/middleware.py`): `RequestContextMiddleware` (request id, headers, metrics) wraps `AdmissionMiddleware` (in-flight cap, per-peer rate limit, auth-failure lockout); identity is the ASGI peer address, never forwarded headers.
- **Evaluation** (`evaluation/`): typed datasets run against simulated providers through the real runtime, workflow engine and sessions; see `docs/evaluation.md`.
- Trust boundaries and residual risks are in `docs/threat-model.md`.

## Deployment shape (Phase 6)

One process serves everything: the API, the task manager, the session store and the metrics registry all
live in the same event loop and memory, so the service must not be scaled to several workers or replicas
(state would silently split). The container image packages exactly that process; see
[docker.md](docker.md) and [adr/0009](adr/0009-secure-container-runtime.md). Decisions behind the design are
recorded in [adr/](adr/README.md); HTTP behavior is specified in [api.md](api.md).
