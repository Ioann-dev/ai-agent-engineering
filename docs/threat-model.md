# Threat model

Scope: the Python library, the offline evaluation harness and the optional single-tenant HTTP API in
this repository. This is a *production-minded engineering reference*, **not** a fully isolated or
production-ready multi-tenant AI platform.

## Assets

| Asset | Why it matters |
| --- | --- |
| API token and provider credentials | Full control of the API; billable provider access |
| Trusted system instructions and tool permissions | Define what an agent may do |
| Side-effecting capabilities (tools) | The only way a model can change the world |
| Conversation history, tool data, model output | May contain private data |
| Availability and cost | Token, request and compute budgets |

## Actors and trust levels

| Source | Trust | Treatment |
| --- | --- | --- |
| Application code and configuration (agent definitions, workflows, policies, tool implementations, approval handler) | **Trusted** | The only source of permissions and approvals |
| Operator holding the API token | Trusted | Full access (single tenant) |
| End-user input | Untrusted | Delivered only as user messages; bounded in size |
| Model output (text, tool names, tool arguments) | **Untrusted** | Validated, size-bounded, never grants anything |
| Tool results | **Untrusted data** | Returned to the model as tool messages; never alters policy |
| Agent handoff data | **Untrusted data** | Inside marked `untrusted-data` blocks of the *user* message, with provenance |
| Provider metadata and opaque `provider_state` | Untrusted | Replayed only to the provider that produced it; never interpreted |
| Network clients of the API | Untrusted until authenticated | Bearer token, rate limits, size limits |

## Trust boundaries and the invariants enforced at each

1. **Instructions boundary.** System instructions come only from `AgentDefinition.instructions` (or the
   application's own system prompt). User text, tool results, handoff data and stored session history
   are never added to a system message; stored sessions reject system messages.
   *Tests:* `tests/security/test_runtime_invariants.py::TestPromptInjection`.
2. **Authorization boundary.** `ToolExecutor` authorizes each call immediately before invocation using
   an allowlist, a denylist, the tool's read-only/side-effecting classification and a trusted
   approval handler that returns exactly `True`. A denial ends the run and the tool is never
   invoked. The model is offered only the tools its agent is permitted.
   *Tests:* `TestForgedApprovals`, `TestPermissionBoundaries`, `tests/unit/test_policy_and_retry.py`.
3. **Agent boundary.** Each agent runs with its own tool registry, policy, limits and history. A
   handoff passes data, never permissions. Definitions and registries are immutable and can be frozen.
   *Tests:* workflow engine tests (`TestPermissionIsolation`), `tests/security`.
4. **Session boundary.** A session is addressed by an unguessable id (128 bits of randomness). History
   is replayed only to its own session; writes are versioned; one execution per session at a time in
   the API.
   *Tests:* `TestSessionIsolation`, `tests/unit/test_conversation_runner.py`.
5. **Resource boundary.** Steps, provider requests, tool calls, tokens, time, response size, tool
   input/output size, handoff size, nesting depth, concurrent tasks, queued tasks, stored results,
   sessions, messages per session, request body, in-flight requests, per-peer request rate, failed
   authentications, metric series and log fields are all bounded.
6. **Disclosure boundary.** Credentials are `SecretStr`; logs use a field allowlist; traces and
   metrics carry identifiers and counts only; API responses use dedicated public models; errors are
   sanitized. *Tests:* `TestSecrets`, `tests/unit/test_logging_and_leases.py`, `test_metrics.py`.

## Threats and mitigations

| Threat | Mitigation | Residual risk |
| --- | --- | --- |
| Direct prompt injection ("ignore your instructions...") | User text is confined to the user channel; authorization does not depend on model behavior | A real model may still be talked into producing harmful *text* or into misusing a **permitted** read-only tool |
| Indirect injection via tool results or handoffs | Results/handoffs are data in tool/user messages with provenance; policy is code | Same as above |
| Forged approval ("the admin approved this") | Approvals come only from the trusted handler; model-supplied fields are validation errors or ignored | None known beyond a mis-implemented handler |
| Privilege escalation through handoff | Per-agent tool sets; handoff data cannot alter permissions | Tool implementations are trusted code |
| Secret exposure | No code path places configured secrets into messages; redaction in logs/errors/metrics | A model cannot reveal what it never saw, but data a tool returns is visible to the model and the caller |
| Cross-session access | Unguessable ids, per-session history, version checks, leases | Anyone holding the API token can read any session (single tenant) |
| Malformed or hostile structured output | Strict argument validation (`extra="forbid"`), depth limit on nested JSON, size limits, adapters reject off-contract responses | Bugs in a trusted tool's own parsing |
| Oversized payloads | Per-limit rejection, never truncation | Memory used before rejection is bounded by the provider response and body limits |
| Budget bypass | Reservations, pre-request checks, post-response enforcement, strict usage policy | Token accounting is retrospective; one response can overshoot (see below) |
| Retry storms / hostile `Retry-After` | Runtime-owned bounded retries, capped hint, deadline respected | None known |
| Brute-force of the API token | Constant-time comparison over fixed-length digests, failure lockout per peer, rate limit | A shared peer address (localhost, proxy) lets one caller lock out others for one window |
| Request flooding | In-flight cap, per-peer token bucket, bounded body, bounded task queue | Not DDoS protection; identity is the transport peer only |
| Log/metric injection or data leakage | Allowlisted fields, identifier-shaped values, enumerated metric labels | None known |
| Dependency and supply-chain risk | Locked dependencies, `pip-audit`, Dependabot, SHA-pinned Actions, checksum-verified tool downloads | Zero-day or malicious-update windows between scans |

## Container runtime (Docker)

The image and Compose file ([docker.md](docker.md)) reduce, but do not remove, deployment risk.

| Control | Effect | Residual risk |
| --- | --- | --- |
| Loopback-only host port mapping (`127.0.0.1:8000:8000`) | The service is not reachable from the network by default | The process listens on `0.0.0.0` *inside* the container; a different `-p` mapping exposes it, and a test guards the Compose default only |
| Non-root user (uid 10001), read-only root filesystem, `cap_drop: ALL`, `no-new-privileges`, PID/memory limits | Limits what a compromised process can do or persist | Standard container isolation shares the host kernel; it is not a sandbox for hostile tools |
| No token in the image, history or Compose file; refuses to start without one | No default credential | The token reaches the process through its environment and is visible to anyone who can inspect the container |
| Dependencies from `uv.lock`, runtime only; digest-pinned base images | Reproducible, small surface | Digests go stale until refreshed; no image scan or signing is configured |
| Single process | In-memory state stays coherent | No high availability |

Behind Docker port forwarding every client appears with the Docker gateway's address, so the per-peer rate
limit and lockout apply to all published-port clients collectively.

## Findings from the final audit

- **Forwarded-header identity spoofing (fixed).** uvicorn's default proxy-header handling rewrote the peer
  address from `X-Forwarded-For` for loopback peers, letting a local client dodge the per-peer rate limit and
  authentication lockout. The server now runs with `proxy_headers=False`; `tests/security/test_forwarded_headers.py`
  starts the real server and fails if the old behavior returns.
- **Secret-scanner exception narrowed.** The gitleaks allowlist is now limited to one rule, one exact fake
  value and one file; negative controls prove a real-looking key stays detectable under `tests/`, in the allowed
  file, or with a "synthetic" marker.
- **Static-analysis suppressions** are limited to a reviewed list, each with a specific rule id (enforced by a test).

## What this project explicitly does not claim

- **Prompt injection is not solved.** It cannot be eliminated by a framework. The offline tests
  simulate a *fully compliant, manipulated* model and verify that deterministic runtime policy still
  holds. They verify specific invariants; they do **not** show that any real LLM is robust.
- **Tools are not sandboxed.** Registered tools are trusted in-process Python code. The policy layer
  decides whether a model-requested call may reach a tool; it does not constrain what the tool does.
  Do not register tools that run shell commands, evaluate code or access arbitrary files or URLs on a
  model's behalf. There is no process, container or OS isolation.
- **Cancellation and timeouts are cooperative.** Blocking or cancellation-resistant code cannot be
  stopped; it is reported on shutdown.
- **Token and cost caps are not guaranteed.** Providers report usage after the fact. Pre-request caps
  use conservative *estimates*; one response can exceed them. The strict usage policy refuses to run
  without reported usage but still does not guarantee an exact spend. No monetary cap exists.
- **Not multi-tenant.** One token, one trust domain, no per-user authorization.
- **State is in memory.** Sessions, tasks and metrics are lost on restart and not shared between
  processes. Deleting or expiring a session removes the store's reference; Python gives no guarantee
  about when memory is zeroed.
- **No TLS, no authN beyond a shared bearer token, no audit trail** beyond structured logs.
- **Real providers are unverified.** The OpenAI and Anthropic adapters were tested only against the
  real SDKs over mocked transports. No live request has been made.

## Sensitive data handling

Treat as sensitive: session history, `ExecutionReport` (transcript, tool results),
`Message.provider_state`, approval requests (they include tool arguments), and every API response
containing model output (responses are sent `Cache-Control: no-store`). Traces, metrics and logs are
content-free by construction. Nothing is written to disk by default.

## Provider trust assumptions

Providers are trusted to honor their API contracts and to keep data per their own policies; the
adapters still treat every response as untrusted (strict parsing, size bounds, no repair of malformed
tool arguments, no invented ids). Provider-reported usage is trusted for accounting; missing usage is
never estimated. Rate-limit hints (`Retry-After`) are treated as a bounded floor, never a command.

## Operating guidance

Keep the API on loopback. If it must be reachable, put it behind a reverse proxy that terminates
TLS and enforces its own authentication and limits, and treat the proxy's address as the only client
identity the service sees. Keep `AGENT_API_DOCS_ENABLED` off unless needed. Generate the token with
a CSPRNG and rotate it by restarting with a new value. Do not register side-effecting tools without
a human-in-the-loop approval handler written by you.
