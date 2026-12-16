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

`AgentRuntime` creates a fresh `ExecutionState`, `ExecutionBudget` and `ExecutionTracer` for every `execute()` call, so concurrent executions share only the injected (stateless) provider, registry and policy.

## Lifecycle

```
PENDING ──start──▶ RUNNING ──┬─▶ SUCCEEDED       (termination: final_response)
   │                         ├─▶ FAILED          (provider_failure | invalid_provider_response | internal_error)
   │                         ├─▶ TIMED_OUT       (deadline_exceeded)
   │                         ├─▶ LIMIT_EXCEEDED  (step_limit | provider_request_limit | tool_call_limit | token_limit)
   │                         ├─▶ POLICY_DENIED   (policy_denied)
   │                         └─▶ CANCELLED       (cancelled)
   └──────────────────────────▶ CANCELLED
```

Terminal states are final. The status is derived from the `TerminationReason` (`reason.status`), so status and reason cannot disagree, and `ExecutionReport` validates that its response agrees too. `SUCCEEDED` is the "completed" state.

## One step

```
check deadline, step budget
  └─▶ provider request  (check request + token budget; timeout = min(provider_timeout, time left))
        ├─ retryable failure and retries left ─▶ backoff ─▶ provider request again (same budget)
        └─ response ─▶ record usage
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
| Invocation | tool error / unexpected exception | sanitized error result returned to the model |
| Invocation | tool timeout | error result returned to the model |
| Invocation | overall deadline reached | **execution ends** with `TIMED_OUT` |
| Output validation | wrong type / schema / too large | error result returned to the model |

Recoverable failures still consume the step and tool-call budgets, so a model cannot loop on failing calls. A policy denial ends the execution because a model that requests something forbidden should not get to probe the policy further.

## Trust boundaries

- **Model output is untrusted.** Tool names and arguments are validated; approval is never read from them.
- **Tool results are untrusted data.** They are returned to the model as tool messages and never influence policy.
- **Approvals come only from the `ApprovalHandler`** supplied by the application that constructs the runtime.
- **Registered tools are trusted application code.** The policy layer decides whether a call may reach a tool; it does not confine what the tool does. It is not an operating-system sandbox.
