# ai-agent-engineering

A production-minded reference project for building AI agents in Python: typed domain models, asynchronous provider interfaces, a validated tool registry, strict configuration, and automated tests. It is an independent engineering demonstration, not a commercial product.

**Status: Phase 2 (agent runtime, tool calling, policies and reliability).** Everything under "Implemented" runs offline, with no API keys, network access, or paid services.

## Technology stack

| Concern | Choice |
| --- | --- |
| Language | Python 3.12+ |
| Models and validation | Pydantic 2 |
| Configuration | Pydantic Settings |
| Concurrency | `asyncio` |
| Tests | pytest, pytest-asyncio, pytest-cov (90% minimum coverage) |
| Lint and format | Ruff |
| Type checking | mypy (strict, with the Pydantic plugin) |
| Packaging | uv, `pyproject.toml`, `uv.lock`, Hatchling build backend |

## Implemented

Phase 1 foundation:

- Immutable, strictly validated domain models (messages, requests, responses, tools, usage, limits, structured errors).
- Asynchronous `LLMProvider` protocol and a deterministic, scripted `FakeLLMProvider` (text, structured tool calls, simulated failures and timeouts).
- `Tool` base class with typed input/output and a `ToolRegistry` with unique names, lookup, schema export and read-only vs. side-effecting classification.
- Environment configuration (`AGENT_` prefix) with safe defaults. Configuration errors name variables but never echo values.

Phase 2 runtime:

- `AgentRuntime`: asynchronous, provider-independent execution loop returning a structured `ExecutionReport` (status, termination reason, usage, statistics, transcript).
- Execution lifecycle with validated state transitions and a unique execution id per run; concurrent executions share no mutable state.
- `ToolExecutor`: sequential tool calls in model order with argument/result validation, input/output size bounds, per-tool timeouts and sanitized errors; duplicate tool-call ids are rejected.
- `ToolPolicy`: allowlist, denylist, deny-by-default for side effects, and a trusted `ApprovalHandler`; enforced immediately before invocation.
- Budgets: steps, provider requests, attempted tool calls (rejected calls included), cumulative reported tokens, provider and tool timeouts, overall monotonic deadline.
- Bounded retries with exponential backoff and an injectable `sleep`, for explicitly retryable provider errors only.
- Structured trace events with a pluggable sink and a bounded in-memory sink; traces carry identifiers, counters and error codes only.
- Four deterministic, read-only demonstration tools: `calculator`, `text_stats`, `unit_converter`, `reference_lookup`.
- An offline demonstration script (simulated model responses).

## Architecture

```
domain  <──  exceptions  <──  llm, tools, agents, tracing  <──  runtime  <──  infrastructure / examples
   ▲                                                              ▲
   └──────────────────────── config ──────────────────────────────┘
```

- `domain` has no project dependencies and holds all data models, including `ExecutionReport`.
- `llm`, `tools`, `agents` and `tracing` define contracts (protocols, base classes, events).
- `runtime` orchestrates them: `AgentRuntime` (loop), `ToolExecutor` (tool pipeline), `ToolPolicy` (permissions), `ExecutionBudget` (limits), `ExecutionState` (lifecycle).
- `infrastructure` holds concrete adapters; today that is the fake provider.
- Dependencies point inward; there are no import cycles and no global mutable state. All collaborators (provider, registry, policy, sink, clock, sleep) are injected.

See [docs/architecture.md](docs/architecture.md) for component responsibilities and failure handling.

### Execution lifecycle

```
PENDING ──▶ RUNNING ──┬─▶ SUCCEEDED       final response produced
                      ├─▶ FAILED          provider failure / invalid provider response / internal error
                      ├─▶ TIMED_OUT       overall deadline exceeded
                      ├─▶ LIMIT_EXCEEDED  step, provider-request, tool-call or token budget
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

`ExecutionLimits` (per request, defaults in parentheses; configurable via `AGENT_*` variables):

| Limit | Meaning |
| --- | --- |
| `max_steps` (10) | Model round trips |
| `max_provider_requests` (20) | Provider attempts, retries included |
| `max_provider_retries` (2) | Retries per provider request |
| `max_tool_calls` (20) | Attempted tool calls, rejected ones included |
| `max_total_tokens` (100000) | Cumulative provider-reported tokens |
| `provider_timeout_seconds` (30) | Per provider attempt |
| `tool_timeout_seconds` (10) | Per tool call |
| `timeout_seconds` (30) | Overall deadline (monotonic clock) |
| `max_tool_input_bytes` / `max_tool_output_bytes` | Serialized JSON size of tool arguments / results |

Budgets are checked before additional work starts and are never reset by retries. Per-attempt timeouts are capped by the time left before the overall deadline.

**Token accounting is retrospective.** Providers report usage only after a response, so the token cap is checked before further provider requests or tool calls. A single response can overshoot it, and a final answer that crosses the cap is still returned. A hard pre-invocation cap needs provider support.

Retries apply only to provider errors flagged `retryable` (for example timeouts and transient failures). Authentication errors, invalid requests, validation errors, permission denials and cancellation are never retried, and tools are never retried because that could repeat a side effect. Backoff is exponential without jitter (deterministic) and capped; it stops early if it would outlast the deadline.

## Directory structure

```
src/ai_agent_engineering/
├── domain/           # enums, messages, tools, usage/limits, errors, execution models, report
├── agents/           # Agent protocol
├── llm/              # LLMProvider protocol, LLMRequest, LLMResponse
├── tools/            # Tool base class, ToolRegistry
│   └── builtin/      # calculator, text_stats, unit_converter, reference_lookup
├── runtime/          # AgentRuntime, ToolExecutor, ToolPolicy, budget, state, retry, tracer
├── tracing/          # execution events and sinks
├── infrastructure/   # FakeLLMProvider
├── config.py         # Settings and load_settings
└── exceptions.py     # typed exceptions
examples/             # offline_demo.py
docs/                 # architecture notes
tests/unit/           # deterministic unit tests
tests/integration/    # offline end-to-end workflows
```

## Installation

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                 # creates .venv with Python 3.12 and installs locked dependencies
cp .env.example .env    # optional; all settings have defaults
```

Configuration variables (see `.env.example`): `AGENT_ENVIRONMENT`, `AGENT_LOG_LEVEL`, `AGENT_LLM_PROVIDER`, `AGENT_MAX_STEPS`, `AGENT_MAX_TOOL_CALLS`, `AGENT_REQUEST_TIMEOUT_SECONDS` (overall deadline), `AGENT_MAX_PROVIDER_REQUESTS`, `AGENT_MAX_PROVIDER_RETRIES`, `AGENT_MAX_TOTAL_TOKENS`, `AGENT_PROVIDER_TIMEOUT_SECONDS`, `AGENT_TOOL_TIMEOUT_SECONDS`.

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

## Offline demonstration

```bash
uv run python examples/offline_demo.py
```

The script runs two scenarios with the deterministic fake provider (its responses are **simulated**, not real LLM inference): a tool call to the built-in calculator that ends in a final answer, and a side-effecting tool that is denied by default and never invoked. It prints the transcript, token usage, statistics and the trace event sequence. No network, API key or external service is used.

## Verification

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest          # unit + integration tests; coverage fails below 90%
uv run python examples/offline_demo.py
uv build               # sdist and wheel into dist/
```

## Security assumptions and limitations

- **Registered tools are trusted application code.** The policy layer decides whether a model-requested call may reach a tool; it is **not an operating-system sandbox** and does not restrict what a tool does once invoked. Do not register tools that execute shell commands, evaluate code, or access arbitrary files or URLs on a model's behalf.
- **Cancellation and timeouts are cooperative.** They cancel the awaiting task, which works for well-behaved async code. They cannot forcibly stop blocking synchronous calls or code that suppresses `CancelledError`; such code can delay shutdown beyond a timeout.
- **Token limits are retrospective** (see above).
- **Traces and errors are content-free**: no prompts, tool arguments, tool results, exception text or credentials. The `ExecutionReport` returned to the caller does contain the transcript and tool results, so handle it as sensitive application data.
- **Tool-supplied error text** from `ToolExecutionError` is passed to the model (truncated); tools must only raise it with safe messages. All other tool exceptions are masked.
- The approval handler receives the call's arguments so a trusted approver can decide; do not log them there if they may be sensitive.
- Tool arguments are validated with `extra="forbid"` in the built-in tools. Use `ToolModel` for your own tool models to get the same behavior; plain `BaseModel` silently ignores unknown fields.

## Current limitations

- Only the fake provider exists: no real LLM integration, streaming, or provider-specific error mapping.
- The runtime is sequential and single-agent; there is no concurrent tool execution.
- No persistent memory, retrieval, or multi-agent orchestration.
- Built-in tools are demonstrations only. Custom tools are the caller's responsibility.
- The in-memory event sink is for tests and demos; there is no logging backend or metrics export.
- No HTTP API, containerization, or CI.

## Roadmap

Implemented: Phases 1 and 2 (above).

Planned, not implemented:

3. Real LLM provider adapters with error mapping to the retryable/non-retryable provider errors, and structured logging.
4. Persistent memory and retrieval.
5. Multi-agent orchestration.
6. HTTP API, containerization, and CI.

Copyright © 2026 Ioann Serediuk.
