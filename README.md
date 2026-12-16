# ai-agent-engineering

A production-minded reference project for building AI agents in Python: typed domain models, an asynchronous runtime with tool calling, execution policies and budgets, provider adapters for OpenAI and Anthropic (optional), bounded session memory, deterministic context management, and automated tests. It is an independent engineering demonstration, not a commercial product.

**Status: Phase 3 (real provider adapters, session memory, context management, reliability).** The base installation and every test and demonstration run offline, with no API keys, network access or paid services. The OpenAI and Anthropic adapters are optional extras that are tested against their real SDKs over a **mocked** HTTP transport; they have not been exercised against the live services (see [Verification](#verification)).

## Technology stack

| Concern | Choice |
| --- | --- |
| Language | Python 3.12+ |
| Models and validation | Pydantic 2 |
| Configuration | Pydantic Settings |
| Concurrency | `asyncio` |
| Provider SDKs (optional extras) | `openai` (Responses API), `anthropic` (Messages API) |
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

## Architecture

```
domain  <──  exceptions  <──  llm, tools, agents, tracing, context  <──  runtime, memory  <──  infrastructure / examples
   ▲                                                                         ▲
   └───────────────────────────── config ────────────────────────────────────┘
```

- `domain` has no project dependencies and holds all data models.
- `llm`, `tools`, `agents`, `tracing`, `context` define contracts and pure logic (context trimming needs no provider).
- `runtime` orchestrates a run; `memory` stores and replays conversations on top of it.
- `infrastructure` holds adapters: fake/echo providers, the OpenAI and Anthropic adapters, and the provider factory. Adapters are the only modules that import an SDK, and they are imported lazily.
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

Raw provider response bodies are never copied into errors; only the status code and a short, pattern-checked provider code are kept.

### Cancellation

Cancellation is cooperative: `CancelledError` is recorded and re-raised, which cannot stop blocking or cancellation-resistant code inside a provider or tool.

## Directory structure

```
src/ai_agent_engineering/
├── domain/           # models, enums, immutable containers (frozen.py), report
├── context/          # conversation structure rules, token estimation, ContextManager
├── memory/           # SessionStore protocol, InMemorySessionStore, ConversationRunner
├── agents/           # Agent protocol
├── llm/              # LLMProvider protocol, request/response, provider configs
├── tools/            # Tool base class, ToolRegistry, builtin/ demonstration tools
├── runtime/          # AgentRuntime, ToolExecutor, ToolPolicy, budget, state, retry, tracer
├── tracing/          # execution events and sinks
├── infrastructure/   # fake/echo providers, OpenAI + Anthropic adapters, provider factory
├── config.py         # Settings and load_settings
└── exceptions.py     # typed exceptions
examples/             # offline_demo.py, session_memory_demo.py, live_provider.py (opt-in)
docs/                 # architecture notes
tests/unit/           # deterministic unit tests
tests/integration/    # offline workflows, incl. real SDKs over mocked HTTP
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
uv build               # sdist and wheel into dist/
```

**What the provider tests are, and are not.** The adapter tests drive the *real* `openai` and `anthropic` SDKs over a mocked HTTP transport (`httpx2.MockTransport`). They assert the exact serialized request bodies and parse representative response and error payloads, so request construction, SDK parsing and error classification are exercised. They are **not** real interoperability tests: no request has ever been sent to OpenAI or Anthropic from this repository, the fixture payloads are written from the SDK types and documentation, and live behavior (new response item types, model-specific parameter limits, `include=reasoning.encrypted_content` on non-reasoning models) is unverified. Treat the adapters as untested against the live services until you run `examples/live_provider.py` with your own credentials.

Without the extras installed, the SDK-dependent tests are skipped (`importorskip`) and the rest of the suite passes; coverage of the adapters then does not count.

## Privacy considerations

- **Traces are content-free:** identifiers, counters and error codes only. No prompts, histories, tool arguments or results, exception text or credentials.
- **Sensitive by design:** session history, `ExecutionReport` (transcript, tool results), `Message.provider_state` (may hold encrypted reasoning or signatures) and approval requests (include tool arguments) can contain private data. Handle them accordingly.
- **No disk persistence:** sessions live only in process memory. Deletion and expiry remove the store's record, but Python does not guarantee when memory is wiped, and copies already given to callers (snapshots, reports, provider SDK buffers) are outside the store's control.
- **Provider side:** anything sent to a live provider leaves your process and is subject to that provider's data policies. `store=False` is requested from OpenAI; consult each provider's retention terms.
- **Session isolation** is by id lookup within one process, not a security boundary.

## Security assumptions and limitations

- **Registered tools are trusted application code.** The policy layer decides whether a model-requested call may reach a tool; it is **not an operating-system sandbox** and does not restrict what a tool does once invoked.
- **Cancellation and timeouts are cooperative** and cannot forcibly stop blocking or cancellation-resistant code.
- **Plain tool exceptions are masked.** Only `PublicToolError` text reaches the model; its author must guarantee it is safe. Use `ToolModel` for tool input models so unknown arguments are rejected.
- The approval handler receives the call's arguments so a trusted approver can decide; do not log them there if they may be sensitive.
- **Estimated tokens are approximate**, and usage-less providers cannot be bounded by the token budget.

## Current limitations

- Live provider adapters are untested against the real services (see Verification); OpenAI/Anthropic features beyond text and function tools (streaming, images, hosted tools, caching controls, thinking configuration) are not supported.
- Sessions are in-memory and single-process; there is no persistence, sharing between processes, or summarization of dropped context.
- The runtime is sequential and single-agent; there is no concurrent tool execution.
- No Retry-After handling; backoff is fixed exponential without jitter.
- No HTTP API, containerization or CI.

## Upgrade notes (Phase 2 to Phase 3)

Intentional behavior changes:

- `ProviderError` is **no longer retryable by default**; the transient subclasses are. Code that raised a bare `ProviderError` expecting retries must use `ProviderUnavailableError`, `ProviderRateLimitError`, etc., or pass `retryable=True`.
- A plain `ToolExecutionError`'s message is no longer shown to the model or callers; raise `PublicToolError` for safe messages. The built-in tools do.
- A response whose usage exceeds the token budget now ends as `LIMIT_EXCEEDED` instead of being delivered; the token budget also gates requests up front.
- Nested data in domain models (tool arguments, results, schemas, details, metadata) is deeply immutable: read-only mappings and tuples instead of `dict`/`list`. Serialization still produces plain JSON types.
- `ProviderAuthenticationError`/`ProviderInvalidRequestError` now have their own error codes; `LLMResponse` must contain an assistant message (unchanged) and gains `usage_reported` and `stop_reason`; `LLMRequest` gains `max_output_tokens`.
- `AGENT_LLM_PROVIDER` now also accepts `openai` and `anthropic`.

## Roadmap

Implemented: Phases 1 to 3.

Planned, not implemented:

4. Live interoperability verification of the adapters with authorized credentials; streaming; structured logging; Retry-After handling.
5. Persistent and shared memory backends, retrieval.
6. Multi-agent orchestration.
7. HTTP API, containerization, and CI.

Copyright © 2026 Ioann Serediuk.
