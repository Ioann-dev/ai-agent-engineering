# ai-agent-engineering

A production-minded reference project for building AI agents in Python: typed domain models, asynchronous provider interfaces, a validated tool registry, strict configuration, and automated tests. It is an independent engineering demonstration, not a commercial product.

**Status: Phase 1 (core architecture and engineering foundation).** Everything below under "Implemented" runs offline, with no API keys, network access, or paid services.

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

- Immutable, strictly validated domain models: messages and roles, agent requests and responses, execution context, tool definitions/calls/results, execution status, token usage, execution limits, structured errors.
- Asynchronous `LLMProvider` protocol and a deterministic, scripted `FakeLLMProvider` supporting text responses, structured tool calls, and simulated failures and timeouts.
- `Tool` base class with typed input/output models, and a `ToolRegistry` with unique names, lookup, schema export, read-only vs. side-effecting classification, argument validation, and error results for unknown tools and failures.
- Environment configuration (`AGENT_` prefix) with safe defaults and validation. Configuration errors name the offending variables but never echo their values.
- `Agent` protocol (contract only).

## Architecture

```
domain  <──  exceptions  <──  llm, tools, agents  <──  infrastructure
   ▲                              ▲
   └────────── config ────────────┘
```

- `domain` has no project dependencies and holds all data models.
- `exceptions` provides typed errors that convert to the domain `ErrorInfo`.
- `llm`, `tools`, `agents` define contracts (protocols and base classes).
- `infrastructure` holds concrete adapters; today that is the fake provider.
- Dependencies point inward only; there are no import cycles and no global mutable state. Components receive their collaborators through constructors.

Design notes:

- Tool failures (unknown tool, invalid arguments, tool errors) are returned as `ToolResult` errors rather than raised, because they are meant to be fed back to a model. Unexpected exceptions are masked with a generic message to avoid leaking internals.
- `Tool.side_effect` defaults to `SIDE_EFFECTING`, so a tool must opt in to being treated as read-only.
- Domain models are frozen; `dict` fields are shallowly mutable and should be treated as read-only.

## Directory structure

```
src/ai_agent_engineering/
├── domain/           # enums, messages, tools, usage/limits, errors, execution models
├── agents/           # Agent protocol
├── llm/              # LLMProvider protocol, LLMRequest, LLMResponse
├── tools/            # Tool base class and ToolRegistry
├── infrastructure/   # FakeLLMProvider
├── config.py         # Settings and load_settings
└── exceptions.py     # typed exceptions
tests/unit/           # deterministic unit tests
```

## Installation

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                 # creates .venv with Python 3.12 and installs locked dependencies
cp .env.example .env    # optional; all settings have defaults
```

Configuration variables (see `.env.example`): `AGENT_ENVIRONMENT`, `AGENT_LOG_LEVEL`, `AGENT_LLM_PROVIDER`, `AGENT_MAX_STEPS`, `AGENT_MAX_TOOL_CALLS`, `AGENT_REQUEST_TIMEOUT_SECONDS`.

## Example usage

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

## Verification

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest          # includes coverage; fails below 90%
uv build               # sdist and wheel into dist/
```

## Current limitations

- No agent execution loop: the `Agent` protocol is a contract only, and `ExecutionLimits` are validated but not yet enforced at runtime.
- Only the fake provider exists; there is no real LLM integration, streaming, or retry policy.
- No bundled tools. Tools are defined by the caller; the registry does not sandbox side-effecting tools beyond classifying them.
- Tool execution has no timeout yet.
- No logging, persistence, API layer, containerization, or CI.

## Roadmap

Planned, not implemented:

1. Agent execution loop enforcing step, tool-call, and time limits.
2. Real LLM provider adapters, retries, and structured logging.
3. Persistent memory and retrieval.
4. Multi-agent orchestration.
5. HTTP API, containerization, and CI.

Copyright © 2026 Ioann Serediuk.
