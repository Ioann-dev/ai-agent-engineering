# 0001. Provider-independent agent runtime

## Context
LLM vendors differ in message formats, tool-call shapes, usage reporting and errors, and they change
quickly. Agent control flow (step loop, limits, tool policy, retries) should not depend on any of them.

## Decision
`AgentRuntime` talks only to the `LLMProvider` protocol with vendor-neutral, frozen Pydantic models
(`LLMRequest`, `LLMResponse`, `Message`, `ToolCall`, `TokenUsage`). Adapters translate to and from
vendor SDK types and normalize errors into a small typed hierarchy. The runtime owns the lifecycle
state machine, budgets, retries, policy enforcement and the final `ExecutionReport`.

## Alternatives considered
- Build on one vendor SDK's agent loop: less code, but lock-in and policy enforcement inside vendor code.
- A generic multi-provider library (for example a routing proxy): hides the differences this project
  wants to make explicit and testable.

## Consequences
The same runtime, evaluation and API run unchanged on a scripted provider, OpenAI or Anthropic.
Provider-specific features (streaming, hosted tools, images) are not exposed unless added to the
protocol. Opaque `provider_state` is carried back only to the provider that produced it.

## Remaining limitations
A lowest-common-denominator protocol can lag behind vendor features. The adapters are verified only
over mocked HTTP; real interoperability is unverified.
