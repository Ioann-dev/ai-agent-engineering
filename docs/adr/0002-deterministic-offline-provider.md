# 0002. Deterministic offline provider as the default

## Context
Agent code that needs a paid, non-deterministic API to run cannot be tested, evaluated or demonstrated
reproducibly, and an unconfigured system should never spend money or send data out.

## Decision
`AGENT_LLM_PROVIDER` defaults to `fake`: scripted and rule-based providers (`infrastructure/`, `demo/`)
that return fixed, rule-derived responses with zero latency. Live providers require an explicit
setting, an installed optional extra, an API key and a model id. Tests, CI, evaluation, benchmarks and
the container run offline.

## Alternatives considered
- Record/replay of real responses: needs real calls to create fixtures and drifts from vendor behavior.
- Mocking at the HTTP layer only: still useful (and used for the adapters) but does not exercise the
  runtime independent of any vendor.

## Consequences
Everything above the provider is deterministic and testable; the container runs with no network.
Simulated answers say nothing about LLM quality, and benchmark latencies exclude real model latency.

## Remaining limitations
The simulation encodes the author's idea of provider behavior. Differences are found only by an
explicitly authorized live test, which has not been performed.
