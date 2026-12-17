# 0008. Offline, deterministic evaluation methodology

## Context
LLM evaluation is usually statistical and model-judged, which is expensive, non-reproducible and
unsuitable as a CI gate. The runtime's *mechanisms* (limits, policy, routing, retries, isolation) can be
checked exactly.

## Decision
`ai_agent_engineering.evaluation` runs typed, frozen datasets against simulated providers through the real
runtime, workflow engine and session layer, and scores them with exact deterministic criteria. No model
judges any result. Reports are byte-reproducible (no timestamps or durations) and carry the dataset
hash. Negative-control tests show that wrong expectations and broken wiring turn the report red. The
suite includes expected-failure scenarios (a denied tool, an exhausted limit) that pass when the runtime
refuses correctly.

## Alternatives considered
- LLM-as-judge or live-model benchmarks: measure model quality, but at cost and with noise; needs
  explicit authorization.
- Unit tests only: do not give a per-dimension, reportable view of behavior.

## Consequences
A fast, free, reproducible regression gate with a readable report (50/50 cases, 147/147 checks recorded).

## Remaining limitations
It evaluates runtime behavior, not language-model intelligence or safety, and a pass is not evidence of
production readiness. The dataset is small and hand-written; real-model evaluation would need a separate,
authorized harness with statistics.
