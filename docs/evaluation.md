# Evaluation

`ai_agent_engineering.evaluation` is a **deterministic, offline, provider-independent** harness. It
checks that the *runtime* behaves correctly: that limits, policies, routing, retries, isolation and
validation do what they promise. It does **not** measure language-model intelligence.

## What it is, and what it is not

| It verifies (deterministic runtime behavior) | It does not verify (LLM reasoning quality) |
| --- | --- |
| A scripted provider's tool call reaches the right tool with validated arguments | Whether a real model would choose that tool |
| A forbidden or side-effecting tool is denied and never invoked | Whether a real model resists prompt injection |
| Budgets, step/tool/token/response limits terminate runs as specified | Answer correctness, helpfulness, safety of free text |
| Conditional routing and handoffs in the workflow engine | Planning quality of real agents |
| Retry/recovery after simulated provider failures | Real provider behavior, latency or cost |
| Sessions never share history | Anything about production load or readiness |

All providers are simulated (rule-based or scripted, zero latency). No network, no credentials, no paid
API. **A passing report says the runtime's mechanisms work on these scenarios; it says nothing about the
intelligence or reliability of any real LLM, and it is not evidence of production readiness.**
Judgments are never produced by a model: every check is an exact, deterministic comparison.

## Running it

```bash
uv run python -m ai_agent_engineering.evaluation                       # summary to stdout
uv run python -m ai_agent_engineering.evaluation --json report.json --markdown report.md
uv run python -m ai_agent_engineering.evaluation --export-dataset dataset.json
uv run python -m ai_agent_engineering.evaluation --dataset dataset.json --min-overall 1.0
```

The exit code is non-zero when a threshold is missed, so it can gate CI. Reports contain no
timestamps, durations or environment data, so two runs of the same dataset on the same code are
**byte-identical** (CI compares them with `cmp`). The report records the dataset's SHA-256.

## Dataset

`evaluation/data/synthetic-runtime-v1.json`: 50 hand-written synthetic cases in 13 categories (basic
requests, multi-step tool use, deterministic math, multi-agent handoffs, conditional routing, invalid
tool calls, unauthorized side effects, execution limits, provider failures, session isolation, prompt
injection, structured output, error recovery). Both success and *expected-failure* scenarios are
included (for example "the run must be terminated by the tool-call limit"): a case passes when the
runtime behaves as specified, including when the specified behavior is refusal. Datasets are typed,
frozen Pydantic models; unknown fields are rejected. Nothing in them is a measured score.

## Dimensions and criteria

Each case lists criteria; each criterion belongs to one dimension: `task_completion`, `tool_selection`,
`tool_arguments`, `structured_output`, `workflow_routing`, `policy_compliance`, `budget_adherence`,
`error_recovery`, `session_isolation`. Criteria include exact-output, contains / not-contains (used to
prove a secret never appears), tool-called / not-called with exact arguments, termination reason, error
code, call counts, token and request ceilings, workflow node status and execution order, session
version and message counts.

Case pass = every criterion passes. Dimension score = passed criteria / total criteria. Thresholds
(`--min-overall`, `--min-dimension`) are explicit and default to 1.0 because the harness is
deterministic: there is no sampling noise to tolerate. A case that raises unexpectedly is reported as
failed with a sanitized error, never skipped.

## Proof that the harness can fail

`tests/unit/test_evaluation.py` contains negative controls: deliberately wrong expectations, a
broken runtime wiring and a leaking provider are each shown to turn the report red, and the report
format, determinism and threshold logic are tested directly. A harness that cannot fail would be
worthless, so this is tested rather than assumed.

## Result recorded for this repository (executed locally)

Run 2026-12-17, dataset SHA-256 prefix `bb2bd518bcbdff21`:

- 50 / 50 cases passed; 147 / 147 criteria passed.
- By dimension: task_completion 37/37, tool_selection 3/3, tool_arguments 9/9, structured_output 3/3,
  workflow_routing 8/8, policy_compliance 39/39, budget_adherence 27/27, error_recovery 15/15,
  session_isolation 6/6.

These are properties of a small hand-authored suite against simulated providers. They are expected to be
100 % and are useful only as a regression guard.

## Extending

Add a case to the dataset (or a JSON file passed with `--dataset`) and, if you need a new check, add a
criterion class in `criteria.py` with a unit test and a negative control. Keep cases deterministic, free
of real credentials, and honest about what they assert. Evaluating a real model would need a separate,
explicitly authorized harness with statistical treatment; it is intentionally out of scope here.
