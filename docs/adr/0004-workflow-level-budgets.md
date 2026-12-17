# 0004. Workflow-level execution budgets with reservations

## Context
Per-agent limits do not bound a workflow: many agents, running in parallel, can multiply cost and load.
Token usage is only known after a response arrives.

## Decision
`WorkflowBudget` bounds steps, agent invocations, provider requests, tool calls, tokens, parallelism and
time across a whole workflow. Before each agent starts it **reserves** a share of the remaining budget;
unused reservation is returned when it finishes, and waiting steps are woken through an `asyncio.Event`.
Inside an agent, `ExecutionBudget` caps output tokens before each request from the remaining budget and
enforces totals after each response. An optional strict policy (`require_usage_reporting`) aborts when a
provider omits usage rather than guessing.

## Alternatives considered
- Per-agent limits only: no aggregate bound.
- Post-hoc accounting only: allows overspend by construction.
- Estimating missing usage: hides provider problems and can be wrong in either direction.

## Consequences
Concurrent agents cannot jointly exceed the aggregate limits by more than one response each; limit
violations are typed termination reasons.

## Remaining limitations
Token accounting is retrospective: one response can exceed what remained. Pre-request caps use
conservative estimates (the demo's budget scenario needed 700, not 550, tokens for that reason). There is
no monetary cap and no guarantee of exact spend.
