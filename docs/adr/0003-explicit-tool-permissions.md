# 0003. Explicit, deny-by-default tool permissions

## Context
A model's output is untrusted. Prompt injection cannot be reliably detected or prevented, so safety
cannot rest on instructions or keyword filters.

## Decision
Authorization is deterministic application code, evaluated immediately before each tool call by
`ToolPolicy`: an allowlist, a denylist and the tool's declared side effect. Side-effecting tools are
denied unless a trusted `ApprovalHandler` (application code, never the model) returns exactly `True`.
Each agent gets only its own tools; a handoff passes data, never permissions. A denial ends the run and
the tool is not invoked. Tool arguments are validated against strict schemas that reject unknown fields.

## Alternatives considered
- Ask the model to self-police via the system prompt: not enforceable.
- Content filters or an LLM judge: probabilistic and bypassable; usable only as defense in depth.
- OS-level sandboxing of tools: out of scope for an in-process library (see limitations).

## Consequences
The security invariants are testable offline (`tests/security`). Granting a capability is an explicit
code change. Read-only demo tools are the only tools shipped.

## Remaining limitations
Permitted tools are trusted in-process Python: a tool that does something dangerous with valid
arguments is outside the policy layer's reach. The policy does not stop a manipulated model from
producing harmful text or misusing a *permitted* read-only tool. There is no sandbox.
