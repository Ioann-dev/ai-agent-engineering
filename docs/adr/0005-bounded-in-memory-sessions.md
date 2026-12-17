# 0005. Bounded in-memory session storage

## Context
Multi-turn conversations need history. Persistence adds a database, schema, migrations, encryption and
retention concerns that are not the subject of this project.

## Decision
`InMemorySessionStore` holds conversations in process memory with hard bounds (maximum sessions,
messages per session, idle TTL), optimistic versioning (a stale writer gets a conflict), 128-bit random
session ids, and per-session leases so one execution at a time uses a session. `ContextManager` trims
whole old turns deterministically and never splits a tool-call/result group. System messages are rejected
from stored history. Nothing is written to disk.

## Alternatives considered
- SQLite/Redis: durable and shareable, but out of scope and a larger attack surface to harden.
- Unbounded dict: simple, but an exhaustion hazard.

## Consequences
Memory use is bounded and testable; sessions vanish on restart; the service must run as one process.

## Remaining limitations
No persistence, no sharing between processes, no summarization of trimmed context. Deleting a session
removes the store's reference; Python gives no guarantee when memory is overwritten. Session ids are
lookup keys, not credentials: any holder of the API token can access any session.
