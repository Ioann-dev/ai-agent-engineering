# 0007. Single-tenant asynchronous task management

## Context
Agent and workflow runs can take long, so an HTTP API should accept work and let the client poll, with
cancellation, without unbounded queues or a message broker.

## Decision
`TaskManager` runs submissions as asyncio tasks inside the API process with a bounded number of active and
queued tasks, bounded stored results with a TTL, cooperative cancellation and shutdown cleanup. The API
returns `202` with a `Location` header and exposes `GET /tasks/{id}` and `POST /tasks/{id}/cancel`.
Authentication is one shared bearer token (constant-time comparison); the model is single-tenant,
trusted-operator. Rate limiting, authentication lockout and an in-flight cap protect resources, keyed by the
transport peer; forwarded headers are never trusted (a bypass of exactly that kind was found and fixed in
phase 6).

## Alternatives considered
- Celery/RQ/Redis workers: horizontal scale, but infrastructure and a distributed-state surface.
- Synchronous requests: ties up connections and cannot be cancelled cleanly.
- Multi-user authorization: a different product with a different threat model.

## Consequences
One process and no external services. Capacity limits are explicit (429 at capacity).

## Remaining limitations
No durability, no horizontal scaling, no per-user isolation or quotas, no TLS, not DDoS protection. Behind
Docker port forwarding all clients share the gateway peer address. Cancellation is cooperative and cannot
stop blocking code.
