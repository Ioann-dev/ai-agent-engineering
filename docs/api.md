# HTTP API reference

The API is an **optional**, **single-tenant, trusted-operator** service (`uv sync --extra api`). One
server-configured bearer token grants access to everything. Do not expose it publicly; see the
[threat model](threat-model.md). By default it runs the **offline simulated agents**, so their answers
are rule-derived demonstration text, not language-model output.

All examples below were executed against the running application (started with
`python -m ai_agent_engineering.api` and again inside the Docker container); outputs are real, trimmed
only where marked, and contain only synthetic data. Identifiers and timestamps differ per run.

## Running it

```bash
export AGENT_API_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
export AGENT_API_DOCS_ENABLED=true      # optional: serves /docs, /redoc, /openapi.json
uv run python -m ai_agent_engineering.api &      # listens on 127.0.0.1:8000
export B=http://127.0.0.1:8000
export H="Authorization: Bearer $AGENT_API_TOKEN"
```

Or use Docker: [docs/docker.md](docker.md). Configuration variables are listed in the README and
`.env.example`. The server will not start without `AGENT_API_TOKEN` (16-256 characters).

## Conventions

- JSON in and out. Request bodies reject unknown fields (`422`). Bodies are limited
  (`AGENT_API_MAX_BODY_BYTES`, default 16384) and counted on the bytes actually received.
- Every response carries `X-Request-ID` and `Cache-Control: no-store`; error bodies include the request id.
  A client-supplied `X-Request-ID` is echoed only if it matches `[A-Za-z0-9._-]{8,64}`.
- Execution failures are **not** HTTP errors: the task finishes as `failed` (or `limit_exceeded`, ...)
  with a sanitized code. HTTP errors describe the request itself.
- Responses never include transcripts, session history, tool arguments, system instructions, provider
  state or exception text.

## Endpoints

| Method and path | Auth | Success |
| --- | --- | --- |
| `GET /health` | no | 200 |
| `GET /ready` | no | 200, or 503 while starting/stopping |
| `GET /api/v1/agents` | yes | 200 |
| `GET /api/v1/workflows` | yes | 200 |
| `POST /api/v1/sessions` | yes | 201 |
| `GET /api/v1/sessions/{session_id}` | yes | 200 |
| `DELETE /api/v1/sessions/{session_id}` | yes | 204 |
| `POST /api/v1/agents/{agent_id}/run` | yes | 202 + `Location` |
| `POST /api/v1/workflows/{workflow_id}/run` | yes | 202 + `Location` |
| `GET /api/v1/tasks/{task_id}` | yes | 200 |
| `POST /api/v1/tasks/{task_id}/cancel` | yes | 200 |
| `GET /api/v1/metrics` | yes | 200 (JSON) |
| `GET /api/v1/metrics/prometheus` | yes | 200 (Prometheus text) |

## Health and readiness

```bash
curl -s $B/health      # {"status":"ok"}
curl -s $B/ready       # {"status":"ready"}   (503 {"status":"not_ready"} during startup and shutdown)
```

Both are public and return nothing else.

## Authentication

```bash
curl -si $B/api/v1/agents | head -3
```
```
HTTP/1.1 401 Unauthorized
www-authenticate: Bearer
...
{"error":{"code":"unauthorized","message":"Missing or invalid credentials.","request_id":"92ae1a9c..."}}
```

A missing, malformed or wrong token gets the same 401 body. Comparison is constant-time. Repeated failures
from one peer are locked out with 429 `too_many_failed_attempts` (`AGENT_API_AUTH_FAILURE_LIMIT` per window, default 10 per 60 s); the
lockout applies to the peer address, so it also blocks a correct token from that peer until it expires.

## Discover agents and workflows

```bash
curl -s -H "$H" $B/api/v1/agents
```
```json
{"agents":[
  {"id":"analysis","name":"Analysis Agent","description":"Measures supplied material with text statistics and exact decimal arithmetic.","allowed_tools":["calculator","text_stats"]},
  {"id":"research","name":"Research Agent","description":"Looks up synthetic engineering reference terms.","allowed_tools":["reference_lookup"]},
  {"id":"review","name":"Review Agent","description":"Validates a structured analysis result against a minimum-material quality gate.","allowed_tools":["calculator"]}
]}
```
(formatted for readability). Instructions and limits are never returned.

```bash
curl -s -H "$H" $B/api/v1/workflows      # ids: engineering-brief, parallel-survey, routed-review
```

Each workflow lists its steps with `id`, `agent_id` and `depends_on` (the DAG edges).

## Sessions

```bash
curl -s -X POST -H "$H" $B/api/v1/sessions
# {"session_id":"HwVTOWjAVMy30jyE1RPpkA","version":0,"message_count":0}
```

A session carries conversation memory across agent runs. Its id is a lookup key, **not a credential**: any
token holder can read or delete any session. History is never returned; only metadata:

```bash
curl -s -H "$H" $B/api/v1/sessions/$SESSION_ID     # {"session_id":"...","version":1,"message_count":4}
```

Unknown or expired ids return 404; sessions at capacity return 429.

## Run an agent

```bash
curl -si -X POST -H "$H" -H 'Content-Type: application/json' \
  -d "{\"input\":\"What is a deadline?\",\"session_id\":\"$SESSION_ID\"}" \
  $B/api/v1/agents/research/run
```
```
HTTP/1.1 202 Accepted
location: /api/v1/tasks/9cac651c1c0c479aba393ba79a7d0358
...
{"task_id":"9cac651c1c0c479aba393ba79a7d0358","kind":"agent","status":"pending"}
```

`input` is 1-4000 characters of untrusted text. `session_id` is optional. A session already running
another execution returns 409.

## Run a workflow

```bash
curl -s -X POST -H "$H" -H 'Content-Type: application/json' \
  -d '{"input":"retry budget design notes for the review queue and deadline handling"}' \
  $B/api/v1/workflows/engineering-brief/run
# {"task_id":"1ebb8aad04d1497e8a364ef706afe976","kind":"workflow","status":"pending"}
```

## Poll a task

```bash
curl -s -H "$H" $B/api/v1/tasks/$TASK_ID
```
Agent task result (real output, trimmed to the interesting fields):
```json
{"task_id":"58b34800...","kind":"agent","status":"succeeded",
 "created_at":"2026-12-17T13:20:14.015534Z","finished_at":"2026-12-17T13:20:14.019784Z",
 "result":{"result_type":"agent","agent_id":"research","status":"succeeded",
   "termination_reason":"final_response",
   "output":"RESEARCH term=idempotency: An operation is idempotent if repeating it has the same effect as running it once.",
   "usage":{"prompt_tokens":81,"completion_tokens":19,"total_tokens":100},
   "stats":{"steps":2,"provider_requests":2,"tool_calls_attempted":1,"tool_calls_succeeded":1,"tool_calls_denied":0}},
 "error":null}
```
The simulated research agent matches the text against a small synthetic glossary, which is why a question
about a "retry budget" is answered with the term it recognizes.

Workflow task result (trimmed): `result.workflow_id`, `result.status`, `result.output`
(`"REJECTED words=28 minimum=30"`: the demo review gate rejected the short input, a normal outcome),
per-step statuses, `stats` (`agent_invocations: 3`, `steps: 7`, `provider_requests: 7`, `tool_calls: 4`,
`peak_parallelism: 1`) and aggregate `usage` (`607` prompt, `32` completion tokens).

Task states: `pending`, `running`, `succeeded`, `failed`, `cancelled`. Results expire after
`AGENT_API_RESULT_TTL_SECONDS` (default 900); then 404. At capacity, submissions return 429.

## Cancel a task

```bash
curl -s -X POST -H "$H" $B/api/v1/tasks/$TASK_ID/cancel
```

Returns the task (200). Cancelling a pending or running task ends it as `cancelled`; cancelling a task that
already finished returns it **unchanged**, which is what you will usually see with the offline demo agents
because they complete in milliseconds. Cancellation of genuinely slow work is exercised by the integration
and performance tests (`tests/integration`, `tests/performance`), not by these examples. It is cooperative:
blocking, cancellation-resistant code cannot be interrupted.

## Metrics

```bash
curl -s -H "$H" $B/api/v1/metrics                 # JSON: name -> {kind, help, series:[{labels, value}]}
curl -s -H "$H" $B/api/v1/metrics/prometheus      # text exposition format
```
```
# TYPE agent_eng_agent_executions_total counter
agent_eng_agent_executions_total{status="succeeded"} 9
agent_eng_tasks_total{kind="agent",status="succeeded"} 2
```

Metrics require the token like everything under `/api/v1`. Labels come from fixed, enumerated sets (no
ids, prompts or arguments). They are per-process, in-memory monitoring signals, not billing data. See
[observability.md](observability.md).

## Delete a session

```bash
curl -s -X DELETE -H "$H" $B/api/v1/sessions/$SESSION_ID -o /dev/null -w '%{http_code}\n'   # 204
```

Do this after you have finished using the session (a later request with its id returns 404).

## Error responses

Shape: `{"error":{"code":"...","message":"...","request_id":"..."}}`.

| Status | `code` | Example trigger |
| --- | --- | --- |
| 401 | `unauthorized` | missing/wrong token (also sets `WWW-Authenticate: Bearer`) |
| 404 | `agent_not_found`, `workflow_not_found`, `task_not_found`, `session_not_found` | unknown or expired id |
| 409 | `session_busy` | a second run on a session that is already executing |
| 413 | `request_too_large` | body above the limit |
| 422 | `validation_error` | unknown field, wrong type, invalid JSON; the message names field locations and error types, never the rejected value |
| 429 | `rate_limited`, `too_many_failed_attempts` | per-peer rate limit; authentication lockout (both send `Retry-After`) |
| 429 | `session_capacity_exceeded`, `task_capacity_exceeded` | no room for another session or task |
| 503 | `overloaded`, `unavailable` | in-flight request cap reached; service not ready (starting or stopping) |
| 500 | `internal_error` | unexpected server fault (generic message) |

Executed examples:

```bash
curl -s -X POST -H "$H" -H 'Content-Type: application/json' -d '{"input":"x","system":"evil"}' $B/api/v1/agents/research/run
# {"error":{"code":"validation_error","message":"The request is invalid: body.system (extra_forbidden)","request_id":"..."}}   422
curl -s -X POST -H "$H" -H 'Content-Type: application/json' -d '{"input":"x"}' $B/api/v1/agents/nope/run
# {"error":{"code":"agent_not_found","message":"The agent was not found.","request_id":"..."}}   404
curl -s -H "$H" $B/api/v1/tasks/doesnotexist
# {"error":{"code":"task_not_found","message":"The task was not found or has expired.","request_id":"..."}}   404
curl -s -X POST -H "$H" -H 'Content-Type: application/json' -d '{bad json' $B/api/v1/agents/research/run
# {"error":{"code":"validation_error","message":"The request is invalid: body.1 (json_invalid)","request_id":"..."}}   422
# a 20 KB body with the default 16 KiB limit:
# {"error": {"code": "request_too_large", "message": "The request body is too large.", "request_id": "..."}}   413
```

Rate limiting, per peer address (forwarded headers are ignored by design): `AGENT_API_RATE_LIMIT_PER_MINUTE`
(default 600; `0` disables), `AGENT_API_RATE_LIMIT_BURST` (100). Over the limit the response is `429` with a
`Retry-After` header.

## OpenAPI

With `AGENT_API_DOCS_ENABLED=true`, `GET /openapi.json`, `/docs` and `/redoc` are served (unauthenticated;
they describe the API and contain no secrets). They are off by default. No screenshots are included: the
OpenAPI document is the authoritative description and is generated from the code.
