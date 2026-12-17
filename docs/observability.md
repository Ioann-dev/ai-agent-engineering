# Observability

Three content-free signals: structured logs, trace spans, and bounded metrics. None contains prompts,
model output, tool arguments, session ids, credentials or request bodies.

## Metrics

`ai_agent_engineering.metrics` is a small in-process registry with **no extra dependency**. It is
deliberately restricted so it cannot grow without bound or leak data:

- **Fixed catalog.** Only the metrics in the catalog exist; an unknown metric name is rejected (the raw
  registry raises, so tests catch misuse) rather than creating a new series. Every metric is prefixed
  `agent_eng_`.
- **Enumerated label values.** Each label has a closed set of allowed values; anything else is recorded
  as `other`. Labels are things like outcome, termination reason, tool-denial category, HTTP route
  *template* (never the raw path), method and status class. Agent ids, session ids, task ids, user text,
  tool arguments and API keys are never labels.
- **Fixed histogram buckets**, a computed upper bound on series per metric, and `SafeMetrics` wrapping so
  instrumentation can never raise into, or alter, an agent run (exceptions are suppressed).
- `NULL_METRICS` is the default for library users: zero overhead, nothing recorded.

| Metric | Type | Meaning |
| --- | --- | --- |
| `agent_executions_total` | counter | Agent runs by status and termination reason |
| `workflow_executions_total` | counter | Workflow runs by outcome |
| `execution_duration_seconds` | histogram | Duration of agent / workflow runs |
| `tasks_total`, `tasks_active` | counter, gauge | Task outcomes; currently active tasks |
| `task_queue_utilization` | gauge | Queue fill ratio (queue-saturation signal) |
| `provider_requests_total`, `provider_retries_total` | counters | Provider calls and scheduled retries |
| `tool_calls_total`, `policy_denials_total` | counters | Tool calls by outcome; denied calls |
| `tokens_total` | counter | Reported tokens by type (prompt/completion) |
| `usage_missing_total` | counter | Provider responses with no usage data |
| `http_requests_total`, `http_request_duration_seconds` | counter, histogram | API traffic by route template/status class |
| `http_in_flight_requests` | gauge | Requests being handled |
| `rejected_requests_total` | counter | Requests refused by reason (`rate_limit`, `overload`, `auth_lockout`, `body_too_large`) |

The authoritative list is `metrics/registry.py::CATALOG`.

### Exposure

`GET /api/v1/metrics` (JSON) and `GET /api/v1/metrics/prometheus` (Prometheus text exposition) require
the bearer token like every other `/api/v1` route. They are not public. Prometheus users must configure
the scrape job with the token (`authorization` / `bearer_token_file`). Metrics are per process and
in-memory; they reset on restart and are not aggregated across processes.

Token counts are exactly what providers reported; missing usage is counted in `usage_missing_total`, not
estimated. Metrics are monitoring signals, **not billing records**.

## Structured logging

JSON lines with an allowlist of field names; values are bounded and control characters are neutralized,
so user input cannot forge log lines. Each API request gets a correlation id (a client-supplied `X-Request-ID` is accepted only if it
matches `[A-Za-z0-9._-]{8,64}`, otherwise the server generates one) which appears in the request's log lines and the response header. The `service_started` /
`service_stopped` events bracket the process.

## Tracing

`ai_agent_engineering.tracing` emits content-free execution events (type, ids, counts, durations) to an
`EventSink`: null (default), in-memory (tests), logging, or fan-out. No OpenTelemetry dependency is
required; the sink protocol is small enough to adapt to one.

## What to alert on (suggested)

Rising `rejected_requests_total{reason="rate_limit"|"overload"}`, `task_queue_utilization` near 1,
non-zero `usage_missing_total` when strict accounting is expected, spikes in `policy_denials_total`
(possible manipulation attempts), and retry ratios (`provider_retries_total / provider_requests_total`).
