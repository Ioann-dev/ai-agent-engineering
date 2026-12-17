# Performance and reliability benchmarks

## What these numbers are (and are not)

The benchmarks measure the overhead of **this project's own orchestration code** (runtime, tool policy,
workflow engine, task manager, session store, ASGI/HTTP layer) with **simulated, zero-latency
providers**. They do **not** measure real LLM latency, network time, provider throughput or cost. A real
model call takes hundreds of milliseconds to many seconds, so in any real deployment provider latency
dominates everything reported here by orders of magnitude. Numbers depend on the machine and on its
load; they are comparable only between runs on the same machine. **No timing threshold is enforced
anywhere, including CI**; CI only checks functional invariants (nothing leaks, everything cleans up,
limits hold).

## Reproducing

```bash
uv run python benchmarks/run_benchmarks.py --json bench.json --markdown bench.md   # full size, ~22 s
uv run python benchmarks/run_benchmarks.py --scale 0.2 --skip-api                  # quick, no sockets
uv run pytest tests/performance -q                                                 # correctness-of-behavior checks
```

The report embeds its environment block. The GitHub workflow `benchmarks.yml` runs the same thing on
demand (manual only) and uploads the report.

## Methodology

Single process, single thread, default asyncio loop, `time.perf_counter`, one warm-up pass before
measuring. Latency rows are medians and percentiles over the stated sample count; there is no
statistical significance testing. Memory growth uses `tracemalloc` snapshots at three execution counts
(tracemalloc inflates absolute figures; only growth matters). API latency is measured two ways: an
in-process ASGI transport (no sockets) and a real loopback socket to a uvicorn subprocess; the HTTP
client (`httpx2`) shares the process with the load generator in the first case, so both are *local-load
measurements*, not capacity statements.

## Environment of the recorded run

macOS 27.2.1 (arm64), Apple silicon, 12 logical CPUs, CPython 3.12.16, package 0.1.0, run 2026-12-17.
Provider mode: simulated, zero latency. Machine was an interactive developer laptop, not isolated.

## Results (single full-size run; not averaged across runs)

| Benchmark | n | median | p95 | p99 | max |
| --- | ---: | ---: | ---: | ---: | ---: |
| Agent run, no tools | 500 | 0.89 ms | 1.37 ms | 1.65 ms | 4.00 ms |
| Agent run, one tool call | 500 | 1.94 ms | 2.76 ms | 4.79 ms | 6.01 ms |
| Sequential workflow, 3 agents | 150 | 3.51 ms | 4.04 ms | 6.35 ms | 6.79 ms |
| Parallel workflow, 4 agents | 150 | 4.22 ms | 5.37 ms | 8.68 ms | 9.81 ms |

Derived: roughly 1.2 ms of orchestration overhead per agent in the sequential workflow.

| Concurrent workflows | all succeeded | wall time | throughput | leftover asyncio tasks |
| --- | --- | ---: | ---: | ---: |
| 10 | yes | 0.046 s | 218 /s | 0 |
| 50 | yes | 0.205 s | 244 /s | 0 |
| 200 | yes | 0.817 s | 245 /s | 0 |

Task-queue saturation (limits: 4 active, 16 queued): of a 200-request burst, exactly 20 were accepted
and 180 rejected at capacity; 4 running and 16 pending at saturation; the queue drained and no task
leaked. Stored results stayed at their configured cap (100 / 100).

Sessions: 100 independent sessions x 20 appends each ran without conflict; 200 writers racing on one
session produced exactly 1 winner and 199 version conflicts (optimistic concurrency works as designed).

Cancellation and timeouts: 100 running workflows were cancelled in 6.7 ms total; 100 executions hitting a
deadline all failed cleanly in 54 ms; zero leftover asyncio tasks in both cases.

Repeated execution: after 600, 1,500 and 3,000 executions the traced heap was 42.9, 43.7 and 44.2 KiB
and the GC object count 38,156 / 38,157 / 38,157. Growth between first and last checkpoint: 1.3 KiB and
1 object. **No abnormal growth was observed**, so there was nothing to investigate.

API latency (20 concurrent clients, 1,000 requests, all returned 200):

| Path | median | p95 | p99 | requests/s |
| --- | ---: | ---: | ---: | ---: |
| In-process ASGI `GET /health` | 0.063 ms | 0.068 ms | 0.086 ms | 15,361 |
| In-process ASGI `GET /api/v1/agents` | 2.43 ms | 3.17 ms | 3.62 ms | 7,330 |
| Loopback HTTP `GET /health` | 4.59 ms | 4.80 ms | 13.57 ms | 4,184 |
| Loopback HTTP `GET /api/v1/agents` | 5.85 ms | 7.00 ms | 12.18 ms | 3,301 |

In-process workflow submit-to-result (100 samples): median 4.40 ms, p95 5.46 ms.

## Interpretation and caveats

- These show that the orchestration layer adds on the order of single-digit milliseconds, that bounded
  structures stay bounded, that cancellation/timeouts clean up, and that saturation is rejected rather than
  queued without limit. They do not predict production throughput or latency.
- One run on one machine: run-to-run variance was not measured here, and tail percentiles (p99/max) of
  small samples are noisy. Do not compare these figures across machines or against other frameworks.
- The throughput numbers include the load generator sharing the same Python process or CPU.
- The `tests/performance` suite asserts behavior (cleanup, bounds, no leaks, rejection counts), never
  speed, so it is stable on slow CI runners.
