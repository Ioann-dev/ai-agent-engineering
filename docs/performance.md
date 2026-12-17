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

macOS 27.2.1 (arm64), Apple silicon, 12 logical CPUs, CPython 3.12.16, package 1.0.0, run on
2026-12-17 with the final 1.0.0 code. Provider mode: simulated, zero latency. The machine was an interactive
developer laptop with other applications running (load average 5-7 during these runs), not an isolated host.

## Results (one full-size run, the last of three; see the variance note)

| Benchmark | n | median | p95 | p99 | max |
| --- | ---: | ---: | ---: | ---: | ---: |
| Agent run, no tools | 500 | 1.14 ms | 2.31 ms | 5.47 ms | 7.81 ms |
| Agent run, one tool call | 500 | 3.08 ms | 6.66 ms | 11.20 ms | 17.31 ms |
| Sequential workflow, 3 agents | 150 | 3.89 ms | 4.46 ms | 6.68 ms | 7.02 ms |
| Parallel workflow, 4 agents | 150 | 4.50 ms | 6.56 ms | 7.40 ms | 8.06 ms |

Derived: roughly 1.3 ms of orchestration overhead per agent in the sequential workflow.

| Concurrent workflows | all succeeded | wall time | throughput | leftover asyncio tasks |
| --- | --- | ---: | ---: | ---: |
| 10 | yes | 0.046 s | 215 /s | 0 |
| 50 | yes | 0.218 s | 229 /s | 0 |
| 200 | yes | 0.884 s | 226 /s | 0 |

Task-queue saturation (limits: 4 active, 16 queued): of a 200-request burst, exactly 20 were accepted
and 180 rejected at capacity; 4 running and 16 pending at saturation; the queue drained and no task
leaked. Stored results stayed at their configured cap (100 / 100).

Sessions: 100 independent sessions x 20 appends each ran without conflict; 200 writers racing on one
session produced exactly 1 winner and 199 version conflicts (optimistic concurrency works as designed).

Cancellation and timeouts: 100 running workflows were cancelled in 6.0 ms total; 100 executions hitting a
deadline all failed cleanly in 54 ms; zero leftover asyncio tasks in both cases.

Repeated execution: after 600, 1,500 and 3,000 executions the traced heap was 43.4, 43.4 and 43.6 KiB
and the GC object count 38,156 / 38,157 / 38,157. Growth between first and last checkpoint: 0.2 KiB and
1 object. **No abnormal growth was observed**, so there was nothing to investigate.

API latency (20 concurrent clients, 1,000 requests, all returned 200):

| Path | median | p95 | p99 | requests/s |
| --- | ---: | ---: | ---: | ---: |
| In-process ASGI `GET /health` | 0.068 ms | 0.10 ms | 0.14 ms | 13,826 |
| In-process ASGI `GET /api/v1/agents` | 2.534 ms | 3.27 ms | 6.13 ms | 7,110 |
| Loopback HTTP `GET /health` | 4.710 ms | 5.17 ms | 13.91 ms | 4,039 |
| Loopback HTTP `GET /api/v1/agents` | 6.704 ms | 10.14 ms | 12.91 ms | 2,831 |

In-process workflow submit-to-result (100 samples): median 4.51 ms, p95 5.06 ms.

**Variance note (observed, not smoothed away).** The full benchmark was run three times on the final 1.0.0
code. The in-process `GET /api/v1/agents` median was 6.5, 7.6 and 2.5 ms, and the workflow submit-to-result
median 9.6, 6.2 and 4.5 ms (an earlier run on the 0.1.0 code gave 2.4 and 4.4 ms). The slow runs coincided with a
busy machine (load average above 5). The other figures varied less but not negligibly (for example the no-tool agent
median was 0.95 to 1.14 ms and the loopback `GET /api/v1/agents` median 5.9 to 8.5 ms across runs); the memory growth
and all pass/fail properties (cleanup, rejection counts) were identical. This is why no timing threshold is enforced and why the figures above are examples from one run
(the last), not a specification. The container's performance was not benchmarked: it was only
functionally verified.

## Interpretation and caveats

- These show that the orchestration layer adds on the order of single-digit milliseconds, that bounded
  structures stay bounded, that cancellation/timeouts clean up, and that saturation is rejected rather than
  queued without limit. They do not predict production throughput or latency.
- One machine, three runs: variance is real (see above) and was not characterised statistically; tail percentiles (p99/max) of
  small samples are noisy. Do not compare these figures across machines or against other frameworks.
- The throughput numbers include the load generator sharing the same Python process or CPU.
- The `tests/performance` suite asserts behavior (cleanup, bounds, no leaks, rejection counts), never
  speed, so it is stable on slow CI runners.
