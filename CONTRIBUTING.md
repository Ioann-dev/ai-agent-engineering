# Contributing

This is a reference project maintained by one person. Issues and pull requests are welcome once the
repository is public; response times are not guaranteed. No license has been chosen yet, so check
with the maintainer before assuming any contribution terms.

## Security issues

Do not open public issues for vulnerabilities. Follow [SECURITY.md](SECURITY.md).

## Setup

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/) (CI uses 0.13.15).

```bash
uv sync --locked --all-extras      # reproducible install from uv.lock
```

## The checks a change must pass

```bash
uv lock --check
uv run ruff check .
uv run ruff format --check .
uv run mypy                        # strict
uv run pytest                      # unit + integration + security + performance; 90% branch coverage gate
uv run pytest -m security --no-cov
uv run python -m ai_agent_engineering.evaluation
uv run python scripts/api_smoke.py
```

Docker changes: `uv run python scripts/container_verify.py --build` (needs Docker).

## Ground rules

- **Tests are meaningful.** Every behavior change comes with a test that fails without it. Do not lower
  the coverage gate, add assertions that cannot fail, or exclude code to improve numbers.
- **Never weaken a check to make it pass.** No blanket `noqa`/`nosec`, no `type: ignore` without a reason.
  A static-analysis suppression needs a specific rule id and a justification, and must be added to the
  reviewed list in `tests/security/test_repository_hygiene.py`.
- **No real credentials, ever**, in code, tests, fixtures, docs or logs. Use obviously synthetic values.
  The gitleaks exception is deliberately limited to one value; a new fake secret should be built at
  runtime (see `tests/security/test_gitleaks_scope.py`) rather than widening it.
- **No live provider calls** in tests, CI or examples that run by default. Live usage stays opt-in
  (`examples/live_provider.py`) and is never executed by the automated checks.
- **Keep the scope.** Persistence, distributed workers, RAG and a frontend are out of scope by design
  (see the ADRs in `docs/adr/`). Propose a new ADR before changing a recorded decision.
- **Dependencies:** add them in `pyproject.toml`, run `uv lock`, commit `uv.lock`. Keep optional
  integrations optional.
- **Docs:** update the README, API reference and changelog when behavior changes, and keep claims
  verifiable. Do not state that something was verified unless a command shows it.
- Commits: small, imperative subject lines.

## Pull requests from forks

CI uses the `pull_request` trigger with read-only permissions and no secrets, so it runs safely on
fork branches. Workflow changes are reviewed with extra care; actions must stay pinned to full commit
SHAs (a test enforces this).
