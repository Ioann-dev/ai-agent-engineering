# Security policy

`ai-agent-engineering` is a **production-minded engineering reference**. It is **not a production-ready**
multi-tenant AI platform and not a fully isolated execution environment. Read
[docs/threat-model.md](docs/threat-model.md) for exactly what it does and does not defend against
before relying on any of it.

## Supported versions

This is a reference project (version 1.0.0, not yet published). Only the latest commit on the default
branch is considered for security fixes. There are no maintained release branches.

## Reporting a vulnerability

Please report suspected vulnerabilities **privately**, not in a public issue or pull request.

- Use GitHub's **private vulnerability reporting** for this repository ("Security" tab, then
  "Report a vulnerability"). The repository owner enables it in the repository settings
  (Settings, then Code security) when the repository is published. If the option is not visible,
  the feature is not enabled yet: open a minimal public issue that says only that you have a
  security report and asks for a private channel, **without any technical detail**.
- This document intentionally lists no e-mail address or phone number: none has been designated
  for the project. The maintainer should add a monitored contact here before the repository is
  used by anyone else.

Helpful information: affected commit, a minimal reproduction using the offline simulated
providers, the security invariant you believe is violated (see the threat model), and the
impact. Please do not include real credentials or personal data, and do not test against
third-party services.

No response-time commitment is made: this is a single-maintainer reference project.

## What is in and out of scope

In scope (offline, reproducible):

- Violations of the runtime security invariants listed in the threat model, for example: a tool
  running without authorization, a policy denial that still invokes the tool, user or tool text
  reaching the system-instruction channel, data crossing session boundaries, a secret appearing in
  a log, trace, metric label, error or API response, a budget being exceeded without detection.
- Authentication, request-size, rate-limit or admission-control bypasses in the optional HTTP API.
- Dangerous code patterns or vulnerable pinned dependencies in the repository.
- Weaknesses in the Docker image or Compose configuration (for example an exposed port, a leaked
  credential, a writable path that should be read-only, a development file in the image).

Out of scope:

- The behavior of real language models, including their susceptibility to prompt injection. The
  project cannot make a model safe; it constrains what a compromised or manipulated model can
  *do*. See "Prompt injection" in the threat model.
- Multi-tenant isolation, per-user authorization, DDoS protection, TLS termination, or any
  deployment hardening: the HTTP API is a single-tenant, trusted-operator service intended for
  localhost.
- Vulnerabilities in third-party services or in optional provider SDKs themselves (report those
  upstream).

## Security design in one paragraph

Authorization is decided by deterministic application policy at the moment a tool would run, never
by model instructions or keyword filtering. Model output, tool results and agent handoff data are
treated as untrusted data and are never placed in system instructions. Side-effecting tools are
denied by default and need a decision from trusted application code. Credentials are `SecretStr`
values that are never logged, traced, labelled or returned. Every resource (steps, tokens, tool
calls, tasks, sessions, requests, bodies, metric series, log fields) has an explicit bound.

## Known limitations

Prompt injection cannot be eliminated by this project, tools are trusted in-process Python code
with no sandbox, cooperative cancellation cannot stop blocking code, session and task state is
in-memory only, and real-provider interoperability has not been verified (no live request has ever
been made). The full list is in the threat model.

## Automated checks

The repository ships configuration for dependency auditing (`pip-audit`), secret scanning
(`gitleaks`, with a deliberately narrow exception), static analysis (`bandit` and Ruff's security
rules), CodeQL, Dependabot, and a Docker build and verification job. These were run locally; the
GitHub-hosted workflows had not been executed remotely when 1.0.0 was prepared, so no claim is made
that they pass there.
