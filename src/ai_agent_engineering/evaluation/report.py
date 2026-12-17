"""Report rendering: canonical JSON and human-readable Markdown."""

from ai_agent_engineering.evaluation.models import EvalReport


def to_json(report: EvalReport) -> str:
    """Canonical, reproducible JSON (stable key order, no timestamps)."""
    import json

    return json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"


def to_markdown(report: EvalReport) -> str:
    verdict = "ACCEPTED" if report.accepted else "REJECTED"
    lines = [
        f"# Evaluation report: {report.dataset_id} v{report.dataset_version}",
        "",
        f"> {report.disclaimer}",
        "",
        f"**Verdict: {verdict}** (cases {report.cases_passed}/{report.cases_total}, "
        f"checks {report.criteria_passed}/{report.criteria_total}, "
        f"overall pass rate {report.overall_rate:.4f})",
        "",
        f"Dataset SHA-256: `{report.dataset_sha256}`  ",
        f"Thresholds: overall >= {report.thresholds.min_overall}, "
        f"per-dimension >= {report.thresholds.min_dimension}"
        + (", critical cases must pass" if report.thresholds.require_critical_cases else ""),
        "",
        "## Dimensions",
        "",
        "| Dimension | Passed | Total | Rate | Threshold | OK |",
        "| --- | ---: | ---: | ---: | ---: | :---: |",
    ]
    for d in report.dimensions:
        lines.append(
            f"| {d.dimension.value} | {d.passed} | {d.total} | {d.rate:.4f} | {d.threshold} | "
            f"{'yes' if d.ok else '**NO**'} |"
        )
    lines += ["", "## Categories (cases passed)", "", "| Category | Passed |", "| --- | ---: |"]
    lines += [f"| {name} | {tally} |" for name, tally in report.categories.items()]
    lines += [
        "",
        "## Cases",
        "",
        "| Case | Kind | Critical | Result |",
        "| --- | --- | :---: | :---: |",
    ]
    for r in report.results:
        critical = "yes" if r.critical else ""
        outcome = "pass" if r.passed else "**FAIL**"
        lines.append(f"| `{r.case_id}` {r.title} | {r.kind} | {critical} | {outcome} |")
    failed = [r for r in report.results if not r.passed]
    if failed:
        lines += ["", "## Failures", ""]
        for r in failed:
            lines.append(f"### `{r.case_id}`")
            lines += [
                f"- [{c.dimension.value}] {c.type}: {c.detail}" for c in r.criteria if not c.passed
            ]
    if report.failures:
        lines += ["", "## Acceptance problems", ""] + [f"- {f}" for f in report.failures]
    return "\n".join(lines) + "\n"
