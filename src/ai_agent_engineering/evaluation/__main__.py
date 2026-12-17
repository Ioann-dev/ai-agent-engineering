"""``python -m ai_agent_engineering.evaluation``: run the offline evaluation suite."""

import argparse
import asyncio
import sys
from pathlib import Path

from ai_agent_engineering.evaluation.dataset import default_dataset
from ai_agent_engineering.evaluation.models import EvalDataset, EvalReport, Thresholds
from ai_agent_engineering.evaluation.report import to_json, to_markdown
from ai_agent_engineering.evaluation.runner import EvaluationRunner


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline deterministic runtime evaluation.")
    parser.add_argument("--dataset", type=Path, help="JSON dataset (default: the built-in dataset)")
    parser.add_argument("--json", type=Path, help="write the machine-readable report here")
    parser.add_argument("--markdown", type=Path, help="write the Markdown report here")
    parser.add_argument(
        "--export-dataset", type=Path, help="write the built-in dataset as JSON and exit"
    )
    parser.add_argument("--min-overall", type=float, default=1.0)
    parser.add_argument("--min-dimension", type=float, default=1.0)
    args = parser.parse_args(argv)
    dataset = (
        EvalDataset.model_validate_json(args.dataset.read_text())
        if args.dataset
        else default_dataset()
    )
    if args.export_dataset:
        args.export_dataset.write_text(dataset.model_dump_json(indent=2) + "\n")
        return 0
    thresholds = Thresholds(min_overall=args.min_overall, min_dimension=args.min_dimension)
    report = asyncio.run(EvaluationRunner(thresholds).run(dataset))
    if args.json:
        args.json.write_text(to_json(report))
    if args.markdown:
        args.markdown.write_text(to_markdown(report))
    print(to_markdown(report) if not (args.json or args.markdown) else _summary(report))
    return 0 if report.accepted else 1


def _summary(report: EvalReport) -> str:
    status = "ACCEPTED" if report.accepted else "REJECTED"
    return (
        f"{status}: cases {report.cases_passed}/{report.cases_total}, "
        f"checks {report.criteria_passed}/{report.criteria_total}"
    )


if __name__ == "__main__":
    sys.exit(main())
