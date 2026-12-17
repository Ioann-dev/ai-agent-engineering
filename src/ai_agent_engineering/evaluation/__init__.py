"""Offline, deterministic evaluation of runtime behavior (not an LLM-quality benchmark)."""

from ai_agent_engineering.evaluation.dataset import default_dataset
from ai_agent_engineering.evaluation.models import (
    DISCLAIMER,
    Dimension,
    EvalDataset,
    EvalReport,
    Thresholds,
)
from ai_agent_engineering.evaluation.report import to_json, to_markdown
from ai_agent_engineering.evaluation.runner import EvaluationRunner

__all__ = [
    "DISCLAIMER",
    "Dimension",
    "EvalDataset",
    "EvalReport",
    "EvaluationRunner",
    "Thresholds",
    "default_dataset",
    "to_json",
    "to_markdown",
]
