"""Typed workflow definitions and results.

Definitions are trusted application data: a fixed directed acyclic graph of
steps, each bound to a registered agent. A model can neither add steps nor
choose agents; it can only influence *which declared branch runs*, through
deterministic predicates over its (untrusted) output.
"""

from enum import StrEnum
from typing import Literal, Self

from pydantic import Field, model_validator

from ai_agent_engineering.agents.definition import AGENT_ID_PATTERN
from ai_agent_engineering.domain import (
    ErrorInfo,
    ExecutionStats,
    TokenUsage,
)
from ai_agent_engineering.domain.base import DomainModel

STEP_ID_PATTERN = r"^[a-z][a-z0-9_-]{0,47}$"
WORKFLOW_ID_PATTERN = r"^[a-z][a-z0-9_-]{0,47}$"
MAX_DEFINITION_STEPS = 50


class WorkflowLimits(DomainModel):
    """Aggregate limits shared by every agent invocation in one workflow run."""

    max_steps: int = Field(default=100, ge=1, le=100_000)
    """Total agent-runtime steps (model round trips) across all invocations."""
    max_agent_invocations: int = Field(default=20, ge=1, le=1000)
    max_provider_requests: int = Field(default=100, ge=1, le=100_000)
    max_tool_calls: int = Field(default=100, ge=0, le=100_000)
    """Attempted tool calls, rejected ones included."""
    max_total_tokens: int = Field(default=200_000, ge=1, le=1_000_000_000)
    """Provider-reported tokens. Retrospective: see the architecture notes."""
    max_parallel: int = Field(default=3, ge=1, le=32)
    timeout_seconds: float = Field(default=120.0, gt=0, le=3600)
    max_handoff_bytes: int = Field(default=8192, ge=64, le=262_144)
    require_usage_reporting: bool = False
    """Strict accounting for every step: a response without reported usage fails the workflow."""


class ConditionOperator(StrEnum):
    EQUALS = "equals"
    CONTAINS = "contains"
    NOT_CONTAINS = "not_contains"
    STARTS_WITH = "starts_with"


class StepCondition(DomainModel):
    """A deterministic predicate over one dependency's output text.

    The output is stripped of surrounding whitespace and compared
    case-sensitively. There is no expression language and nothing is evaluated.
    """

    step: str = Field(pattern=STEP_ID_PATTERN)
    operator: ConditionOperator
    value: str = Field(min_length=1, max_length=200)


class JoinMode(StrEnum):
    ALL = "all"
    """Run only if every dependency succeeded."""
    ANY = "any"
    """Run if at least one dependency succeeded (others may have been skipped)."""


class WorkflowStep(DomainModel):
    id: str = Field(pattern=STEP_ID_PATTERN)
    agent_id: str = Field(pattern=AGENT_ID_PATTERN)
    instruction: str = Field(min_length=1, max_length=2000)
    """Trusted text written by the workflow author."""
    depends_on: tuple[str, ...] = ()
    receives: tuple[str, ...] = ()
    """Dependencies whose outputs are handed to this step as untrusted data (explicit opt-in)."""
    include_input: bool = False
    """Whether the workflow's input text is shared with this step (explicit opt-in)."""
    condition: StepCondition | None = None
    join: JoinMode = JoinMode.ALL


class WorkflowDefinition(DomainModel):
    id: str = Field(pattern=WORKFLOW_ID_PATTERN)
    name: str = Field(min_length=1, max_length=80)
    description: str = Field(min_length=1, max_length=300)
    steps: tuple[WorkflowStep, ...] = Field(min_length=1, max_length=MAX_DEFINITION_STEPS)
    output_steps: tuple[str, ...] = Field(min_length=1, max_length=MAX_DEFINITION_STEPS)
    """Candidates for the workflow's final output; the first one that succeeded is used."""
    limits: WorkflowLimits = Field(default_factory=WorkflowLimits)


class WorkflowInput(DomainModel):
    input: str = Field(min_length=1, max_length=4000)
    """Untrusted text supplied by the caller."""


class StepStatus(StrEnum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"
    CANCELLED = "cancelled"
    NOT_RUN = "not_run"


class WorkflowStatus(StrEnum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    TIMED_OUT = "timed_out"
    LIMIT_EXCEEDED = "limit_exceeded"


class WorkflowTermination(StrEnum):
    COMPLETED = "completed"
    STEP_FAILED = "step_failed"
    HANDOFF_INVALID = "handoff_invalid"
    NO_OUTPUT = "no_output"
    DEADLINE_EXCEEDED = "deadline_exceeded"
    BUDGET_EXCEEDED = "budget_exceeded"

    @property
    def status(self) -> WorkflowStatus:
        if self is WorkflowTermination.COMPLETED:
            return WorkflowStatus.SUCCEEDED
        if self is WorkflowTermination.DEADLINE_EXCEEDED:
            return WorkflowStatus.TIMED_OUT
        if self is WorkflowTermination.BUDGET_EXCEEDED:
            return WorkflowStatus.LIMIT_EXCEEDED
        return WorkflowStatus.FAILED


class Provenance(DomainModel):
    """Where a piece of data came from. Model output is never trusted."""

    step_id: str
    agent_id: str
    execution_id: str
    trust: Literal["untrusted_model_output"] = "untrusted_model_output"


class Handoff(DomainModel):
    """A record that one step's output was handed to another step."""

    workflow_id: str
    run_id: str
    correlation_id: str | None = None
    source_step: str
    target_step: str
    provenance: Provenance
    payload_bytes: int = Field(ge=0)


class StepResult(DomainModel):
    step_id: str
    agent_id: str
    status: StepStatus
    execution_id: str | None = None
    output: str | None = None
    """Untrusted model output (see ``provenance``)."""
    error: ErrorInfo | None = None
    detail: str | None = None
    """Why a step was skipped or not run (a fixed identifier, never model text)."""
    usage: TokenUsage = Field(default_factory=TokenUsage)
    stats: ExecutionStats | None = None
    elapsed_seconds: float = Field(default=0.0, ge=0)


class WorkflowStats(DomainModel):
    agent_invocations: int = Field(ge=0)
    steps: int = Field(ge=0)
    provider_requests: int = Field(ge=0)
    tool_calls: int = Field(ge=0)
    peak_parallelism: int = Field(ge=0)
    elapsed_seconds: float = Field(ge=0)
    responses_without_usage: int = Field(default=0, ge=0)


class WorkflowResult(DomainModel):
    workflow_id: str
    run_id: str
    correlation_id: str | None = None
    status: WorkflowStatus
    termination: WorkflowTermination
    output: str | None = None
    error: ErrorInfo | None = None
    steps: tuple[StepResult, ...]
    handoffs: tuple[Handoff, ...] = ()
    usage: TokenUsage
    stats: WorkflowStats

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.termination.status is not self.status:
            raise ValueError("termination does not match status")
        if self.status is WorkflowStatus.SUCCEEDED and (self.output is None or self.error):
            raise ValueError("a succeeded workflow needs an output and no error")
        if self.status is not WorkflowStatus.SUCCEEDED and self.error is None:
            raise ValueError("a non-succeeded workflow needs an error")
        return self
