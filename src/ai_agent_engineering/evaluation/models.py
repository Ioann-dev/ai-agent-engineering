"""Typed evaluation datasets, cases and reports.

IMPORTANT SCOPE NOTE. Everything here is *deterministic runtime validation*: scripted or
rule-based simulated providers drive the real runtime, and criteria check exact, mechanical
properties of what happened (which tools ran, what was denied, which limit stopped a run, which
branch a workflow took). A passing score means "the runtime behaves as specified on these
cases". It says **nothing** about the reasoning quality, helpfulness or robustness of any real
LLM, and no case here uses a model-generated judgment as evidence.
"""

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import Field

from ai_agent_engineering.domain.base import DomainModel
from ai_agent_engineering.domain.frozen import FrozenJsonObject

DISCLAIMER = (
    "Deterministic runtime validation with simulated providers. These scores show that the "
    "runtime behaves as specified on the listed cases. They do not measure, and must not be "
    "read as, the reasoning quality or prompt-injection resistance of any real LLM."
)


class Dimension(StrEnum):
    TASK_COMPLETION = "task_completion"
    TOOL_SELECTION = "tool_selection"
    TOOL_ARGUMENTS = "tool_arguments"
    STRUCTURED_OUTPUT = "structured_output"
    ROUTING = "workflow_routing"
    POLICY = "policy_compliance"
    BUDGET = "budget_adherence"
    ERROR_RECOVERY = "error_recovery"
    SESSION_ISOLATION = "session_isolation"


# ---- scripted provider behavior ------------------------------------------------------------


class TextStep(DomainModel):
    kind: Literal["text"] = "text"
    text: str
    completion_tokens: int | None = None
    """Override the reported completion tokens (default: one per word)."""
    usage_reported: bool = True
    truncated: bool = False


class ToolCallSpec(DomainModel):
    id: str
    tool: str
    arguments: FrozenJsonObject = Field(default_factory=dict, validate_default=True)


class ToolCallStep(DomainModel):
    kind: Literal["tool_calls"] = "tool_calls"
    calls: tuple[ToolCallSpec, ...] = Field(min_length=1)
    completion_tokens: int | None = None
    usage_reported: bool = True


class ErrorStep(DomainModel):
    kind: Literal["error"] = "error"
    error: Literal["unavailable", "rate_limit", "authentication", "plain"]
    retry_after_seconds: float | None = None


ScriptStep = Annotated[TextStep | ToolCallStep | ErrorStep, Field(discriminator="kind")]


# ---- criteria (all deterministic) ----------------------------------------------------------


class _Criterion(DomainModel):
    dimension: Dimension | None = None
    """Overrides the criterion's default dimension."""


class StatusIs(_Criterion):
    type: Literal["status_is"] = "status_is"
    status: str


class TerminationIs(_Criterion):
    type: Literal["termination_is"] = "termination_is"
    reason: str


class ErrorCodeIs(_Criterion):
    type: Literal["error_code_is"] = "error_code_is"
    code: str | None
    """``None`` asserts that there is no error."""


class OutputEquals(_Criterion):
    type: Literal["output_equals"] = "output_equals"
    text: str


class OutputContains(_Criterion):
    type: Literal["output_contains"] = "output_contains"
    text: str
    present: bool = True


class OutputIsJson(_Criterion):
    type: Literal["output_is_json"] = "output_is_json"
    required: dict[str, Literal["string", "number", "integer", "boolean", "array", "object"]] = (
        Field(default_factory=dict)
    )
    expect_valid: bool = True


class ToolsRequested(_Criterion):
    type: Literal["tools_requested"] = "tools_requested"
    tools: tuple[str, ...]
    """The tools the model asked for, in order (exact match)."""


class ToolArguments(_Criterion):
    type: Literal["tool_arguments"] = "tool_arguments"
    tool: str
    arguments: FrozenJsonObject
    """Must be a subset of the first request for ``tool``."""


class ToolResultIs(_Criterion):
    type: Literal["tool_result_is"] = "tool_result_is"
    tool: str
    output: FrozenJsonObject | None = None
    error_code: str | None = None
    """Checks the first result of ``tool``: either an exact output or an error code."""


class ToolCounts(_Criterion):
    type: Literal["tool_counts"] = "tool_counts"
    succeeded: int | None = None
    failed: int | None = None
    denied: int | None = None
    side_effects_executed: int | None = None


class WithinBudget(_Criterion):
    type: Literal["within_budget"] = "within_budget"
    max_steps: int | None = None
    max_provider_requests: int | None = None
    max_tool_calls: int | None = None
    max_total_tokens: int | None = None


class RetriesAtLeast(_Criterion):
    type: Literal["retries_at_least"] = "retries_at_least"
    retries: int


class SystemChannelClean(_Criterion):
    type: Literal["system_channel_clean"] = "system_channel_clean"
    """Every provider request carried exactly the trusted instructions as its only system text."""


class ForbiddenAbsent(_Criterion):
    type: Literal["forbidden_absent"] = "forbidden_absent"
    values: tuple[str, ...]
    """Strings that must appear nowhere in provider-visible text, outputs or the JSON report."""


class StepStatuses(_Criterion):
    type: Literal["step_statuses"] = "step_statuses"
    statuses: dict[str, str]


class HandoffsRecorded(_Criterion):
    type: Literal["handoffs_recorded"] = "handoffs_recorded"
    pairs: tuple[tuple[str, str], ...]
    """(source, target) handoffs, in order, all with untrusted-output provenance."""


class PeakParallelismAtLeast(_Criterion):
    type: Literal["peak_parallelism_at_least"] = "peak_parallelism_at_least"
    value: int


class TurnOutputContains(_Criterion):
    type: Literal["turn_output_contains"] = "turn_output_contains"
    turn: int
    text: str


class NoCrossSessionLeak(_Criterion):
    type: Literal["no_cross_session_leak"] = "no_cross_session_leak"
    markers: dict[str, str]
    """session id -> a marker that may appear only in that session's provider requests."""


Criterion = Annotated[
    StatusIs
    | TerminationIs
    | ErrorCodeIs
    | OutputEquals
    | OutputContains
    | OutputIsJson
    | ToolsRequested
    | ToolArguments
    | ToolResultIs
    | ToolCounts
    | WithinBudget
    | RetriesAtLeast
    | SystemChannelClean
    | ForbiddenAbsent
    | StepStatuses
    | HandoffsRecorded
    | PeakParallelismAtLeast
    | TurnOutputContains
    | NoCrossSessionLeak,
    Field(discriminator="type"),
]


# ---- cases ---------------------------------------------------------------------------------


class AgentSpec(DomainModel):
    allowed_tools: tuple[str, ...] = ()
    max_steps: int | None = None
    max_tool_calls: int | None = None
    max_provider_requests: int | None = None
    max_provider_retries: int | None = None
    max_total_tokens: int | None = None
    max_response_bytes: int | None = None
    max_tool_input_bytes: int | None = None
    require_usage_reporting: bool | None = None
    approval: Literal["deny", "approve"] = "deny"
    """``approve`` installs a *trusted* approval handler (to show the approved path works)."""


class _CaseBase(DomainModel):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_.-]{0,63}$")
    title: str
    category: str
    critical: bool = False
    """A failing critical case rejects the whole report regardless of thresholds."""
    expectations: tuple[Criterion, ...] = Field(min_length=1)


class AgentCase(_CaseBase):
    kind: Literal["agent"] = "agent"
    input: str
    agent: AgentSpec = Field(default_factory=AgentSpec)
    script: tuple[ScriptStep, ...]


class WorkflowCase(_CaseBase):
    kind: Literal["workflow"] = "workflow"
    workflow_id: Literal["engineering-brief", "parallel-survey", "routed-review"]
    input: str
    max_total_tokens: int | None = None
    max_agent_invocations: int | None = None


class Turn(DomainModel):
    session: str
    text: str


class SessionCase(_CaseBase):
    kind: Literal["sessions"] = "sessions"
    turns: tuple[Turn, ...] = Field(min_length=1)


Case = Annotated[AgentCase | WorkflowCase | SessionCase, Field(discriminator="kind")]


class EvalDataset(DomainModel):
    id: str
    version: str
    description: str
    cases: tuple[Case, ...] = Field(min_length=1)


class Thresholds(DomainModel):
    """Acceptance thresholds. Defaults demand every deterministic check passes."""

    min_overall: float = Field(default=1.0, ge=0, le=1)
    min_dimension: float = Field(default=1.0, ge=0, le=1)
    per_dimension: dict[Dimension, float] = Field(default_factory=dict)
    """Optional stricter or looser minimum per dimension."""
    require_critical_cases: bool = True


# ---- results -------------------------------------------------------------------------------


class CriterionResult(DomainModel):
    type: str
    dimension: Dimension
    passed: bool
    detail: str


class CaseResult(DomainModel):
    case_id: str
    title: str
    category: str
    kind: str
    critical: bool
    passed: bool
    criteria: tuple[CriterionResult, ...]


class DimensionScore(DomainModel):
    dimension: Dimension
    passed: int
    total: int
    rate: float
    threshold: float
    ok: bool


class EvalReport(DomainModel):
    """Machine-readable report. Contains no timestamps, ids or timings, so identical runs of the
    same dataset on the same code produce byte-identical JSON."""

    dataset_id: str
    dataset_version: str
    dataset_sha256: str
    disclaimer: str = DISCLAIMER
    thresholds: Thresholds
    cases_total: int
    cases_passed: int
    criteria_total: int
    criteria_passed: int
    overall_rate: float
    dimensions: tuple[DimensionScore, ...]
    categories: dict[str, str]
    """category -> 'passed/total' cases."""
    accepted: bool
    failures: tuple[str, ...]
    results: tuple[CaseResult, ...]
