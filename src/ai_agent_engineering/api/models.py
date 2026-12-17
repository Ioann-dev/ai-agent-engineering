"""Public request and response models.

These are deliberately separate from the domain models. Public responses never
contain transcripts, tool arguments or results, provider state, system
instructions, approval arguments, or exception text. Requests reject unknown
fields, so clients cannot smuggle in system prompts, tools, limits, providers
or credentials.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

SESSION_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"


class _Public(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ErrorBody(_Public):
    code: str = Field(examples=["session_not_found"])
    message: str
    request_id: str | None = None


class ErrorResponse(_Public):
    error: ErrorBody


class HealthResponse(_Public):
    status: Literal["ok"] = "ok"


class ReadyResponse(_Public):
    status: Literal["ready", "not_ready"]


class AgentInfo(_Public):
    id: str
    name: str
    description: str
    allowed_tools: list[str]


class AgentList(_Public):
    agents: list[AgentInfo]


class WorkflowStepInfo(_Public):
    id: str
    agent_id: str
    depends_on: list[str]


class WorkflowInfo(_Public):
    id: str
    name: str
    description: str
    steps: list[WorkflowStepInfo]


class WorkflowList(_Public):
    workflows: list[WorkflowInfo]


class SessionInfo(_Public):
    """Session metadata only. History is never returned. A session id is not a credential."""

    session_id: str
    version: int
    message_count: int


class RunAgentRequest(_Public):
    input: str = Field(min_length=1, max_length=4000, description="Untrusted user text.")
    session_id: str | None = Field(
        default=None,
        pattern=SESSION_ID_PATTERN,
        description="Continue this session. Only one execution may use a session at a time.",
    )


class RunWorkflowRequest(_Public):
    input: str = Field(min_length=1, max_length=4000, description="Untrusted workflow input text.")


TaskStatusLiteral = Literal["pending", "running", "succeeded", "failed", "cancelled"]


class TaskAccepted(_Public):
    task_id: str
    kind: str
    status: TaskStatusLiteral


class UsageInfo(_Public):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class PublicError(_Public):
    code: str
    message: str
    retryable: bool = False


class AgentStatsInfo(_Public):
    steps: int
    provider_requests: int
    provider_retries: int
    tool_calls_attempted: int
    tool_calls_succeeded: int
    tool_calls_failed: int
    tool_calls_denied: int
    elapsed_seconds: float


class SessionRef(_Public):
    session_id: str
    version: int
    persisted: bool


class AgentRunResult(_Public):
    result_type: Literal["agent"] = "agent"
    agent_id: str
    status: str
    termination_reason: str
    output: str | None = Field(default=None, description="Model-generated, untrusted text.")
    error: PublicError | None = None
    usage: UsageInfo
    stats: AgentStatsInfo
    session: SessionRef | None = None


class StepInfo(_Public):
    step_id: str
    agent_id: str
    status: str
    detail: str | None = None
    output: str | None = Field(default=None, description="Model-generated, untrusted text.")
    error: PublicError | None = None
    usage: UsageInfo


class HandoffInfo(_Public):
    source_step: str
    target_step: str
    payload_bytes: int


class WorkflowStatsInfo(_Public):
    agent_invocations: int
    steps: int
    provider_requests: int
    tool_calls: int
    peak_parallelism: int
    elapsed_seconds: float


class WorkflowRunResult(_Public):
    result_type: Literal["workflow"] = "workflow"
    workflow_id: str
    status: str
    termination: str
    output: str | None = Field(default=None, description="Model-generated, untrusted text.")
    error: PublicError | None = None
    steps: list[StepInfo]
    handoffs: list[HandoffInfo]
    usage: UsageInfo
    stats: WorkflowStatsInfo


class TaskResponse(_Public):
    task_id: str
    kind: str
    status: TaskStatusLiteral
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    request_id: str | None = Field(
        default=None, description="Correlation id of the submitting request."
    )
    result: AgentRunResult | WorkflowRunResult | None = None
    error: PublicError | None = None
