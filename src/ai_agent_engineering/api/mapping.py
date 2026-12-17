"""Domain -> public model conversion. The only place internal objects become API output."""

from pydantic import BaseModel

from ai_agent_engineering.agents import AgentDefinition, AgentResult
from ai_agent_engineering.api import models as api
from ai_agent_engineering.domain import ErrorInfo, ExecutionStats, TokenUsage
from ai_agent_engineering.tasks import TaskSnapshot
from ai_agent_engineering.workflow import WorkflowDefinition, WorkflowResult


class AgentRunPayload(BaseModel):
    """What an agent task stores: the result plus the session outcome (internal)."""

    result: AgentResult
    session_id: str | None = None
    session_version: int | None = None
    persisted: bool = False


def usage(value: TokenUsage) -> api.UsageInfo:
    return api.UsageInfo(
        prompt_tokens=value.prompt_tokens,
        completion_tokens=value.completion_tokens,
        total_tokens=value.total_tokens,
    )


def error(value: ErrorInfo | None) -> api.PublicError | None:
    if value is None:
        return None
    return api.PublicError(code=value.code.value, message=value.message, retryable=value.retryable)


def agent_stats(stats: ExecutionStats) -> api.AgentStatsInfo:
    return api.AgentStatsInfo(
        steps=stats.steps,
        provider_requests=stats.provider_requests,
        provider_retries=stats.provider_retries,
        tool_calls_attempted=stats.tool_calls_attempted,
        tool_calls_succeeded=stats.tool_calls_succeeded,
        tool_calls_failed=stats.tool_calls_failed,
        tool_calls_denied=stats.tool_calls_denied,
        elapsed_seconds=stats.elapsed_seconds,
    )


def agent_info(definition: AgentDefinition) -> api.AgentInfo:
    # System instructions, limits and provider keys are intentionally not exposed.
    return api.AgentInfo(
        id=definition.id,
        name=definition.name,
        description=definition.description,
        allowed_tools=list(definition.allowed_tools),
    )


def workflow_info(definition: WorkflowDefinition) -> api.WorkflowInfo:
    return api.WorkflowInfo(
        id=definition.id,
        name=definition.name,
        description=definition.description,
        steps=[
            api.WorkflowStepInfo(id=s.id, agent_id=s.agent_id, depends_on=list(s.depends_on))
            for s in definition.steps
        ],
    )


def agent_result(payload: AgentRunPayload) -> api.AgentRunResult:
    result = payload.result
    session = (
        api.SessionRef(
            session_id=payload.session_id,
            version=payload.session_version or 0,
            persisted=payload.persisted,
        )
        if payload.session_id is not None
        else None
    )
    return api.AgentRunResult(
        agent_id=result.agent_id,
        status=result.status.value,
        termination_reason=result.termination_reason.value,
        output=result.output,
        error=error(result.error),
        usage=usage(result.usage),
        stats=agent_stats(result.stats),
        session=session,
    )


def workflow_result(result: WorkflowResult) -> api.WorkflowRunResult:
    return api.WorkflowRunResult(
        workflow_id=result.workflow_id,
        status=result.status.value,
        termination=result.termination.value,
        output=result.output,
        error=error(result.error),
        steps=[
            api.StepInfo(
                step_id=s.step_id,
                agent_id=s.agent_id,
                status=s.status.value,
                detail=s.detail,
                output=s.output,
                error=error(s.error),
                usage=usage(s.usage),
            )
            for s in result.steps
        ],
        handoffs=[
            api.HandoffInfo(
                source_step=h.source_step, target_step=h.target_step, payload_bytes=h.payload_bytes
            )
            for h in result.handoffs
        ],
        usage=usage(result.usage),
        stats=api.WorkflowStatsInfo(
            agent_invocations=result.stats.agent_invocations,
            steps=result.stats.steps,
            provider_requests=result.stats.provider_requests,
            tool_calls=result.stats.tool_calls,
            peak_parallelism=result.stats.peak_parallelism,
            elapsed_seconds=result.stats.elapsed_seconds,
        ),
    )


def task(snapshot: TaskSnapshot) -> api.TaskResponse:
    payload = snapshot.result
    mapped: api.AgentRunResult | api.WorkflowRunResult | None = None
    if isinstance(payload, AgentRunPayload):
        mapped = agent_result(payload)
    elif isinstance(payload, WorkflowResult):
        mapped = workflow_result(payload)
    return api.TaskResponse(
        task_id=snapshot.task_id,
        kind=snapshot.kind,
        status=snapshot.status.value,
        created_at=snapshot.created_at,
        started_at=snapshot.started_at,
        finished_at=snapshot.finished_at,
        request_id=snapshot.correlation_id,
        result=mapped,
        error=error(snapshot.error),
    )
