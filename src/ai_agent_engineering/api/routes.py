"""HTTP routes. Handlers translate between HTTP and the service layer only."""

from collections.abc import Awaitable, Callable
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Path, Request, Response, status
from fastapi.responses import PlainTextResponse

from ai_agent_engineering.api import mapping
from ai_agent_engineering.api import models as api
from ai_agent_engineering.api.errors import ApiError
from ai_agent_engineering.api.services import AppServices
from ai_agent_engineering.exceptions import (
    SessionBusyError,
    SessionLimitError,
    SessionNotFoundError,
    TaskCapacityError,
    TaskNotFoundError,
    UnknownIdentifierError,
)
from ai_agent_engineering.tasks import TaskOutput, TaskSnapshot

_ERRORS = {
    401: {"model": api.ErrorResponse, "description": "Missing or invalid API token."},
    422: {"model": api.ErrorResponse, "description": "Invalid request."},
    413: {"model": api.ErrorResponse, "description": "Request body too large."},
}
SessionId = Annotated[str, Path(pattern=api.SESSION_ID_PATTERN)]
TaskId = Annotated[str, Path(max_length=64)]


def get_services(request: Request) -> AppServices:
    services = getattr(request.app.state, "services", None)
    if not isinstance(services, AppServices):
        raise ApiError(503, "unavailable", "The service is not ready.")
    return services


Services = Annotated[AppServices, Depends(get_services)]


def _request_id(request: Request) -> str | None:
    value = getattr(request.state, "request_id", None)
    return value if isinstance(value, str) else None


def public_router() -> APIRouter:
    router = APIRouter(tags=["health"])

    @router.get("/health", response_model=api.HealthResponse, summary="Liveness")
    async def health() -> api.HealthResponse:
        return api.HealthResponse()

    @router.get(
        "/ready",
        response_model=api.ReadyResponse,
        responses={503: {"model": api.ReadyResponse}},
        summary="Readiness",
    )
    async def ready(request: Request, response: Response) -> api.ReadyResponse:
        if getattr(request.app.state, "ready", False):
            return api.ReadyResponse(status="ready")
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return api.ReadyResponse(status="not_ready")

    return router


def v1_router(authenticate: Callable[..., Awaitable[None]]) -> APIRouter:
    router = APIRouter(
        prefix="/api/v1",
        dependencies=[Depends(authenticate)],
        responses=_ERRORS,  # type: ignore[arg-type]
    )

    @router.get("/agents", response_model=api.AgentList, tags=["agents"])
    async def list_agents(services: Services) -> api.AgentList:
        return api.AgentList(agents=[mapping.agent_info(a) for a in services.agents.list()])

    @router.get("/workflows", response_model=api.WorkflowList, tags=["workflows"])
    async def list_workflows(services: Services) -> api.WorkflowList:
        return api.WorkflowList(
            workflows=[mapping.workflow_info(w) for w in services.workflows.list()]
        )

    @router.get(
        "/metrics",
        response_model=dict[str, Any],
        tags=["operations"],
        summary="Application metrics (JSON; requires the API token)",
    )
    async def metrics_json(services: Services) -> dict[str, Any]:
        return services.metrics.snapshot()

    @router.get(
        "/metrics/prometheus",
        response_class=PlainTextResponse,
        tags=["operations"],
        summary="Application metrics in Prometheus text format (requires the API token)",
    )
    async def metrics_prometheus(services: Services) -> PlainTextResponse:
        return PlainTextResponse(
            services.metrics.render_prometheus(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    # ---- sessions -------------------------------------------------------------------

    @router.post(
        "/sessions",
        status_code=status.HTTP_201_CREATED,
        response_model=api.SessionInfo,
        responses={429: {"model": api.ErrorResponse, "description": "Session capacity reached."}},
        tags=["sessions"],
    )
    async def create_session(services: Services) -> api.SessionInfo:
        try:
            snapshot = await services.sessions.create()
        except SessionLimitError:
            raise ApiError(
                429, "session_capacity_exceeded", "No more sessions can be created."
            ) from None
        return api.SessionInfo(
            session_id=snapshot.session_id, version=snapshot.version, message_count=0
        )

    @router.get(
        "/sessions/{session_id}",
        response_model=api.SessionInfo,
        responses={404: {"model": api.ErrorResponse}},
        tags=["sessions"],
    )
    async def get_session(session_id: SessionId, services: Services) -> api.SessionInfo:
        try:
            snapshot = await services.sessions.get(session_id)
        except SessionNotFoundError:
            raise ApiError(404, "session_not_found", "The session was not found.") from None
        return api.SessionInfo(
            session_id=snapshot.session_id,
            version=snapshot.version,
            message_count=len(snapshot.messages),
        )

    @router.delete(
        "/sessions/{session_id}",
        status_code=status.HTTP_204_NO_CONTENT,
        responses={404: {"model": api.ErrorResponse}},
        tags=["sessions"],
    )
    async def delete_session(session_id: SessionId, services: Services) -> Response:
        if not await services.sessions.delete(session_id):
            raise ApiError(404, "session_not_found", "The session was not found.")
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    # ---- execution (asynchronous: 202 + task id) --------------------------------------

    @router.post(
        "/agents/{agent_id}/run",
        status_code=status.HTTP_202_ACCEPTED,
        response_model=api.TaskAccepted,
        responses={
            404: {"model": api.ErrorResponse, "description": "Unknown agent or session."},
            409: {"model": api.ErrorResponse, "description": "The session is in use."},
            429: {"model": api.ErrorResponse, "description": "Task capacity reached."},
        },
        tags=["agents"],
    )
    async def run_agent(
        agent_id: Annotated[str, Path(pattern=r"^[a-z][a-z0-9_-]{0,47}$")],
        body: api.RunAgentRequest,
        request: Request,
        response: Response,
        services: Services,
    ) -> api.TaskAccepted:
        try:
            services.agents.get(agent_id)
        except UnknownIdentifierError:
            raise ApiError(404, "agent_not_found", "The agent was not found.") from None
        session_id = body.session_id
        if session_id is not None:
            try:
                await services.sessions.get(session_id)
                services.leases.acquire(session_id)  # reject a second writer before any work starts
            except SessionNotFoundError:
                raise ApiError(404, "session_not_found", "The session was not found.") from None
            except SessionBusyError:
                raise ApiError(
                    409, "session_busy", "Another execution is using this session."
                ) from None

        def release(_snapshot: TaskSnapshot) -> None:
            if session_id is not None:
                services.leases.release(session_id)

        return _submit(
            services,
            response,
            "agent",
            services.agent_work(agent_id, body.input, session_id, _request_id(request)),
            _request_id(request),
            release if session_id is not None else None,
            session_id,
        )

    @router.post(
        "/workflows/{workflow_id}/run",
        status_code=status.HTTP_202_ACCEPTED,
        response_model=api.TaskAccepted,
        responses={
            404: {"model": api.ErrorResponse, "description": "Unknown workflow."},
            429: {"model": api.ErrorResponse, "description": "Task capacity reached."},
        },
        tags=["workflows"],
    )
    async def run_workflow(
        workflow_id: Annotated[str, Path(pattern=r"^[a-z][a-z0-9_-]{0,47}$")],
        body: api.RunWorkflowRequest,
        request: Request,
        response: Response,
        services: Services,
    ) -> api.TaskAccepted:
        try:
            services.workflows.get(workflow_id)
        except UnknownIdentifierError:
            raise ApiError(404, "workflow_not_found", "The workflow was not found.") from None
        return _submit(
            services,
            response,
            "workflow",
            services.workflow_work(workflow_id, body.input, _request_id(request)),
            _request_id(request),
            None,
            None,
        )

    # ---- tasks ----------------------------------------------------------------------

    @router.get(
        "/tasks/{task_id}",
        response_model=api.TaskResponse,
        responses={404: {"model": api.ErrorResponse}},
        tags=["tasks"],
    )
    async def get_task(task_id: TaskId, services: Services) -> api.TaskResponse:
        try:
            return mapping.task(services.tasks.get(task_id))
        except TaskNotFoundError:
            raise ApiError(
                404, "task_not_found", "The task was not found or has expired."
            ) from None

    @router.post(
        "/tasks/{task_id}/cancel",
        response_model=api.TaskResponse,
        responses={404: {"model": api.ErrorResponse}},
        tags=["tasks"],
        summary="Cancel a task (a finished task is returned unchanged)",
    )
    async def cancel_task(task_id: TaskId, services: Services) -> api.TaskResponse:
        try:
            return mapping.task(await services.tasks.cancel(task_id))
        except TaskNotFoundError:
            raise ApiError(
                404, "task_not_found", "The task was not found or has expired."
            ) from None

    return router


def _submit(
    services: AppServices,
    response: Response,
    kind: str,
    work: Callable[[], Awaitable[TaskOutput]],
    request_id: str | None,
    on_finish: Callable[[TaskSnapshot], None] | None,
    session_id: str | None,
) -> api.TaskAccepted:
    try:
        snapshot = services.tasks.submit(
            kind,
            work,
            correlation_id=request_id,
            on_finish=on_finish,
        )
    except TaskCapacityError:
        if session_id is not None:
            services.leases.release(session_id)
        raise ApiError(
            429,
            "task_capacity_exceeded",
            "Too many tasks are queued.",
            headers={"Retry-After": "1"},
        ) from None
    response.headers["Location"] = f"/api/v1/tasks/{snapshot.task_id}"
    return api.TaskAccepted(
        task_id=snapshot.task_id, kind=snapshot.kind, status=snapshot.status.value
    )
