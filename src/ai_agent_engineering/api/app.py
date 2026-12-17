"""FastAPI application factory.

Single-tenant, trusted-operator API: one server-configured bearer token grants
full access. It is not a multi-tenant authorization system, and session ids are
lookup keys, not credentials. Bind it to localhost only.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from ai_agent_engineering import __version__
from ai_agent_engineering.api.errors import install_error_handlers
from ai_agent_engineering.api.guards import AuthFailureTracker, InFlightCounter, TokenBucketLimiter
from ai_agent_engineering.api.middleware import (
    AdmissionMiddleware,
    BodyLimitMiddleware,
    RequestContextMiddleware,
)
from ai_agent_engineering.api.routes import public_router, v1_router
from ai_agent_engineering.api.security import make_authenticator
from ai_agent_engineering.api.services import AppServices, build_services
from ai_agent_engineering.api.settings import ApiSettings, load_api_settings
from ai_agent_engineering.config import Settings
from ai_agent_engineering.metrics import MetricsRegistry
from ai_agent_engineering.tracing import StructuredLogger


def create_app(
    api_settings: ApiSettings | None = None,
    *,
    core_settings: Settings | None = None,
    services: AppServices | None = None,
    metrics: MetricsRegistry | None = None,
) -> FastAPI:
    """Build the application.

    ``services`` lets tests or trusted embedding code supply preconfigured
    components; by default the offline demonstration environment is used. The
    services are created on startup and torn down on shutdown (lifespan), so
    run the app under an ASGI server or enter ``app.router.lifespan_context``.
    """
    settings = api_settings or load_api_settings()
    logger = StructuredLogger()
    registry = metrics or (services.metrics if services is not None else MetricsRegistry())
    limiter = (
        TokenBucketLimiter(
            per_minute=settings.rate_limit_per_minute,
            burst=settings.rate_limit_burst,
            max_clients=settings.max_tracked_clients,
        )
        if settings.rate_limit_per_minute > 0
        else None
    )
    tracker = (
        AuthFailureTracker(
            limit=settings.auth_failure_limit,
            window_seconds=settings.auth_failure_window_seconds,
            max_clients=settings.max_tracked_clients,
        )
        if settings.auth_failure_limit > 0
        else None
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.ready = False
        active = services or build_services(
            settings, core_settings, logger=logger, metrics=registry
        )
        app.state.services = active
        app.state.ready = True
        logger.log("service_started")
        try:
            yield
        finally:
            app.state.ready = False
            stuck = await active.shutdown()
            logger.log("service_stopped", count=stuck)

    docs = settings.docs_enabled
    app = FastAPI(
        title="ai-agent-engineering API",
        version=__version__,
        summary="Single-tenant, trusted-operator API for the demonstration agents and workflows.",
        description=(
            "Authenticate with `Authorization: Bearer <token>`. This API is **not** multi-tenant: "
            "the token grants full access, and session ids are not credentials. Execution "
            "endpoints return `202` with a task id; poll `GET /api/v1/tasks/{task_id}`."
        ),
        lifespan=lifespan,
        docs_url="/docs" if docs else None,
        redoc_url="/redoc" if docs else None,
        openapi_url="/openapi.json" if docs else None,
    )
    install_error_handlers(app)
    app.include_router(public_router())
    app.include_router(v1_router(make_authenticator(settings.token, tracker, registry)))
    app.state.ready = False
    # Last added = outermost: request context wraps the body limit, so 413s are logged too.
    app.add_middleware(BodyLimitMiddleware, max_bytes=settings.max_body_bytes)
    app.add_middleware(
        AdmissionMiddleware,
        in_flight=InFlightCounter(settings.max_in_flight_requests),
        limiter=limiter,
        metrics=registry,
    )
    app.add_middleware(RequestContextMiddleware, logger=logger, metrics=registry)

    def collect_task_gauges(target: MetricsRegistry) -> None:
        active = getattr(app.state, "services", None)
        if active is None:
            return
        stats = active.tasks.stats()
        target.set_gauge("tasks_active", stats.pending, state="pending")
        target.set_gauge("tasks_active", stats.running, state="running")
        target.set_gauge("task_queue_utilization", active.tasks.utilization())

    registry.add_collector(collect_task_gauges)
    return app
