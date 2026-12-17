"""Application services behind the API (no FastAPI imports; reusable and testable)."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from ai_agent_engineering.agents import (
    AgentDefinition,
    AgentExecutor,
    AgentRegistry,
    AgentTask,
    ProviderFactory,
    result_from_report,
)
from ai_agent_engineering.api.mapping import AgentRunPayload
from ai_agent_engineering.api.settings import ApiSettings
from ai_agent_engineering.config import Settings
from ai_agent_engineering.demo import build_demo_environment
from ai_agent_engineering.domain import ErrorCode, ErrorInfo, ExecutionStatus
from ai_agent_engineering.exceptions import (
    ConversationPersistenceError,
    SessionNotFoundError,
)
from ai_agent_engineering.infrastructure import close_provider, create_provider
from ai_agent_engineering.llm import LLMProvider
from ai_agent_engineering.memory import InMemorySessionStore, SessionLeases
from ai_agent_engineering.metrics import MetricsRegistry
from ai_agent_engineering.tasks import TaskManager, TaskOutput
from ai_agent_engineering.tracing import StructuredLogger
from ai_agent_engineering.workflow import (
    WorkflowEngine,
    WorkflowInput,
    WorkflowRegistry,
    WorkflowStatus,
)


@dataclass(slots=True)
class AppServices:
    api_settings: ApiSettings
    agents: AgentRegistry
    workflows: WorkflowRegistry
    executor: AgentExecutor
    engine: WorkflowEngine
    sessions: InMemorySessionStore
    leases: SessionLeases
    tasks: TaskManager
    logger: StructuredLogger
    metrics: MetricsRegistry
    closers: list[Callable[[], Awaitable[None]]] = field(default_factory=list)

    async def shutdown(self) -> int:
        """Cancel and await all tasks, then close providers. Returns tasks that would not stop."""
        stuck = await self.tasks.shutdown(self.api_settings.shutdown_grace_seconds)
        for close in self.closers:
            await close()
        return stuck

    # ---- task bodies (run by the task manager) --------------------------------------

    def agent_work(
        self, agent_id: str, text: str, session_id: str | None, correlation_id: str | None
    ) -> Callable[[], Awaitable[TaskOutput]]:
        async def work() -> TaskOutput:
            if session_id is None:
                result = await self.executor.run(
                    agent_id, AgentTask(task=text), correlation_id=correlation_id
                )
                payload = AgentRunPayload(result=result)
                return TaskOutput(payload, None if _ok(result.status) else result.error)
            try:
                result, turn = await self.executor.run_in_session(
                    agent_id, self.sessions, session_id, text, correlation_id=correlation_id
                )
            except SessionNotFoundError:
                return TaskOutput(failure=_session_error(ErrorCode.SESSION_NOT_FOUND))
            except ConversationPersistenceError as exc:
                definition = self.agents.get(agent_id)
                result = result_from_report(definition, exc.report, correlation_id)
                payload = AgentRunPayload(result=result, session_id=session_id)
                return TaskOutput(payload, _session_error(exc.code))
            payload = AgentRunPayload(
                result=result,
                session_id=session_id,
                session_version=turn.session.version,
                persisted=turn.persisted,
            )
            return TaskOutput(payload, None if _ok(result.status) else result.error)

        return work

    def workflow_work(
        self, workflow_id: str, text: str, correlation_id: str | None
    ) -> Callable[[], Awaitable[TaskOutput]]:
        async def work() -> TaskOutput:
            definition = self.workflows.get(workflow_id)
            result = await self.engine.run(
                definition, WorkflowInput(input=text), correlation_id=correlation_id
            )
            failure = None if result.status is WorkflowStatus.SUCCEEDED else result.error
            return TaskOutput(result, failure)

        return work


def _ok(status: ExecutionStatus) -> bool:
    return status is ExecutionStatus.SUCCEEDED


def _session_error(code: ErrorCode) -> ErrorInfo:
    messages = {
        ErrorCode.SESSION_NOT_FOUND: "The session no longer exists.",
        ErrorCode.SESSION_CONFLICT: "The session changed during execution; the turn was not saved.",
        ErrorCode.SESSION_LIMIT: "The session is full; the turn was not saved.",
    }
    return ErrorInfo(code=code, message=messages.get(code, "The session could not be updated."))


def build_services(
    api_settings: ApiSettings,
    core_settings: Settings | None = None,
    *,
    logger: StructuredLogger | None = None,
    metrics: MetricsRegistry | None = None,
) -> AppServices:
    """Wire the demonstration agents and workflows.

    With the default ``fake`` provider the simulated demo model is used and no
    network or credentials are involved. If the core settings explicitly select
    OpenAI or Anthropic, that provider serves every demonstration agent (this
    path is unverified against the live services).
    """
    core = core_settings or Settings()
    log = logger or StructuredLogger()
    registry = metrics or MetricsRegistry()
    environment = build_demo_environment()
    closers: list[Callable[[], Awaitable[None]]] = []
    if core.llm_provider == "fake":
        provider_factory = _demo_factory()
    else:
        shared = create_provider(core)

        def provider_factory(_definition: AgentDefinition) -> LLMProvider:
            return shared

        closers.append(lambda: close_provider(shared))
    executor = AgentExecutor(environment.agents, provider_factory, logger=log, metrics=registry)
    engine = WorkflowEngine(executor, logger=log, metrics=registry)
    return AppServices(
        api_settings=api_settings,
        agents=environment.agents,
        workflows=environment.workflows,
        executor=executor,
        engine=engine,
        sessions=core.session_store(),
        leases=SessionLeases(),
        tasks=TaskManager(
            max_active=api_settings.max_active_tasks,
            max_queued=api_settings.max_queued_tasks,
            max_stored_results=api_settings.max_stored_results,
            result_ttl_seconds=api_settings.result_ttl_seconds,
            logger=log,
            metrics=registry,
        ),
        logger=log,
        metrics=registry,
        closers=closers,
    )


def _demo_factory() -> ProviderFactory:
    from ai_agent_engineering.demo import demo_provider_for

    return lambda definition: demo_provider_for(definition.provider)


__all__ = ["AppServices", "build_services"]
