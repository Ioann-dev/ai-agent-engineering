"""Multi-turn conversations: a runtime plus a session store.

Flow per turn: read a snapshot (remember its version), build the request from
the trusted system prompt + stored history + the new user message, execute,
and -- only if the execution *succeeded* -- append the new messages with
``expected_version``. A concurrent turn on the same session therefore causes an
explicit ``ConversationPersistenceError`` instead of a silent overwrite.

Failed, limited, denied or cancelled executions are not stored, because their
transcripts can end in unanswered tool calls that providers reject.
"""

from dataclasses import dataclass

from ai_agent_engineering.domain import (
    AgentRequest,
    ExecutionContext,
    ExecutionLimits,
    ExecutionReport,
    ExecutionStatus,
    Message,
)
from ai_agent_engineering.exceptions import ConversationPersistenceError, SessionError
from ai_agent_engineering.memory.store import SessionSnapshot, SessionStore
from ai_agent_engineering.runtime import AgentRuntime


@dataclass(frozen=True, slots=True)
class ConversationTurn:
    report: ExecutionReport
    persisted: bool
    session: SessionSnapshot
    """The session after the turn (unchanged if the turn was not persisted)."""


class ConversationRunner:
    """Runs user turns against a session.

    ``system_prompt`` is trusted application text. It is sent with every request
    and never stored in the session; user and tool data is never placed in it.
    """

    def __init__(
        self, runtime: AgentRuntime, store: SessionStore, *, system_prompt: str | None = None
    ) -> None:
        self._runtime = runtime
        self._store = store
        self._system = (Message.system(system_prompt),) if system_prompt else ()

    async def send(
        self,
        session_id: str,
        user_text: str,
        *,
        limits: ExecutionLimits | None = None,
    ) -> ConversationTurn:
        snapshot = await self._store.get(session_id)
        prefix = (*self._system, *snapshot.messages)
        request = AgentRequest(
            messages=(*prefix, Message.user(user_text)),
            context=ExecutionContext(limits=limits or ExecutionLimits()),
        )
        report = await self._runtime.execute(request)
        if report.status is not ExecutionStatus.SUCCEEDED:
            return ConversationTurn(report, persisted=False, session=snapshot)
        try:
            updated = await self._store.append(
                session_id, report.transcript[len(prefix) :], expected_version=snapshot.version
            )
        except SessionError as exc:
            raise ConversationPersistenceError(
                "the turn completed but could not be stored", report=report, cause_code=exc.code
            ) from None
        return ConversationTurn(report, persisted=True, session=updated)
