"""Bounded in-memory session storage with optimistic concurrency.

Session identifiers are lookup keys, **not** credentials: anyone who can call the
store can read any session. Authenticate and authorize callers elsewhere.

Everything lives in process memory only. Nothing is written to disk. Deleted
and expired sessions are removed from the store's dictionary, but Python gives
no guarantee about when the memory is zeroed or reused, and copies already
handed to callers (snapshots, reports) are outside the store's control.
"""

import asyncio
import re
import secrets
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from ai_agent_engineering.context.structure import group_messages
from ai_agent_engineering.domain import Message, MessageRole
from ai_agent_engineering.domain.base import DomainModel
from ai_agent_engineering.exceptions import (
    ConversationStructureError,
    SessionError,
    SessionExistsError,
    SessionLimitError,
    SessionNotFoundError,
    VersionConflictError,
)

_SESSION_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class SessionSnapshot(DomainModel):
    """An immutable view of a session at one version."""

    session_id: str
    version: int
    messages: tuple[Message, ...]


@runtime_checkable
class SessionStore(Protocol):
    async def create(self, session_id: str | None = None) -> SessionSnapshot: ...

    async def get(self, session_id: str) -> SessionSnapshot: ...

    async def append(
        self, session_id: str, messages: Sequence[Message], *, expected_version: int
    ) -> SessionSnapshot: ...

    async def clear(
        self, session_id: str, *, expected_version: int | None = None
    ) -> SessionSnapshot: ...

    async def delete(self, session_id: str) -> bool: ...


@dataclass(slots=True)
class _Record:
    version: int
    messages: tuple[Message, ...]
    expires_at: float | None


class InMemorySessionStore:
    """Process-local session store.

    * ``max_sessions``: creating beyond it fails (after purging expired sessions);
      no session is ever evicted silently.
    * ``max_messages_per_session``: an append that would exceed it fails and
      changes nothing.
    * ``ttl_seconds``: a session expires this long after its last *write*
      (create, append, clear). Reads do not extend it. ``None`` disables expiry.
    * Writes carry ``expected_version``; a stale version raises
      ``VersionConflictError`` so concurrent executions cannot silently overwrite
      each other. Each write bumps the version by one.
    * Only user, assistant and tool messages are stored; system instructions are
      supplied by the application per request, so stored data can never reach
      the privileged channel. Histories must keep tool calls and results paired.
    """

    def __init__(
        self,
        *,
        max_sessions: int = 1000,
        max_messages_per_session: int = 500,
        ttl_seconds: float | None = 3600.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_sessions < 1 or max_messages_per_session < 1:
            raise ValueError("limits must be at least 1")
        if ttl_seconds is not None and ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        self._max_sessions = max_sessions
        self._max_messages = max_messages_per_session
        self._ttl = ttl_seconds
        self._clock = clock
        self._records: dict[str, _Record] = {}
        self._lock = asyncio.Lock()

    async def count(self) -> int:
        async with self._lock:
            self._purge_expired()
            return len(self._records)

    async def create(self, session_id: str | None = None) -> SessionSnapshot:
        async with self._lock:
            self._purge_expired()
            new_id = session_id if session_id is not None else secrets.token_urlsafe(16)
            _validate_id(new_id)
            if new_id in self._records:
                raise SessionExistsError("session already exists")
            if len(self._records) >= self._max_sessions:
                raise SessionLimitError("the maximum number of sessions is reached")
            record = _Record(version=0, messages=(), expires_at=self._expiry())
            self._records[new_id] = record
            return _snapshot(new_id, record)

    async def get(self, session_id: str) -> SessionSnapshot:
        async with self._lock:
            return _snapshot(session_id, self._require(session_id))

    async def append(
        self, session_id: str, messages: Sequence[Message], *, expected_version: int
    ) -> SessionSnapshot:
        async with self._lock:
            record = self._require(session_id)
            self._check_version(record, expected_version)
            if not messages:
                raise SessionError("nothing to append")
            if any(m.role is MessageRole.SYSTEM for m in messages):
                raise SessionError("system messages are not stored in sessions")
            combined = (*record.messages, *messages)
            if len(combined) > self._max_messages:
                raise SessionLimitError("the session message limit would be exceeded")
            try:
                group_messages(combined)
            except ConversationStructureError as exc:
                raise SessionError(exc.message) from None
            record.messages = combined
            return self._touch(session_id, record)

    async def clear(
        self, session_id: str, *, expected_version: int | None = None
    ) -> SessionSnapshot:
        """Remove all messages but keep the session. Bumps the version."""
        async with self._lock:
            record = self._require(session_id)
            if expected_version is not None:
                self._check_version(record, expected_version)
            record.messages = ()
            return self._touch(session_id, record)

    async def delete(self, session_id: str) -> bool:
        """Remove the session. Returns False if it did not exist (or had expired)."""
        async with self._lock:
            self._purge_expired()
            return self._records.pop(session_id, None) is not None

    def _require(self, session_id: str) -> _Record:
        self._purge_expired()
        record = self._records.get(session_id)
        if record is None:
            raise SessionNotFoundError("session not found or expired")
        return record

    def _purge_expired(self) -> None:
        now = self._clock()
        expired = [
            k for k, r in self._records.items() if r.expires_at is not None and r.expires_at <= now
        ]
        for key in expired:
            del self._records[key]

    def _expiry(self) -> float | None:
        return None if self._ttl is None else self._clock() + self._ttl

    def _touch(self, session_id: str, record: _Record) -> SessionSnapshot:
        record.version += 1
        record.expires_at = self._expiry()
        return _snapshot(session_id, record)

    @staticmethod
    def _check_version(record: _Record, expected_version: int) -> None:
        if record.version != expected_version:
            raise VersionConflictError(
                "the session was modified by another execution",
                details={"expected": str(expected_version), "actual": str(record.version)},
            )


def _validate_id(session_id: str) -> None:
    if not _SESSION_ID.fullmatch(session_id):
        raise SessionError("session ids must match [A-Za-z0-9_-]{1,64}")


def _snapshot(session_id: str, record: _Record) -> SessionSnapshot:
    return SessionSnapshot(session_id=session_id, version=record.version, messages=record.messages)
