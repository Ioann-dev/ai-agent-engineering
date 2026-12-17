"""Per-session execution leases.

A lease marks a session as having an active execution so a second writer can be
rejected *before* it starts doing work. Leases are in-memory bookkeeping on one
event loop; the version check in the session store remains the safety net.
"""

from ai_agent_engineering.exceptions import SessionBusyError


class SessionLeases:
    def __init__(self) -> None:
        self._held: set[str] = set()

    def acquire(self, session_id: str) -> None:
        """Take the lease or raise ``SessionBusyError``. Synchronous, so atomic on one loop."""
        if session_id in self._held:
            raise SessionBusyError("another execution is already using this session")
        self._held.add(session_id)

    def release(self, session_id: str) -> None:
        self._held.discard(session_id)

    def is_held(self, session_id: str) -> bool:
        return session_id in self._held

    def __len__(self) -> int:
        return len(self._held)
