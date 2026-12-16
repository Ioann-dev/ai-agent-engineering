"""Execution state machine. Each execution owns exactly one instance."""

from collections.abc import Iterable

from ai_agent_engineering.domain import (
    ExecutionStatus,
    Message,
    TerminationReason,
    ToolResult,
)
from ai_agent_engineering.exceptions import InvalidStateTransitionError

_TERMINAL = frozenset(status for status in ExecutionStatus if status.is_terminal)
_TRANSITIONS: dict[ExecutionStatus, frozenset[ExecutionStatus]] = {
    ExecutionStatus.PENDING: frozenset({ExecutionStatus.RUNNING, ExecutionStatus.CANCELLED}),
    ExecutionStatus.RUNNING: _TERMINAL,
}


class ExecutionState:
    """Lifecycle, conversation and tool results of a single execution.

    ``PENDING -> RUNNING -> terminal``, or ``PENDING -> CANCELLED``. A terminal
    state is final, and its status is derived from the termination reason so
    the two can never disagree.
    """

    def __init__(self, execution_id: str, request_id: str, messages: Iterable[Message]) -> None:
        self.execution_id = execution_id
        self.request_id = request_id
        self._messages: list[Message] = list(messages)
        self._tool_results: list[ToolResult] = []
        self._seen_call_ids = {call.id for m in self._messages for call in m.tool_calls}
        self._status = ExecutionStatus.PENDING
        self._reason: TerminationReason | None = None

    @property
    def status(self) -> ExecutionStatus:
        return self._status

    @property
    def termination_reason(self) -> TerminationReason | None:
        return self._reason

    def require_reason(self) -> TerminationReason:
        """The termination reason; raises if the execution has not finished."""
        if self._reason is None:
            raise InvalidStateTransitionError(
                f"execution is {self._status.value}, not finished",
                details={"status": self._status.value},
            )
        return self._reason

    @property
    def messages(self) -> tuple[Message, ...]:
        return tuple(self._messages)

    @property
    def tool_results(self) -> tuple[ToolResult, ...]:
        return tuple(self._tool_results)

    def start(self) -> None:
        self._move(ExecutionStatus.RUNNING)

    def finish(self, reason: TerminationReason) -> None:
        self._move(reason.status)
        self._reason = reason

    def append_message(self, message: Message) -> None:
        self._require_running()
        self._messages.append(message)

    def record_tool_result(self, result: ToolResult, message: Message) -> None:
        self._require_running()
        self._tool_results.append(result)
        self._messages.append(message)

    def claim_tool_call_ids(self, ids: Iterable[str]) -> bool:
        """Reserve call ids; returns False (reserving nothing) if any repeats."""
        self._require_running()
        batch = list(ids)
        if len(set(batch)) != len(batch) or self._seen_call_ids.intersection(batch):
            return False
        self._seen_call_ids.update(batch)
        return True

    def _require_running(self) -> None:
        if self._status is not ExecutionStatus.RUNNING:
            raise InvalidStateTransitionError(
                f"execution is {self._status.value}, not running",
                details={"status": self._status.value},
            )

    def _move(self, target: ExecutionStatus) -> None:
        if target not in _TRANSITIONS.get(self._status, frozenset()):
            raise InvalidStateTransitionError(
                f"cannot move from {self._status.value} to {target.value}",
                details={"from": self._status.value, "to": target.value},
            )
        self._status = target
