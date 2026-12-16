"""Per-execution event emitter."""

from contextlib import suppress
from datetime import UTC, datetime

from ai_agent_engineering.runtime.budget import ExecutionBudget
from ai_agent_engineering.tracing import AttributeValue, EventSink, EventType, ExecutionEvent


class ExecutionTracer:
    """Stamps events with identifiers and counters and forwards them to a sink.

    Read-only with respect to the budget. Sink failures are discarded, so
    tracing cannot change an execution's outcome or bypass any check.
    """

    def __init__(self, sink: EventSink, execution_id: str, budget: ExecutionBudget) -> None:
        self._sink = sink
        self._budget = budget
        self.execution_id = execution_id
        self._sequence = 0

    def emit(self, event_type: EventType, **attributes: AttributeValue) -> None:
        self._sequence += 1
        event = ExecutionEvent(
            execution_id=self.execution_id,
            sequence=self._sequence,
            event_type=event_type,
            timestamp=datetime.now(UTC),
            elapsed_seconds=self._budget.elapsed(),
            steps=self._budget.steps,
            provider_requests=self._budget.provider_requests,
            tool_calls=self._budget.tool_calls,
            total_tokens=self._budget.usage.total_tokens,
            attributes=dict(attributes),
        )
        with suppress(Exception):
            self._sink.emit(event)
