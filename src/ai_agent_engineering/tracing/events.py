"""Structured execution events.

Events carry identifiers, counters and error codes only. They never contain
prompts, tool arguments, tool outputs, exception text or credentials.
"""

from datetime import datetime
from enum import StrEnum

from ai_agent_engineering.domain.base import DomainModel
from ai_agent_engineering.domain.frozen import FrozenAttributes

type AttributeValue = str | int | float | bool


class EventType(StrEnum):
    EXECUTION_STARTED = "execution_started"
    PROVIDER_REQUESTED = "provider_requested"
    PROVIDER_RESPONDED = "provider_responded"
    PROVIDER_FAILED = "provider_failed"
    RETRY_SCHEDULED = "retry_scheduled"
    TOOL_REQUESTED = "tool_requested"
    TOOL_AUTHORIZED = "tool_authorized"
    TOOL_DENIED = "tool_denied"
    TOOL_COMPLETED = "tool_completed"
    TOOL_FAILED = "tool_failed"
    EXECUTION_FINISHED = "execution_finished"


class ExecutionEvent(DomainModel):
    """One immutable trace record, with the execution's counters at emit time."""

    execution_id: str
    sequence: int
    event_type: EventType
    timestamp: datetime
    elapsed_seconds: float
    steps: int
    provider_requests: int
    tool_calls: int
    total_tokens: int
    attributes: FrozenAttributes
