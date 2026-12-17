"""Pluggable event sinks."""

from collections import deque
from contextlib import suppress
from typing import Protocol

from ai_agent_engineering.tracing.events import ExecutionEvent


class EventSink(Protocol):
    """Receives events synchronously. Sinks must be fast and must not raise.

    A sink observes; it has no handle on execution state. Exceptions raised by
    a sink are discarded by the runtime so tracing can never alter an outcome.
    """

    def emit(self, event: ExecutionEvent) -> None: ...


class NullEventSink:
    """Discards every event."""

    def emit(self, event: ExecutionEvent) -> None:
        return None


class InMemoryEventSink:
    """Keeps the most recent ``max_events`` events; older ones are dropped and counted."""

    def __init__(self, max_events: int = 1000) -> None:
        if max_events < 1:
            raise ValueError("max_events must be at least 1")
        self._events: deque[ExecutionEvent] = deque(maxlen=max_events)
        self._dropped = 0

    @property
    def events(self) -> tuple[ExecutionEvent, ...]:
        return tuple(self._events)

    @property
    def dropped(self) -> int:
        return self._dropped

    def emit(self, event: ExecutionEvent) -> None:
        if len(self._events) == self._events.maxlen:
            self._dropped += 1
        self._events.append(event)


class FanOutEventSink:
    """Forwards each event to several sinks. One failing sink never affects the others."""

    def __init__(self, *sinks: EventSink) -> None:
        self._sinks = sinks

    def emit(self, event: ExecutionEvent) -> None:
        for sink in self._sinks:
            with suppress(Exception):
                sink.emit(event)
