import pytest

from ai_agent_engineering.domain import ExecutionLimits
from ai_agent_engineering.runtime import ExecutionBudget
from ai_agent_engineering.runtime.tracer import ExecutionTracer
from ai_agent_engineering.tracing import EventType, ExecutionEvent, InMemoryEventSink, NullEventSink
from tests.support import make_scope


def test_events_carry_ids_counters_and_time() -> None:
    budget, tracer, sink = make_scope()
    budget.start_step()
    tracer.emit(EventType.PROVIDER_REQUESTED, attempt=1)
    tracer.emit(EventType.PROVIDER_RESPONDED, ok=True)
    first, second = sink.events
    assert (first.execution_id, first.sequence, second.sequence) == ("exec-1", 1, 2)
    assert first.steps == 1
    assert first.attributes == {"attempt": 1}
    assert first.timestamp.tzinfo is not None
    assert 0 <= first.elapsed_seconds <= second.elapsed_seconds


def test_events_are_immutable() -> None:
    _, tracer, sink = make_scope()
    tracer.emit(EventType.EXECUTION_STARTED)
    with pytest.raises(ValueError, match="frozen"):
        sink.events[0].sequence = 9  # type: ignore[misc]


def test_in_memory_sink_is_bounded_and_counts_drops() -> None:
    budget = ExecutionBudget(ExecutionLimits())
    sink = InMemoryEventSink(max_events=2)
    tracer = ExecutionTracer(sink, "e", budget)
    for n in range(3):
        tracer.emit(EventType.RETRY_SCHEDULED, n=n)
    assert [e.attributes["n"] for e in sink.events] == [1, 2]
    assert sink.dropped == 1


def test_sink_rejects_non_positive_capacity() -> None:
    with pytest.raises(ValueError, match="max_events"):
        InMemoryEventSink(max_events=0)


def test_null_sink_accepts_events() -> None:
    _, tracer, capture = make_scope()
    tracer.emit(EventType.EXECUTION_STARTED)
    NullEventSink().emit(capture.events[0])


def test_failing_sink_cannot_break_the_emitter() -> None:
    class BrokenSink:
        def emit(self, event: ExecutionEvent) -> None:
            raise RuntimeError("sink down")

    tracer = ExecutionTracer(BrokenSink(), "e", ExecutionBudget(ExecutionLimits()))
    tracer.emit(EventType.EXECUTION_STARTED)
