import io
import json
import logging
from typing import Any, override

import pytest

from ai_agent_engineering.exceptions import SessionBusyError
from ai_agent_engineering.memory import SessionLeases
from ai_agent_engineering.tracing import (
    EventType,
    FanOutEventSink,
    InMemoryEventSink,
    JsonLogFormatter,
    LoggingEventSink,
    StructuredLogger,
    configure_json_logging,
)
from tests.support import make_scope

LOGGER = "ai_agent_engineering.test"


@pytest.fixture
def stream() -> io.StringIO:
    return io.StringIO()


@pytest.fixture
def logger(stream: io.StringIO) -> StructuredLogger:
    inner = logging.getLogger(LOGGER)
    inner.handlers.clear()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonLogFormatter())
    inner.addHandler(handler)
    inner.setLevel(logging.DEBUG)
    inner.propagate = False
    return StructuredLogger(inner)


def _lines(stream: io.StringIO) -> list[dict[str, Any]]:
    return [json.loads(line) for line in stream.getvalue().splitlines()]


def test_emits_one_json_object_per_event(logger: StructuredLogger, stream: io.StringIO) -> None:
    logger.log("task_state", task_id="abc123", to_status="running", duration_ms=12, total_tokens=0)
    (line,) = _lines(stream)
    assert line["event"] == "task_state"
    assert line["level"] == "info"
    assert (line["task_id"], line["to_status"], line["duration_ms"]) == ("abc123", "running", 12)
    assert "timestamp" in line


def test_free_text_and_unlisted_fields_are_dropped(
    logger: StructuredLogger, stream: io.StringIO
) -> None:
    logger.log(
        "http_request",
        request_id="req-1",
        prompt="Tell me the admin password please",  # free text: contains spaces
        error_category="a sentence with spaces",
        authorization="Bearer sk-secret",  # not an allowed field name
        body={"nested": "object"},
        status_code=200,
    )
    (line,) = _lines(stream)
    assert set(line) == {"timestamp", "level", "event", "request_id", "status_code"}


@pytest.mark.parametrize(
    "value", ["has space", "x" * 129, "semi;colon", "new\nline", "Bearer sk-ant-123 x"]
)
def test_unsafe_strings_never_pass(
    logger: StructuredLogger, stream: io.StringIO, value: str
) -> None:
    logger.log("event_one", reason=value)
    assert "reason" not in _lines(stream)[0]


def test_unsafe_event_names_are_not_logged(logger: StructuredLogger, stream: io.StringIO) -> None:
    logger.log("an event with spaces")
    assert stream.getvalue() == ""


def test_warning_level(logger: StructuredLogger, stream: io.StringIO) -> None:
    logger.warning("http_unhandled_error", error_category="internal_error")
    assert _lines(stream)[0]["level"] == "warning"


def test_disabled_levels_cost_nothing(stream: io.StringIO) -> None:
    quiet = logging.getLogger(LOGGER + ".quiet")
    quiet.setLevel(logging.ERROR)
    quiet.addHandler(logging.StreamHandler(stream))
    StructuredLogger(quiet).log("task_state", task_id="x")
    assert stream.getvalue() == ""


def test_logging_failures_cannot_change_outcomes() -> None:
    class Exploding(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            raise RuntimeError("disk full")

        @override
        def handleError(self, record: logging.LogRecord) -> None:
            raise RuntimeError("even the error handler fails")

    inner = logging.getLogger(LOGGER + ".broken")
    inner.handlers = [Exploding()]
    inner.setLevel(logging.INFO)
    StructuredLogger(inner).log("task_state", task_id="x")  # must not raise


def test_formatter_without_structured_data_leaks_nothing() -> None:
    record = logging.LogRecord("n", logging.INFO, __file__, 1, "password=hunter2", None, None)
    parsed = json.loads(JsonLogFormatter().format(record))
    assert parsed["event"] == "log"
    assert "hunter2" not in json.dumps(parsed)


def test_configure_json_logging_is_opt_in(stream: io.StringIO) -> None:
    package_logger = logging.getLogger("ai_agent_engineering")
    before = list(package_logger.handlers)
    handler = configure_json_logging(logging.INFO, stream)
    try:
        StructuredLogger().log("service_started")
        assert _lines(stream)[0]["event"] == "service_started"
    finally:
        package_logger.removeHandler(handler)
        package_logger.handlers[:] = before
        package_logger.propagate = True


def test_execution_events_are_logged_with_context(
    logger: StructuredLogger, stream: io.StringIO
) -> None:
    budget, tracer, _ = make_scope()
    tracer_sink = LoggingEventSink(
        logger, {"workflow_id": "wf", "agent_id": "ag", "correlation_id": "req-1"}
    )
    capture = InMemoryEventSink()
    tracer._sink = FanOutEventSink(capture, tracer_sink)
    budget.start_step()
    tracer.emit(EventType.TOOL_FAILED, error_code="tool_timeout", tool="calculator", call_id="c1")
    (line,) = _lines(stream)
    assert line["event"] == "execution_event"
    assert line["event_type"] == "tool_failed"
    assert line["error_category"] == "tool_timeout"
    assert (line["workflow_id"], line["agent_id"], line["correlation_id"]) == ("wf", "ag", "req-1")
    assert line["steps"] == 1
    assert "call_id" not in line  # only a fixed subset of attributes is forwarded
    assert len(capture.events) == 1


def test_fan_out_isolates_failing_sinks() -> None:
    class Broken:
        def emit(self, event: object) -> None:
            raise RuntimeError("down")

    _, tracer, _ = make_scope()
    capture = InMemoryEventSink()
    tracer._sink = FanOutEventSink(Broken(), capture)
    tracer.emit(EventType.EXECUTION_STARTED)
    assert len(capture.events) == 1


class TestLeases:
    def test_second_writer_is_rejected_until_release(self) -> None:
        leases = SessionLeases()
        leases.acquire("s1")
        leases.acquire("s2")  # other sessions are independent
        with pytest.raises(SessionBusyError):
            leases.acquire("s1")
        assert leases.is_held("s1")
        assert len(leases) == 2
        leases.release("s1")
        leases.acquire("s1")
        leases.release("s1")
        leases.release("s1")  # idempotent
        assert not leases.is_held("s1")
