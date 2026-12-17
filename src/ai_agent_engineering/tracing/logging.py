"""Structured, allowlist-based logging.

Only fields named in ``LOG_FIELDS`` are ever logged, and only if the value is a
number, a boolean, or a short identifier-like string (no whitespace). Free text,
which is where prompts, tool data and secrets would appear, cannot pass the
filter, and any field not on the list is silently dropped. A failure inside
logging never propagates to the caller, so logging cannot change a result.
"""

import json
import logging
import re
from collections.abc import Mapping
from contextlib import suppress
from datetime import UTC, datetime
from typing import IO

from ai_agent_engineering.tracing.events import ExecutionEvent

LOGGER_NAME = "ai_agent_engineering"

LOG_FIELDS = frozenset(
    {
        "request_id",
        "correlation_id",
        "workflow_id",
        "run_id",
        "step_id",
        "agent_id",
        "execution_id",
        "task_id",
        "task_kind",
        "method",
        "route",
        "status",
        "status_code",
        "from_status",
        "to_status",
        "duration_ms",
        "steps",
        "provider_requests",
        "tool_calls",
        "agent_invocations",
        "total_tokens",
        "error_category",
        "reason",
        "event_type",
        "sequence",
        "tool",
        "count",
    }
)
_SAFE_STRING = re.compile(r"^[A-Za-z0-9._:/{}\-]{0,128}$")


def _is_safe(value: object) -> bool:
    if isinstance(value, bool | int | float):
        return True
    return isinstance(value, str) and _SAFE_STRING.fullmatch(value) is not None


class StructuredLogger:
    """Thin wrapper over ``logging`` that enforces the field allowlist."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self._logger = logger or logging.getLogger(LOGGER_NAME)

    def log(self, event: str, **fields: object) -> None:
        self._emit(logging.INFO, event, fields)

    def warning(self, event: str, **fields: object) -> None:
        self._emit(logging.WARNING, event, fields)

    def _emit(self, level: int, event: str, fields: Mapping[str, object]) -> None:
        with suppress(Exception):
            if not _is_safe(event) or not self._logger.isEnabledFor(level):
                return
            safe = {k: v for k, v in fields.items() if k in LOG_FIELDS and _is_safe(v)}
            self._logger.log(level, event, extra={"structured": {"event": event, **safe}})


class JsonLogFormatter(logging.Formatter):
    """One JSON object per line, built only from the structured fields."""

    def format(self, record: logging.LogRecord) -> str:
        structured = getattr(record, "structured", None)
        body = dict(structured) if isinstance(structured, dict) else {"event": "log"}
        payload = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(
                timespec="milliseconds"
            ),
            "level": record.levelname.lower(),
            **body,
        }
        return json.dumps(payload, separators=(",", ":"), sort_keys=False)


def configure_json_logging(
    level: int = logging.INFO, stream: IO[str] | None = None
) -> logging.Handler:
    """Attach a JSON handler to the package logger (opt-in; nothing is configured by default)."""
    logger = logging.getLogger(LOGGER_NAME)
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonLogFormatter())
    logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return handler


class LoggingEventSink:
    """An ``EventSink`` that writes execution events to the structured logger.

    ``context`` carries correlation identifiers (workflow, agent, task, request).
    Event attributes are already content-free; only a fixed subset is forwarded.
    """

    def __init__(self, logger: StructuredLogger, context: Mapping[str, str] | None = None) -> None:
        self._logger = logger
        self._context = dict(context or {})

    def emit(self, event: ExecutionEvent) -> None:
        attributes = event.attributes
        self._logger.log(
            "execution_event",
            **self._context,
            execution_id=event.execution_id,
            event_type=event.event_type.value,
            sequence=event.sequence,
            duration_ms=int(event.elapsed_seconds * 1000),
            steps=event.steps,
            provider_requests=event.provider_requests,
            tool_calls=event.tool_calls,
            total_tokens=event.total_tokens,
            error_category=attributes.get("error_code"),
            reason=attributes.get("reason"),
            status=attributes.get("status"),
            tool=attributes.get("tool"),
        )
