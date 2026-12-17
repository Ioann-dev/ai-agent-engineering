"""A bounded, single-process, in-memory background task manager.

**This is a demonstration component, not a durable job queue.** Tasks live in the
memory of one process: a restart loses them, there is no persistence, no
retries, no scheduling across processes and no delivery guarantee.

Guarantees it does provide:

* Bounded: at most ``max_active`` run, at most ``max_queued`` wait, and at most
  ``max_stored_results`` finished tasks are kept. Only *finished* tasks are ever
  evicted; a pending or running task is never dropped.
* Ownership: the manager owns every asyncio task it creates and cancels and
  awaits them on cancellation and shutdown.
* Single outcome: a task enters exactly one terminal state. A cancellation that
  races with completion resolves to whichever the task observed first, and every
  later reader sees that same state.
"""

import asyncio
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from uuid import uuid4

from pydantic import BaseModel

from ai_agent_engineering.domain import ErrorCode, ErrorInfo
from ai_agent_engineering.exceptions import (
    TaskCapacityError,
    TaskManagerClosedError,
    TaskNotFoundError,
)
from ai_agent_engineering.metrics import NULL_METRICS, Metrics, SafeMetrics
from ai_agent_engineering.tracing import StructuredLogger


class TaskStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def is_terminal(self) -> bool:
        return self not in {TaskStatus.PENDING, TaskStatus.RUNNING}


@dataclass(frozen=True, slots=True)
class TaskOutput:
    """What a unit of work returns. A ``failure`` makes the task FAILED but keeps ``result``."""

    result: BaseModel | None = None
    failure: ErrorInfo | None = None


@dataclass(frozen=True, slots=True)
class TaskSnapshot:
    """An immutable view of a task. Safe to hand to callers."""

    task_id: str
    kind: str
    status: TaskStatus
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    correlation_id: str | None
    result: BaseModel | None
    error: ErrorInfo | None


@dataclass(frozen=True, slots=True)
class TaskStats:
    pending: int
    running: int
    stored_results: int


@dataclass(slots=True)
class _Record:
    task_id: str
    kind: str
    correlation_id: str | None
    on_finish: Callable[[TaskSnapshot], None] | None
    created_at: datetime
    status: TaskStatus = TaskStatus.PENDING
    started_at: datetime | None = None
    finished_at: datetime | None = None
    started_clock: float = 0.0
    expires_at: float | None = None
    result: BaseModel | None = None
    error: ErrorInfo | None = None
    runner: "asyncio.Task[None] | None" = None


class TaskManager:
    def __init__(
        self,
        *,
        max_active: int = 4,
        max_queued: int = 16,
        max_stored_results: int = 100,
        result_ttl_seconds: float | None = 900.0,
        clock: Callable[[], float] = time.monotonic,
        logger: StructuredLogger | None = None,
        metrics: Metrics | None = None,
    ) -> None:
        if max_active < 1 or max_queued < 0 or max_stored_results < 1:
            raise ValueError("invalid task manager limits")
        if result_ttl_seconds is not None and result_ttl_seconds <= 0:
            raise ValueError("result_ttl_seconds must be positive")
        self._max_active = max_active
        self._max_queued = max_queued
        self._max_stored = max_stored_results
        self._ttl = result_ttl_seconds
        self._clock = clock
        self._logger = logger or StructuredLogger()
        self._metrics: Metrics = SafeMetrics(metrics) if metrics is not None else NULL_METRICS
        self._records: dict[str, _Record] = {}
        self._finished: OrderedDict[str, None] = OrderedDict()
        self._slots = asyncio.Semaphore(max_active)
        self._closed = False

    # ---- public API -----------------------------------------------------------------

    def submit(
        self,
        kind: str,
        work: Callable[[], Awaitable[TaskOutput]],
        *,
        correlation_id: str | None = None,
        on_finish: Callable[[TaskSnapshot], None] | None = None,
    ) -> TaskSnapshot:
        """Queue ``work``; raises ``TaskCapacityError`` when active plus queued is at capacity."""
        if self._closed:
            raise TaskManagerClosedError("the task manager is shut down")
        self._purge()
        live = sum(1 for r in self._records.values() if not r.status.is_terminal)
        if live >= self._max_active + self._max_queued:
            raise TaskCapacityError("the task queue is full", details={"limit": "queue"})
        record = _Record(
            task_id=uuid4().hex,
            kind=kind,
            correlation_id=correlation_id,
            on_finish=on_finish,
            created_at=datetime.now(UTC),
        )
        self._records[record.task_id] = record
        record.runner = asyncio.create_task(self._run(record, work), name=f"task-{record.task_id}")
        record.runner.add_done_callback(lambda _task: self._safety_net(record))
        self._log_state(record, "none", TaskStatus.PENDING)
        return self._snapshot(record)

    def get(self, task_id: str) -> TaskSnapshot:
        self._purge()
        return self._snapshot(self._require(task_id))

    async def cancel(self, task_id: str) -> TaskSnapshot:
        """Cancel a pending or running task and wait until it has stopped.

        Cancelling a finished task changes nothing and returns its final state.
        """
        self._purge()
        record = self._require(task_id)
        runner = record.runner
        if not record.status.is_terminal and runner is not None:
            runner.cancel()
            await asyncio.gather(runner, return_exceptions=True)
        return self._snapshot(record)

    def stats(self) -> TaskStats:
        self._purge()
        pending = sum(r.status is TaskStatus.PENDING for r in self._records.values())
        running = sum(r.status is TaskStatus.RUNNING for r in self._records.values())
        return TaskStats(pending, running, len(self._finished))

    def utilization(self) -> float:
        """Share of active-plus-queued capacity currently in use (0 to 1)."""
        live = sum(1 for r in self._records.values() if not r.status.is_terminal)
        return live / (self._max_active + self._max_queued)

    @property
    def owned_asyncio_tasks(self) -> int:
        """Number of asyncio tasks this manager still owns and that have not finished."""
        return sum(
            1 for r in self._records.values() if r.runner is not None and not r.runner.done()
        )

    async def shutdown(self, grace_seconds: float = 5.0) -> int:
        """Stop accepting work, cancel everything unfinished, and clear all state.

        Returns the number of tasks that did not stop within ``grace_seconds`` (code that
        ignores cancellation cannot be forced to stop; they are reported, not leaked
        silently).
        """
        self._closed = True
        runners = [
            r.runner for r in self._records.values() if r.runner is not None and not r.runner.done()
        ]
        for runner in runners:
            runner.cancel()
        stuck = 0
        if runners:
            _, not_done = await asyncio.wait(runners, timeout=grace_seconds)
            stuck = len(not_done)
        self._records.clear()
        self._finished.clear()
        return stuck

    # ---- internals ------------------------------------------------------------------

    async def _run(self, record: _Record, work: Callable[[], Awaitable[TaskOutput]]) -> None:
        try:
            async with self._slots:
                self._start(record)
                output = await work()
            status = TaskStatus.FAILED if output.failure is not None else TaskStatus.SUCCEEDED
            self._finish(record, status, result=output.result, error=output.failure)
        except asyncio.CancelledError:
            self._finish(record, TaskStatus.CANCELLED)
            raise
        except Exception:
            self._finish(
                record,
                TaskStatus.FAILED,
                error=ErrorInfo(code=ErrorCode.INTERNAL, message="The task failed unexpectedly."),
            )

    def _safety_net(self, record: _Record) -> None:
        """A task cancelled before it ever started never runs ``_run``; close its record here."""
        if not record.status.is_terminal:
            self._finish(record, TaskStatus.CANCELLED)

    def _start(self, record: _Record) -> None:
        record.status = TaskStatus.RUNNING
        record.started_at = datetime.now(UTC)
        record.started_clock = self._clock()
        self._log_state(record, TaskStatus.PENDING, TaskStatus.RUNNING)

    def _finish(
        self,
        record: _Record,
        status: TaskStatus,
        *,
        result: BaseModel | None = None,
        error: ErrorInfo | None = None,
    ) -> None:
        if record.status.is_terminal:
            return  # exactly one terminal state
        previous = record.status
        record.status = status
        record.result = result
        record.error = error
        record.finished_at = datetime.now(UTC)
        record.expires_at = None if self._ttl is None else self._clock() + self._ttl
        if record.task_id in self._records:
            self._finished[record.task_id] = None
            while len(self._finished) > self._max_stored:
                oldest, _ = self._finished.popitem(last=False)
                self._records.pop(oldest, None)
        self._metrics.inc("tasks_total", kind=record.kind, status=status.value)
        duration = (self._clock() - record.started_clock) if record.started_clock else 0.0
        self._log_state(record, previous, status, duration_ms=int(duration * 1000))
        if record.on_finish is not None:
            with suppress(Exception):
                record.on_finish(self._snapshot(record))

    def _purge(self) -> None:
        now = self._clock()
        expired = [
            r.task_id
            for r in self._records.values()
            if r.status.is_terminal and r.expires_at is not None and r.expires_at <= now
        ]
        for task_id in expired:
            self._records.pop(task_id, None)
            self._finished.pop(task_id, None)

    def _require(self, task_id: str) -> _Record:
        record = self._records.get(task_id)
        if record is None:
            raise TaskNotFoundError("task not found or expired")
        return record

    @staticmethod
    def _snapshot(record: _Record) -> TaskSnapshot:
        return TaskSnapshot(
            task_id=record.task_id,
            kind=record.kind,
            status=record.status,
            created_at=record.created_at,
            started_at=record.started_at,
            finished_at=record.finished_at,
            correlation_id=record.correlation_id,
            result=record.result,
            error=record.error,
        )

    def _log_state(
        self, record: _Record, previous: object, current: TaskStatus, **fields: object
    ) -> None:
        self._logger.log(
            "task_state",
            task_id=record.task_id,
            task_kind=record.kind,
            correlation_id=record.correlation_id,
            from_status=getattr(previous, "value", previous),
            to_status=current.value,
            error_category=record.error.code.value if record.error else None,
            **fields,
        )
