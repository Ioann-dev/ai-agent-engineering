import asyncio
import functools
from datetime import datetime

import pytest
from pydantic import BaseModel

from ai_agent_engineering.domain import ErrorCode, ErrorInfo
from ai_agent_engineering.exceptions import (
    TaskCapacityError,
    TaskManagerClosedError,
    TaskNotFoundError,
)
from ai_agent_engineering.tasks import TaskManager, TaskOutput, TaskSnapshot, TaskStatus


class Value(BaseModel):
    n: int


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def _manager(clock: Clock | None = None, **kwargs: object) -> TaskManager:
    return TaskManager(clock=clock or Clock(), **kwargs)  # type: ignore[arg-type]


async def _ok(value: int = 1) -> TaskOutput:
    return TaskOutput(Value(n=value))


async def _settle() -> None:
    for _ in range(5):
        await asyncio.sleep(0)


class Gate:
    """A unit of work that blocks until released, and records whether it was cancelled."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.cancelled = False

    async def __call__(self) -> TaskOutput:
        self.started.set()
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        return TaskOutput(Value(n=7))


async def test_successful_lifecycle() -> None:
    manager = _manager()
    snapshot = manager.submit("demo", _ok, correlation_id="req-1")
    assert snapshot.status is TaskStatus.PENDING
    assert len(snapshot.task_id) == 32
    assert isinstance(snapshot.created_at, datetime)
    await _settle()
    done = manager.get(snapshot.task_id)
    assert done.status is TaskStatus.SUCCEEDED
    assert done.result == Value(n=1)
    assert done.error is None
    assert done.started_at is not None
    assert done.finished_at is not None
    assert done.correlation_id == "req-1"
    assert manager.owned_asyncio_tasks == 0


async def test_ids_are_unique() -> None:
    manager = _manager(max_queued=100)
    ids = {manager.submit("k", _ok).task_id for _ in range(50)}
    assert len(ids) == 50
    await manager.shutdown()


async def test_running_state_is_visible() -> None:
    manager = _manager()
    gate = Gate()
    snapshot = manager.submit("k", gate)
    await gate.started.wait()
    assert manager.get(snapshot.task_id).status is TaskStatus.RUNNING
    gate.release.set()
    await _settle()
    assert manager.get(snapshot.task_id).status is TaskStatus.SUCCEEDED


async def test_failure_keeps_the_result_and_error() -> None:
    manager = _manager()
    failure = ErrorInfo(code=ErrorCode.LIMIT_EXCEEDED, message="over budget")

    async def work() -> TaskOutput:
        return TaskOutput(Value(n=3), failure)

    snapshot = manager.submit("k", work)
    await _settle()
    done = manager.get(snapshot.task_id)
    assert done.status is TaskStatus.FAILED
    assert done.result == Value(n=3)
    assert done.error == failure


async def test_unexpected_exceptions_are_sanitized() -> None:
    manager = _manager()

    async def boom() -> TaskOutput:
        raise RuntimeError("password=hunter2 at /private/path")

    snapshot = manager.submit("k", boom)
    await _settle()
    done = manager.get(snapshot.task_id)
    assert done.status is TaskStatus.FAILED
    assert done.error is not None
    assert "hunter2" not in done.error.model_dump_json()
    assert done.result is None


async def test_active_limit_queues_the_rest_in_order() -> None:
    manager = _manager(max_active=1, max_queued=5)
    gates = [Gate(), Gate(), Gate()]
    snapshots = [manager.submit("k", gate) for gate in gates]
    await gates[0].started.wait()
    assert [manager.get(s.task_id).status for s in snapshots] == [
        TaskStatus.RUNNING,
        TaskStatus.PENDING,
        TaskStatus.PENDING,
    ]
    stats = manager.stats()
    assert (stats.running, stats.pending) == (1, 2)
    gates[0].release.set()
    await gates[1].started.wait()
    assert not gates[2].started.is_set()  # FIFO: the third waits for the second
    gates[1].release.set()
    gates[2].release.set()
    await _settle()
    assert all(manager.get(s.task_id).status is TaskStatus.SUCCEEDED for s in snapshots)


async def test_capacity_is_enforced_and_frees_up() -> None:
    manager = _manager(max_active=1, max_queued=1)
    gates = [Gate(), Gate()]
    first = manager.submit("k", gates[0])
    manager.submit("k", gates[1])
    with pytest.raises(TaskCapacityError):
        manager.submit("k", _ok)
    gates[0].release.set()
    gates[1].release.set()
    await _settle()
    manager.submit("k", _ok)  # finished tasks do not count toward capacity
    assert manager.get(first.task_id).status is TaskStatus.SUCCEEDED
    await manager.shutdown()


async def test_cancelling_a_running_task() -> None:
    manager = _manager()
    gate = Gate()
    snapshot = manager.submit("k", gate)
    await gate.started.wait()
    cancelled = await manager.cancel(snapshot.task_id)
    assert cancelled.status is TaskStatus.CANCELLED
    assert gate.cancelled
    assert manager.owned_asyncio_tasks == 0


async def test_cancelling_a_pending_task_never_runs_it() -> None:
    manager = _manager(max_active=1)
    running, queued = Gate(), Gate()
    manager.submit("k", running)
    snapshot = manager.submit("k", queued)
    await running.started.wait()
    cancelled = await manager.cancel(snapshot.task_id)
    assert cancelled.status is TaskStatus.CANCELLED
    assert not queued.started.is_set()
    assert cancelled.started_at is None
    running.release.set()
    await manager.shutdown()


async def test_cancelling_before_the_task_even_started() -> None:
    manager = _manager()
    finished: list[TaskSnapshot] = []
    snapshot = manager.submit("k", _ok, on_finish=finished.append)
    cancelled = await manager.cancel(snapshot.task_id)  # no await happened since submit
    assert cancelled.status is TaskStatus.CANCELLED
    assert [s.status for s in finished] == [TaskStatus.CANCELLED]


async def test_cancel_racing_with_completion_resolves_to_one_consistent_state() -> None:
    for _ in range(25):
        manager = _manager()
        snapshot = manager.submit("k", _ok)
        await asyncio.sleep(0)  # let the task get going, possibly finish
        final = await manager.cancel(snapshot.task_id)
        assert final.status in {TaskStatus.SUCCEEDED, TaskStatus.CANCELLED}
        again = manager.get(snapshot.task_id)
        assert again.status is final.status  # every later reader sees the same outcome
        assert (again.result is not None) == (final.status is TaskStatus.SUCCEEDED)


async def test_cancelling_a_finished_task_changes_nothing() -> None:
    manager = _manager()
    snapshot = manager.submit("k", _ok)
    await _settle()
    assert (await manager.cancel(snapshot.task_id)).status is TaskStatus.SUCCEEDED
    assert (await manager.cancel(snapshot.task_id)).status is TaskStatus.SUCCEEDED


async def test_concurrent_cancellations_are_safe() -> None:
    manager = _manager()
    gate = Gate()
    snapshot = manager.submit("k", gate)
    await gate.started.wait()
    results = await asyncio.gather(*(manager.cancel(snapshot.task_id) for _ in range(5)))
    assert {r.status for r in results} == {TaskStatus.CANCELLED}


async def test_on_finish_runs_exactly_once_and_cannot_break_the_manager() -> None:
    manager = _manager()
    calls: list[TaskStatus] = []

    def callback(snapshot: TaskSnapshot) -> None:
        calls.append(snapshot.status)
        raise RuntimeError("callback failure")

    snapshot = manager.submit("k", _ok, on_finish=callback)
    await _settle()
    await manager.cancel(snapshot.task_id)
    assert calls == [TaskStatus.SUCCEEDED]
    assert manager.get(snapshot.task_id).status is TaskStatus.SUCCEEDED


async def test_unknown_task() -> None:
    with pytest.raises(TaskNotFoundError):
        _manager().get("nope")
    with pytest.raises(TaskNotFoundError):
        await _manager().cancel("nope")


async def test_finished_tasks_expire() -> None:
    clock = Clock()
    manager = _manager(clock, result_ttl_seconds=60)
    snapshot = manager.submit("k", _ok)
    await _settle()
    clock.now += 59
    assert manager.get(snapshot.task_id).status is TaskStatus.SUCCEEDED
    clock.now += 2
    with pytest.raises(TaskNotFoundError):
        manager.get(snapshot.task_id)
    assert manager.stats().stored_results == 0


async def test_running_tasks_never_expire_or_get_evicted() -> None:
    clock = Clock()
    manager = _manager(clock, max_stored_results=1, result_ttl_seconds=1)
    gate = Gate()
    running = manager.submit("k", gate)
    await gate.started.wait()
    clock.now += 10_000
    for _ in range(5):
        manager.submit("k", _ok)
        await _settle()
    assert manager.get(running.task_id).status is TaskStatus.RUNNING
    gate.release.set()
    await manager.shutdown()


async def test_stored_results_are_bounded_oldest_first() -> None:
    manager = _manager(max_stored_results=3, max_queued=50)
    ids = []
    for n in range(6):
        ids.append(manager.submit("k", functools.partial(_ok, n)).task_id)
        await _settle()
    assert manager.stats().stored_results == 3
    for task_id in ids[:3]:
        with pytest.raises(TaskNotFoundError):
            manager.get(task_id)
    assert [manager.get(t).result for t in ids[3:]] == [Value(n=3), Value(n=4), Value(n=5)]


async def test_shutdown_cancels_everything_and_leaves_no_tasks() -> None:
    manager = _manager(max_active=2, max_queued=4)
    gates = [Gate() for _ in range(5)]
    snapshots = [manager.submit("k", g) for g in gates]
    await gates[0].started.wait()
    before = {t for t in asyncio.all_tasks() if t is not asyncio.current_task()}
    stuck = await manager.shutdown()
    assert stuck == 0
    assert gates[0].cancelled
    assert manager.owned_asyncio_tasks == 0
    leftovers = {t for t in asyncio.all_tasks() if t is not asyncio.current_task()}
    assert not [t for t in leftovers if t.get_name().startswith("task-")]
    assert len(before) >= 1
    with pytest.raises(TaskManagerClosedError):
        manager.submit("k", _ok)
    with pytest.raises(TaskNotFoundError):
        manager.get(snapshots[0].task_id)
    assert await manager.shutdown() == 0  # idempotent


async def test_shutdown_reports_work_that_ignores_cancellation() -> None:
    manager = _manager()
    release = asyncio.Event()
    started = asyncio.Event()

    async def stubborn() -> TaskOutput:
        started.set()
        while not release.is_set():
            try:
                await release.wait()
            except asyncio.CancelledError:
                continue  # cooperative cancellation cannot force this to stop
        return TaskOutput()

    manager.submit("k", stubborn)
    await started.wait()
    assert await manager.shutdown(grace_seconds=0.05) == 1
    release.set()
    await _settle()


@pytest.mark.parametrize(
    "kwargs",
    [{"max_active": 0}, {"max_queued": -1}, {"max_stored_results": 0}, {"result_ttl_seconds": 0}],
)
def test_invalid_configuration(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError, match=r"invalid|positive"):
        TaskManager(**kwargs)  # type: ignore[arg-type]


async def test_no_ttl_keeps_results_until_evicted() -> None:
    clock = Clock()
    manager = _manager(clock, result_ttl_seconds=None)
    snapshot = manager.submit("k", _ok)
    await _settle()
    clock.now += 10**9
    assert manager.get(snapshot.task_id).status is TaskStatus.SUCCEEDED
