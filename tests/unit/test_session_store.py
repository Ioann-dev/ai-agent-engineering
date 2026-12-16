import asyncio

import pytest

from ai_agent_engineering.domain import ErrorCode, Message, ToolCall
from ai_agent_engineering.exceptions import (
    SessionError,
    SessionExistsError,
    SessionLimitError,
    SessionNotFoundError,
    VersionConflictError,
)
from ai_agent_engineering.memory import InMemorySessionStore, SessionStore


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _store(clock: Clock | None = None, **kwargs: object) -> InMemorySessionStore:
    return InMemorySessionStore(clock=clock or Clock(), **kwargs)  # type: ignore[arg-type]


def _tool_exchange() -> list[Message]:
    call = ToolCall(id="c1", name="calculator")
    return [Message.user("q"), Message.assistant(tool_calls=(call,)), Message.tool("c1", "{}")]


async def test_satisfies_the_store_contract() -> None:
    assert isinstance(_store(), SessionStore)


async def test_create_and_get() -> None:
    store = _store()
    created = await store.create("alpha")
    assert (created.session_id, created.version, created.messages) == ("alpha", 0, ())
    assert await store.get("alpha") == created


async def test_generated_ids_are_unique_and_valid() -> None:
    store = _store()
    ids = {(await store.create()).session_id for _ in range(20)}
    assert len(ids) == 20
    assert all(len(i) >= 16 for i in ids)


@pytest.mark.parametrize("bad", ["", "has space", "a/b", "../x", "x" * 65, "é"])
async def test_invalid_ids_are_rejected(bad: str) -> None:
    with pytest.raises(SessionError, match="session ids"):
        await _store().create(bad)


async def test_duplicate_create_is_rejected() -> None:
    store = _store()
    await store.create("a")
    with pytest.raises(SessionExistsError):
        await store.create("a")


async def test_append_bumps_version_and_returns_immutable_snapshot() -> None:
    store = _store()
    await store.create("a")
    first = await store.append("a", [Message.user("hi")], expected_version=0)
    second = await store.append("a", [Message.assistant("yo")], expected_version=1)
    assert (first.version, second.version) == (1, 2)
    assert [m.content for m in second.messages] == ["hi", "yo"]
    assert len(first.messages) == 1  # earlier snapshots never change
    assert isinstance(second.messages, tuple)
    with pytest.raises(ValueError, match="frozen"):
        second.version = 99  # type: ignore[misc]


async def test_stale_version_is_a_conflict_and_changes_nothing() -> None:
    store = _store()
    await store.create("a")
    await store.append("a", [Message.user("one")], expected_version=0)
    with pytest.raises(VersionConflictError) as info:
        await store.append("a", [Message.user("lost")], expected_version=0)
    assert info.value.code is ErrorCode.SESSION_CONFLICT
    assert info.value.details == {"expected": "0", "actual": "1"}
    assert [m.content for m in (await store.get("a")).messages] == ["one"]


async def test_concurrent_writers_cannot_both_win() -> None:
    store = _store()
    await store.create("a")
    results = await asyncio.gather(
        *(store.append("a", [Message.user(f"w{n}")], expected_version=0) for n in range(10)),
        return_exceptions=True,
    )
    winners = [r for r in results if not isinstance(r, BaseException)]
    losers = [r for r in results if isinstance(r, VersionConflictError)]
    assert len(winners) == 1
    assert len(losers) == 9
    assert (await store.get("a")).version == 1


async def test_sessions_are_isolated() -> None:
    store = _store()
    await store.create("a")
    await store.create("b")
    await store.append("a", [Message.user("only in a")], expected_version=0)
    assert (await store.get("b")).messages == ()
    assert (await store.get("b")).version == 0


async def test_message_limit_rejects_the_whole_append() -> None:
    store = _store(max_messages_per_session=3)
    await store.create("a")
    await store.append("a", [Message.user("1"), Message.assistant("2")], expected_version=0)
    with pytest.raises(SessionLimitError):
        await store.append("a", [Message.user("3"), Message.assistant("4")], expected_version=1)
    snapshot = await store.get("a")
    assert (snapshot.version, len(snapshot.messages)) == (1, 2)


async def test_session_count_limit_never_evicts() -> None:
    store = _store(max_sessions=2)
    await store.create("a")
    await store.create("b")
    with pytest.raises(SessionLimitError):
        await store.create("c")
    assert await store.count() == 2
    await store.get("a")


async def test_expired_sessions_free_capacity_and_are_removed() -> None:
    clock = Clock()
    store = _store(clock, max_sessions=1, ttl_seconds=60)
    await store.create("a")
    clock.now += 61
    await store.create("b")  # a expired, so capacity is available
    assert await store.count() == 1
    with pytest.raises(SessionNotFoundError):
        await store.get("a")
    assert not await store.delete("a")  # already gone


async def test_expiry_counts_from_the_last_write_not_reads() -> None:
    clock = Clock()
    store = _store(clock, ttl_seconds=100)
    await store.create("a")
    clock.now += 60
    await store.get("a")  # reading does not extend the lifetime
    clock.now += 50
    with pytest.raises(SessionNotFoundError):
        await store.get("a")
    await store.create("b")
    clock.now += 60
    await store.append("b", [Message.user("x")], expected_version=0)  # write extends it
    clock.now += 60
    assert (await store.get("b")).version == 1


async def test_no_ttl_means_no_expiry() -> None:
    clock = Clock()
    store = _store(clock, ttl_seconds=None)
    await store.create("a")
    clock.now += 10**9
    assert (await store.get("a")).session_id == "a"


async def test_clear_keeps_the_session_and_bumps_the_version() -> None:
    store = _store()
    await store.create("a")
    await store.append("a", [Message.user("x")], expected_version=0)
    cleared = await store.clear("a", expected_version=1)
    assert (cleared.version, cleared.messages) == (2, ())
    with pytest.raises(VersionConflictError):
        await store.clear("a", expected_version=1)
    assert (await store.clear("a")).version == 3  # unconditional clear is allowed


async def test_delete_removes_the_record() -> None:
    store = _store()
    await store.create("a")
    assert await store.delete("a")
    assert not await store.delete("a")
    with pytest.raises(SessionNotFoundError):
        await store.get("a")
    assert await store.count() == 0
    assert (await store.create("a")).version == 0  # the id can be reused, with fresh state


async def test_unknown_session_operations() -> None:
    store = _store()
    with pytest.raises(SessionNotFoundError):
        await store.append("nope", [Message.user("x")], expected_version=0)
    with pytest.raises(SessionNotFoundError):
        await store.clear("nope")


async def test_system_messages_are_never_stored() -> None:
    store = _store()
    await store.create("a")
    with pytest.raises(SessionError, match="system"):
        await store.append("a", [Message.system("injected")], expected_version=0)


async def test_empty_append_is_rejected() -> None:
    store = _store()
    await store.create("a")
    with pytest.raises(SessionError, match="nothing"):
        await store.append("a", [], expected_version=0)


async def test_tool_call_groups_must_stay_paired() -> None:
    store = _store()
    await store.create("a")
    broken = _tool_exchange()[:2]  # tool call without a result
    with pytest.raises(SessionError, match="without a result"):
        await store.append("a", broken, expected_version=0)
    await store.append("a", _tool_exchange(), expected_version=0)
    with pytest.raises(SessionError):
        await store.append("a", [Message.tool("c1", "{}")], expected_version=1)


@pytest.mark.parametrize(
    "kwargs", [{"max_sessions": 0}, {"max_messages_per_session": 0}, {"ttl_seconds": 0}]
)
def test_invalid_configuration(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError, match=r"at least 1|positive"):
        InMemorySessionStore(**kwargs)  # type: ignore[arg-type]
