import pytest

from ai_agent_engineering.context import (
    ApproximateTokenEstimator,
    ContextManager,
    estimate_message,
    estimate_tools,
    group_messages,
    split_turns,
)
from ai_agent_engineering.domain import (
    Message,
    ToolCall,
    ToolDefinition,
    ToolSideEffect,
)
from ai_agent_engineering.exceptions import ContextBudgetExceededError, ConversationStructureError


def _call(call_id: str) -> ToolCall:
    return ToolCall(id=call_id, name="calculator", arguments={"a": "1"})


def _tool_turn(call_ids: list[str], question: str = "q") -> list[Message]:
    return [
        Message.user(question),
        Message.assistant(tool_calls=tuple(_call(i) for i in call_ids)),
        *(Message.tool(i, '{"output":{"r":"1"}}') for i in call_ids),
        Message.assistant(f"answer to {question}"),
    ]


def _turn(question: str) -> list[Message]:
    return [Message.user(question), Message.assistant(f"answer to {question}")]


class TestStructure:
    def test_groups_keep_calls_with_results(self) -> None:
        groups = group_messages(_tool_turn(["a", "b"]))
        assert [len(g.messages) for g in groups] == [1, 3, 1]

    @pytest.mark.parametrize(
        "messages",
        [
            [Message.user("x"), Message.tool("a", "{}")],
            [Message.assistant(tool_calls=(_call("a"),)), Message.tool("zzz", "{}")],
            [Message.assistant(tool_calls=(_call("a"), _call("b"))), Message.tool("a", "{}")],
            [Message.assistant(tool_calls=(_call("a"),)), Message.user("next")],
        ],
    )
    def test_invalid_pairings_are_rejected(self, messages: list[Message]) -> None:
        with pytest.raises(ConversationStructureError):
            group_messages(messages)

    def test_open_tool_calls_allowed_only_at_the_end_on_request(self) -> None:
        open_end = [Message.user("x"), Message.assistant(tool_calls=(_call("a"),))]
        assert len(group_messages(open_end, allow_open_tool_calls=True)) == 2
        middle = [*open_end, Message.user("y")]
        with pytest.raises(ConversationStructureError):
            group_messages(middle, allow_open_tool_calls=True)

    def test_split_turns(self) -> None:
        turns = split_turns([*_turn("a"), *_tool_turn(["x"], "b")])
        assert [t[0].content for t in turns] == ["a", "b"]
        assert len(turns[1]) == 4

    def test_split_turns_keeps_leading_block(self) -> None:
        turns = split_turns([Message.assistant("orphan"), *_turn("a")])
        assert len(turns) == 2


class TestEstimation:
    def test_is_conservative_and_deterministic(self) -> None:
        estimator = ApproximateTokenEstimator()
        assert estimator.estimate_text("") == 0
        assert estimator.estimate_text("abc") == 1
        assert estimator.estimate_text("abcd") == 2
        assert estimator.estimate_text("é" * 3) == 2  # counts UTF-8 bytes

    def test_rejects_invalid_ratio(self) -> None:
        with pytest.raises(ValueError, match="bytes_per_token"):
            ApproximateTokenEstimator(0)

    def test_message_estimate_covers_calls_and_provider_state(self) -> None:
        estimator = ApproximateTokenEstimator()
        plain = Message.assistant("hello")
        with_call = Message.assistant("hello", tool_calls=(_call("a"),))
        with_state = plain.model_copy(update={"provider_state": {"x": {"blob": "y" * 300}}})
        assert estimate_message(with_call, estimator) > estimate_message(plain, estimator)
        assert estimate_message(with_state, estimator) >= estimate_message(plain, estimator) + 100

    def test_tools_are_counted(self) -> None:
        tool = ToolDefinition(
            name="t",
            description="d",
            side_effect=ToolSideEffect.READ_ONLY,
            input_schema={"x": "y" * 90},
            output_schema={},
        )
        assert estimate_tools([tool], ApproximateTokenEstimator()) > 30
        assert estimate_tools([], ApproximateTokenEstimator()) == 0


class TestManager:
    def test_no_limits_keeps_everything(self) -> None:
        messages = [Message.system("sys"), *_turn("a"), *_turn("b")]
        prepared = ContextManager().prepare(messages)
        assert prepared.messages == tuple(messages)
        assert prepared.dropped_messages == 0
        assert prepared.estimated_tokens > 0

    def test_drops_whole_old_turns_oldest_first(self) -> None:
        messages = [Message.system("sys"), *_turn("one"), *_turn("two"), *_turn("three")]
        prepared = ContextManager(max_messages=5).prepare(messages)
        assert [m.content for m in prepared.messages] == [
            "sys",
            "two",
            "answer to two",
            "three",
            "answer to three",
        ]
        assert prepared.dropped_messages == 2

    def test_exact_oldest_first_selection(self) -> None:
        messages = [*_turn("one"), *_turn("two"), *_turn("three")]
        prepared = ContextManager(max_messages=4).prepare(messages)
        assert [m.content for m in prepared.messages if m.role.value == "user"] == ["two", "three"]
        assert prepared.dropped_messages == 2

    def test_system_messages_and_current_request_are_always_kept(self) -> None:
        messages = [Message.system("trusted"), *_turn("old"), Message.user("current")]
        prepared = ContextManager(max_messages=2).prepare(messages)
        assert [m.content for m in prepared.messages] == ["trusted", "current"]

    def test_tool_groups_are_never_split(self) -> None:
        history = [*_tool_turn(["a", "b", "c"], "old"), *_turn("mid")]
        current = _tool_turn(["d"], "now")[:3]  # user, assistant calls, tool result (open turn)
        prepared = ContextManager(max_messages=5).prepare([*history, *current])
        group_messages(prepared.messages, allow_open_tool_calls=True)  # still valid
        kept_ids = {m.tool_call_id for m in prepared.messages if m.tool_call_id}
        assert kept_ids == {"d"}  # the old tool turn was dropped as a whole
        assert prepared.messages[0].content == "mid"

    def test_current_turn_with_tool_calls_is_kept_intact_even_if_large(self) -> None:
        current = _tool_turn(["a", "b"], "now")[:4]
        prepared = ContextManager(max_messages=4).prepare([*_turn("old"), *current])
        assert prepared.messages == tuple(current)

    def test_token_budget_trims_by_estimated_tokens(self) -> None:
        big = "w" * 300
        messages = [*_turn(big), *_turn("b"), *_turn("c")]
        full = ContextManager().prepare(messages)
        limited = ContextManager(max_context_tokens=full.estimated_tokens - 50).prepare(messages)
        assert limited.dropped_messages == 2
        assert limited.estimated_tokens <= full.estimated_tokens - 50

    def test_tool_definitions_count_against_the_token_budget(self) -> None:
        tool = ToolDefinition(
            name="t",
            description="d",
            side_effect=ToolSideEffect.READ_ONLY,
            input_schema={"x": "y" * 600},
            output_schema={},
        )
        messages = [*_turn("a"), *_turn("b")]
        without = ContextManager().prepare(messages)
        limit = without.estimated_tokens + 5
        assert ContextManager(max_context_tokens=limit).prepare(messages).dropped_messages == 0
        # The same limit, once tool definitions must fit too, forces the old turn out.
        tool_cost = estimate_tools([tool], ApproximateTokenEstimator())
        estimator = ApproximateTokenEstimator()
        current = sum(estimate_message(m, estimator) for m in messages[2:])
        with_tools = ContextManager(max_context_tokens=tool_cost + current + 1)
        assert with_tools.prepare(messages, [tool]).dropped_messages == 2

    def test_mandatory_context_over_budget_is_an_explicit_error(self) -> None:
        messages = [Message.system("s" * 400), Message.user("hello")]
        with pytest.raises(ContextBudgetExceededError):
            ContextManager(max_context_tokens=20).prepare(messages)
        with pytest.raises(ContextBudgetExceededError):
            ContextManager(max_messages=1).prepare(messages)

    def test_content_is_never_truncated_or_rewritten(self) -> None:
        text = "x" * 5000
        prepared = ContextManager(max_messages=3).prepare([*_turn("old"), Message.user(text)])
        assert prepared.messages[-1].content == text

    def test_malformed_structure_is_rejected(self) -> None:
        with pytest.raises(ConversationStructureError):
            ContextManager().prepare([Message.user("x"), Message.tool("a", "{}")])

    def test_empty_input(self) -> None:
        prepared = ContextManager().prepare([Message.system("only")])
        assert prepared.messages == (Message.system("only"),)

    def test_invalid_limits(self) -> None:
        with pytest.raises(ValueError, match="at least 1"):
            ContextManager(max_messages=0)
        with pytest.raises(ValueError, match="at least 1"):
            ContextManager(max_context_tokens=0)

    def test_is_deterministic(self) -> None:
        messages = [Message.system("s"), *_turn("a"), *_turn("b"), *_turn("c")]
        manager = ContextManager(max_messages=4)
        assert manager.prepare(messages) == manager.prepare(messages)
