"""Deterministic context preparation. Never calls an LLM.

Strategy: keep every leading system message (trusted instructions) and the
current turn (the last user message and everything after it) untouched; drop
whole older turns, oldest first, until the limits fit. Tool-call groups are
never split because turns are only dropped whole. Nothing is summarized or
truncated, so no message is ever rewritten and no untrusted text can enter a
system message.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from ai_agent_engineering.context.estimation import (
    ApproximateTokenEstimator,
    TokenEstimator,
    estimate_message,
    estimate_tools,
)
from ai_agent_engineering.context.structure import group_messages, split_turns
from ai_agent_engineering.domain import Message, MessageRole, ToolDefinition
from ai_agent_engineering.exceptions import ContextBudgetExceededError


@dataclass(frozen=True, slots=True)
class PreparedContext:
    messages: tuple[Message, ...]
    dropped_messages: int
    estimated_tokens: int
    """Estimated input tokens (messages + tool definitions). Not provider-reported."""


class ContextManager:
    """Prepares the message list for one provider request.

    ``max_messages`` limits message count; ``max_context_tokens`` limits the
    *estimated* input tokens including tool definitions. ``None`` disables a limit.
    """

    def __init__(
        self,
        *,
        max_messages: int | None = None,
        max_context_tokens: int | None = None,
        estimator: TokenEstimator | None = None,
    ) -> None:
        if max_messages is not None and max_messages < 1:
            raise ValueError("max_messages must be at least 1")
        if max_context_tokens is not None and max_context_tokens < 1:
            raise ValueError("max_context_tokens must be at least 1")
        self._max_messages = max_messages
        self._max_tokens = max_context_tokens
        self._estimator = estimator or ApproximateTokenEstimator()

    def prepare(
        self, messages: Sequence[Message], tools: Sequence[ToolDefinition] = ()
    ) -> PreparedContext:
        group_messages(messages, allow_open_tool_calls=True)  # reject malformed structure
        leading, history, current = self._partition(messages)
        mandatory = [*leading, *current]
        tool_tokens = estimate_tools(tools, self._estimator)
        costs = [estimate_message(m, self._estimator) for m in messages]
        cost_of = {id(m): c for m, c in zip(messages, costs, strict=True)}

        def totals(kept: Sequence[Message]) -> tuple[int, int]:
            return len(kept), tool_tokens + sum(cost_of[id(m)] for m in kept)

        if self._violates(*totals(mandatory)):
            raise ContextBudgetExceededError(
                "the system instructions and current request exceed the context limits",
                details={"messages": str(len(mandatory))},
            )
        kept_turns = list(history)
        while kept_turns and self._violates(
            *totals([*leading, *(m for turn in kept_turns for m in turn), *current])
        ):
            kept_turns.pop(0)
        kept = [*leading, *(m for turn in kept_turns for m in turn), *current]
        count, tokens = totals(kept)
        return PreparedContext(tuple(kept), len(messages) - count, tokens)

    def _violates(self, count: int, tokens: int) -> bool:
        too_many = self._max_messages is not None and count > self._max_messages
        too_big = self._max_tokens is not None and tokens > self._max_tokens
        return too_many or too_big

    @staticmethod
    def _partition(
        messages: Sequence[Message],
    ) -> tuple[list[Message], list[tuple[Message, ...]], list[Message]]:
        """Split into leading system messages, older turns, and the current turn."""
        index = 0
        while index < len(messages) and messages[index].role is MessageRole.SYSTEM:
            index += 1
        leading = list(messages[:index])
        turns = split_turns(messages[index:])
        if not turns:
            return leading, [], []
        # The current turn is the last one. A trailing block without a user message
        # (for example only assistant messages) is also kept whole.
        return leading, turns[:-1], list(turns[-1])
