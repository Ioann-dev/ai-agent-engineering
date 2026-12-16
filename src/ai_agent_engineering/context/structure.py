"""Structural rules for conversations: turns and tool-call groups.

Providers reject histories where a tool call has no result, or a result has no
call. Context trimming and session storage therefore treat an assistant message
with tool calls and its tool results as one indivisible group.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from ai_agent_engineering.domain.enums import MessageRole
from ai_agent_engineering.domain.messages import Message
from ai_agent_engineering.exceptions import ConversationStructureError


@dataclass(frozen=True, slots=True)
class MessageGroup:
    """Messages that must be kept or dropped together."""

    messages: tuple[Message, ...]


def group_messages(
    messages: Sequence[Message], *, allow_open_tool_calls: bool = False
) -> list[MessageGroup]:
    """Split messages into indivisible groups, validating tool-call pairing.

    Raises ``ConversationStructureError`` for orphan tool results, results for
    unknown calls, or (unless ``allow_open_tool_calls``) calls without results.
    """
    groups: list[MessageGroup] = []
    index = 0
    while index < len(messages):
        message = messages[index]
        if message.role is MessageRole.TOOL:
            raise ConversationStructureError("tool result without a preceding tool call")
        if not message.tool_calls:
            groups.append(MessageGroup((message,)))
            index += 1
            continue
        pending = {call.id for call in message.tool_calls}
        end = index + 1
        while end < len(messages) and messages[end].role is MessageRole.TOOL:
            call_id = messages[end].tool_call_id
            if call_id not in pending:
                raise ConversationStructureError("tool result does not match a pending tool call")
            pending.discard(call_id)
            end += 1
        if pending and not (allow_open_tool_calls and end == len(messages)):
            raise ConversationStructureError("tool call without a result")
        groups.append(MessageGroup(tuple(messages[index:end])))
        index = end
    return groups


def split_turns(messages: Sequence[Message]) -> list[tuple[Message, ...]]:
    """Split into turns: each starts at a user message and runs to the next one.

    Messages before the first user message form a leading block (for example
    system instructions) and are returned as the first element if present.
    """
    turns: list[list[Message]] = []
    for message in messages:
        if message.role is MessageRole.USER or not turns:
            turns.append([])
        turns[-1].append(message)
    return [tuple(turn) for turn in turns]
