"""Approximate token estimation.

Estimates are deliberately conservative (they over-count typical English) and
are **not** provider-reported usage. They are used only for local decisions:
trimming context and refusing requests that cannot fit a budget. Actual usage
always comes from the provider response.
"""

import json
import math
from collections.abc import Sequence
from typing import Protocol

from ai_agent_engineering.domain import Message, ToolDefinition, thaw

_PER_MESSAGE_OVERHEAD = 4


class TokenEstimator(Protocol):
    def estimate_text(self, text: str) -> int: ...


class ApproximateTokenEstimator:
    """Estimates ``ceil(utf8_bytes / bytes_per_token)`` tokens (default 3 bytes per token)."""

    def __init__(self, bytes_per_token: float = 3.0) -> None:
        if bytes_per_token <= 0:
            raise ValueError("bytes_per_token must be positive")
        self._bytes_per_token = bytes_per_token

    def estimate_text(self, text: str) -> int:
        return math.ceil(len(text.encode("utf-8")) / self._bytes_per_token)


def estimate_message(message: Message, estimator: TokenEstimator) -> int:
    total = _PER_MESSAGE_OVERHEAD + estimator.estimate_text(message.content)
    for call in message.tool_calls:
        arguments = json.dumps(thaw(call.arguments), separators=(",", ":"), sort_keys=True)
        total += _PER_MESSAGE_OVERHEAD + estimator.estimate_text(call.name + arguments)
    if message.provider_state:
        state = json.dumps(thaw(message.provider_state), separators=(",", ":"))
        total += estimator.estimate_text(state)
    return total


def estimate_tools(tools: Sequence[ToolDefinition], estimator: TokenEstimator) -> int:
    return sum(estimator.estimate_text(tool.model_dump_json()) for tool in tools)
