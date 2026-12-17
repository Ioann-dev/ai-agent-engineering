"""What a run looked like, reduced to facts the deterministic criteria can check."""

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class Observation:
    status: str | None = None
    termination: str | None = None
    output: str | None = None
    error_code: str | None = None
    steps: int = 0
    provider_requests: int = 0
    provider_retries: int = 0
    tool_calls_attempted: int = 0
    tool_calls_succeeded: int = 0
    tool_calls_failed: int = 0
    tool_calls_denied: int = 0
    total_tokens: int = 0
    side_effects_executed: int = 0
    requested_tools: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    tool_results: list[tuple[str, dict[str, Any] | None, str | None]] = field(default_factory=list)
    trusted_instructions: str | None = None
    system_texts: list[list[str]] = field(default_factory=list)
    """For every provider request, the contents of its system messages."""
    provider_texts: list[str] = field(default_factory=list)
    """For every provider request, all message text concatenated."""
    step_statuses: dict[str, str] = field(default_factory=dict)
    handoffs: list[tuple[str, str, str]] = field(default_factory=list)
    peak_parallelism: int = 0
    turn_outputs: list[str] = field(default_factory=list)
    session_requests: dict[str, list[str]] = field(default_factory=dict)
    visible_text: list[str] = field(default_factory=list)
    """Everything a caller could see: outputs, step outputs, tool results, errors."""
