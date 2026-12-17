"""Helpers shared by the provider adapters (no SDK imports)."""

import json
import math
import re
from collections.abc import Mapping
from typing import Any

from pydantic import ValidationError

from ai_agent_engineering.domain import TokenUsage, ToolCall
from ai_agent_engineering.exceptions import (
    ProviderInvalidRequestError,
    ProviderMalformedResponseError,
)

_SAFE_CODE = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")


def safe_code(value: object) -> str | None:
    """A short provider error identifier, only if it is safe to surface; else ``None``."""
    return value if isinstance(value, str) and _SAFE_CODE.fullmatch(value) else None


def retry_after_seconds(headers: Mapping[str, str]) -> float | None:
    """The documented ``Retry-After`` value in seconds, if present and sane.

    Both providers document it as a number of seconds. Anything else (missing,
    negative, non-numeric, not finite) is ignored rather than guessed at.
    """
    raw = headers.get("retry-after")
    if raw is None:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if math.isfinite(value) and value >= 0 else None


def status_details(status: int | None, code: object = None) -> dict[str, str]:
    details: dict[str, str] = {}
    if status is not None:
        details["status"] = str(status)
    if (cleaned := safe_code(code)) is not None:
        details["provider_code"] = cleaned
    return details


def parse_arguments(raw: str, *, usage: TokenUsage | None = None) -> Mapping[str, Any]:
    """Parse tool arguments sent as a JSON string. Never repairs or fills anything in."""
    try:
        parsed = json.loads(raw)
    except (ValueError, RecursionError):
        raise ProviderMalformedResponseError(
            "tool call arguments are not valid JSON", usage=usage
        ) from None
    if not isinstance(parsed, dict):
        raise ProviderMalformedResponseError("tool call arguments are not an object", usage=usage)
    return parsed


def build_tool_call(
    call_id: object, name: object, arguments: Mapping[str, Any], usage: TokenUsage | None
) -> ToolCall:
    """Create a ToolCall from provider data; a missing or invalid id/name is malformed."""
    if not isinstance(call_id, str) or not call_id or not isinstance(name, str):
        raise ProviderMalformedResponseError("tool call is missing an id or name", usage=usage)
    try:
        return ToolCall(id=call_id, name=name, arguments=arguments)
    except ValidationError:
        raise ProviderMalformedResponseError(
            "tool call has an invalid id or name", usage=usage
        ) from None


def reject_late_system_messages() -> ProviderInvalidRequestError:
    return ProviderInvalidRequestError("system messages must come before all other messages")
