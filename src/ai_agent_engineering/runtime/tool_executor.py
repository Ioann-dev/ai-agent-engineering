"""Sequential, policy-enforcing tool executor.

For one call the order is: input size, lookup, argument validation,
authorization, timed invocation, output validation, output size. Authorization
runs immediately before invocation and a denial never reaches the tool.

Tool failures become sanitized ``ToolResult`` errors that are returned to the
model; only a policy denial or an exhausted deadline aborts the execution.
Tools are never retried here: a retry could repeat a side effect.
"""

import asyncio
import time
from typing import Any

from pydantic import BaseModel, ValidationError
from pydantic_core import to_json

from ai_agent_engineering.domain import (
    ErrorCode,
    ErrorInfo,
    TerminationReason,
    ToolCall,
    ToolResult,
    thaw,
)
from ai_agent_engineering.exceptions import PublicToolError, ToolNotFoundError
from ai_agent_engineering.runtime.abort import ExecutionAborted
from ai_agent_engineering.runtime.budget import ExecutionBudget
from ai_agent_engineering.runtime.policy import ToolPolicy
from ai_agent_engineering.runtime.tracer import ExecutionTracer
from ai_agent_engineering.tools import AnyTool, ToolRegistry
from ai_agent_engineering.tracing import EventType

_MAX_TOOL_MESSAGE = 500


class ToolExecutor:
    """Stateless between calls; all per-execution data arrives as arguments."""

    def __init__(self, registry: ToolRegistry, policy: ToolPolicy | None = None) -> None:
        self._registry = registry
        self._policy = policy or ToolPolicy()

    async def execute(
        self, call: ToolCall, *, budget: ExecutionBudget, tracer: ExecutionTracer
    ) -> ToolResult:
        started = time.monotonic()
        tracer.emit(EventType.TOOL_REQUESTED, call_id=call.id, tool=call.name)
        outcome = await self._run(call, budget, tracer)
        duration = round(time.monotonic() - started, 6)
        if isinstance(outcome, ErrorInfo):
            tracer.emit(
                EventType.TOOL_FAILED,
                call_id=call.id,
                tool=call.name,
                error_code=outcome.code.value,
                duration_seconds=duration,
            )
            return ToolResult(call_id=call.id, tool_name=call.name, error=outcome)
        tracer.emit(
            EventType.TOOL_COMPLETED, call_id=call.id, tool=call.name, duration_seconds=duration
        )
        return ToolResult(call_id=call.id, tool_name=call.name, output=outcome)

    async def _run(
        self, call: ToolCall, budget: ExecutionBudget, tracer: ExecutionTracer
    ) -> dict[str, Any] | ErrorInfo:
        limits = budget.limits
        try:
            plain_arguments = thaw(call.arguments)
            raw_input = to_json(plain_arguments)
        except ValueError:
            return _error(ErrorCode.TOOL_VALIDATION, f"invalid arguments for tool '{call.name}'")
        if len(raw_input) > limits.max_tool_input_bytes:
            return _error(
                ErrorCode.TOOL_INPUT_TOO_LARGE, f"input for tool '{call.name}' is too large"
            )
        try:
            tool = self._registry.get(call.name)
        except ToolNotFoundError:
            return _error(ErrorCode.TOOL_NOT_FOUND, f"unknown tool '{call.name}'")
        try:
            arguments = tool.input_model.model_validate(plain_arguments)
        except ValidationError as exc:
            fields = ",".join(
                sorted({".".join(map(str, e["loc"])) or "<root>" for e in exc.errors()})
            )
            return _error(
                ErrorCode.TOOL_VALIDATION,
                f"invalid arguments for tool '{call.name}'",
                details={"fields": fields},
            )
        await self._authorize(tool, call, budget, tracer)
        return await self._invoke(tool, arguments, call, budget)

    async def _authorize(
        self, tool: AnyTool, call: ToolCall, budget: ExecutionBudget, tracer: ExecutionTracer
    ) -> None:
        remaining = budget.remaining_time()
        try:
            async with asyncio.timeout(max(remaining, 0.0)):
                decision = await self._policy.authorize(
                    tool.definition(),
                    execution_id=tracer.execution_id,
                    call_id=call.id,
                    arguments=call.arguments,
                )
        except TimeoutError:
            # The policy turns handler errors into denials, so only the deadline can land here.
            raise budget.deadline_exceeded() from None
        attributes = {"call_id": call.id, "tool": call.name, "reason": decision.reason.value}
        if not decision.allowed:
            tracer.emit(EventType.TOOL_DENIED, **attributes)
            raise ExecutionAborted(
                TerminationReason.POLICY_DENIED,
                ErrorCode.POLICY_DENIED,
                f"tool '{call.name}' was denied by policy",
                details={"tool": call.name, "reason": decision.reason.value},
            )
        tracer.emit(EventType.TOOL_AUTHORIZED, **attributes)

    async def _invoke(
        self, tool: AnyTool, arguments: BaseModel, call: ToolCall, budget: ExecutionBudget
    ) -> dict[str, Any] | ErrorInfo:
        limits = budget.limits
        timeout = budget.timeout_for(limits.tool_timeout_seconds)
        try:
            async with asyncio.timeout(timeout.seconds) as scope:
                output: object = await tool.execute(arguments)
        except TimeoutError:
            if scope.expired() and timeout.is_deadline:
                raise budget.deadline_exceeded() from None
            return _error(ErrorCode.TOOL_TIMEOUT, f"tool '{call.name}' timed out")
        except PublicToolError as exc:
            return _error(ErrorCode.TOOL_EXECUTION, exc.message[:_MAX_TOOL_MESSAGE])
        except Exception:
            return _error(ErrorCode.TOOL_EXECUTION, f"tool '{call.name}' failed unexpectedly")
        return _validate_output(tool, output, call, limits.max_tool_output_bytes)


def _validate_output(
    tool: AnyTool, output: object, call: ToolCall, max_bytes: int
) -> dict[str, Any] | ErrorInfo:
    invalid = _error(
        ErrorCode.TOOL_OUTPUT_INVALID, f"tool '{call.name}' returned an invalid result"
    )
    if not isinstance(output, tool.output_model):
        return invalid
    try:
        validated = tool.output_model.model_validate(output.model_dump(warnings=False))
        data: dict[str, Any] = validated.model_dump(mode="json")
        size = len(to_json(data))
    except (ValidationError, ValueError):
        return invalid
    if size > max_bytes:
        return _error(ErrorCode.TOOL_OUTPUT_TOO_LARGE, f"tool '{call.name}' returned too much data")
    return data


def _error(code: ErrorCode, message: str, *, details: dict[str, str] | None = None) -> ErrorInfo:
    return ErrorInfo(code=code, message=message, details=details or {})
