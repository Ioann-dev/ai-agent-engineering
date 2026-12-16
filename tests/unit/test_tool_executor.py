import asyncio

import pytest

from ai_agent_engineering.domain import ErrorCode, ErrorInfo, TerminationReason
from ai_agent_engineering.runtime import ToolExecutor, ToolPolicy
from ai_agent_engineering.runtime.abort import ExecutionAborted
from ai_agent_engineering.tools import Tool, ToolRegistry
from ai_agent_engineering.tools.builtin import CalculatorTool, register_builtin_tools
from ai_agent_engineering.tracing import EventType
from tests.support import (
    BadOutputTool,
    BigOutputTool,
    CrashTool,
    HangingApprover,
    RecordingApprover,
    SlowTool,
    WriteNoteTool,
    WrongTypeTool,
    call,
    make_scope,
)


def _registry(*extra: Tool) -> ToolRegistry:  # type: ignore[type-arg]
    registry = ToolRegistry()
    register_builtin_tools(registry)
    for tool in extra:
        registry.register(tool)
    return registry


def _calc(call_id: str = "c1", **overrides: str) -> object:
    arguments = {"operation": "add", "left": "1", "right": "2", **overrides}
    return call(call_id, "calculator", **arguments)


async def test_success_preserves_call_id_and_validates_output() -> None:
    budget, tracer, sink = make_scope()
    result = await ToolExecutor(_registry()).execute(
        _calc("id-7"),  # type: ignore[arg-type]
        budget=budget,
        tracer=tracer,
    )
    assert (result.call_id, result.tool_name, result.output) == (
        "id-7",
        "calculator",
        {"result": "3"},
    )
    kinds = [e.event_type for e in sink.events]
    assert kinds == [
        EventType.TOOL_REQUESTED,
        EventType.TOOL_AUTHORIZED,
        EventType.TOOL_COMPLETED,
    ]


async def test_unknown_tool_is_rejected_without_policy_or_invocation() -> None:
    budget, tracer, sink = make_scope()
    result = await ToolExecutor(_registry()).execute(
        call("c1", "shell"), budget=budget, tracer=tracer
    )
    assert result.error is not None
    assert result.error.code is ErrorCode.TOOL_NOT_FOUND
    assert EventType.TOOL_AUTHORIZED not in [e.event_type for e in sink.events]
    assert sink.events[-1].event_type is EventType.TOOL_FAILED


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"operation": "eval", "left": "1", "right": "2"},
        {"operation": "add", "left": "__import__('os')", "right": "2"},
        {"operation": "add", "left": "1e999999", "right": "2"},
        {"operation": "add", "left": "1", "right": "2", "extra": "x"},
    ],
)
async def test_malformed_arguments_are_rejected_before_policy(arguments: dict[str, str]) -> None:
    budget, tracer, sink = make_scope()
    result = await ToolExecutor(_registry()).execute(
        call("c1", "calculator", **arguments), budget=budget, tracer=tracer
    )
    assert result.error is not None
    assert result.error.code is ErrorCode.TOOL_VALIDATION
    assert "__import__" not in result.error.model_dump_json()
    assert EventType.TOOL_AUTHORIZED not in [e.event_type for e in sink.events]


async def test_oversized_input_is_rejected() -> None:
    budget, tracer, _ = make_scope(max_tool_input_bytes=64)
    result = await ToolExecutor(_registry()).execute(
        call("c1", "text_stats", text="a" * 500), budget=budget, tracer=tracer
    )
    assert result.error is not None
    assert result.error.code is ErrorCode.TOOL_INPUT_TOO_LARGE


async def test_unserializable_input_is_a_validation_error() -> None:
    budget, tracer, _ = make_scope()
    result = await ToolExecutor(_registry()).execute(
        call("c1", "calculator", operation=object()), budget=budget, tracer=tracer
    )
    assert result.error is not None
    assert result.error.code is ErrorCode.TOOL_VALIDATION


async def test_tool_failure_is_sanitized() -> None:
    budget, tracer, _ = make_scope()
    result = await ToolExecutor(_registry(CrashTool())).execute(
        call("c1", "crash"), budget=budget, tracer=tracer
    )
    assert result.error is not None
    assert result.error.code is ErrorCode.TOOL_EXECUTION
    assert "sk-synthetic" not in result.error.model_dump_json()
    assert "/private" not in result.error.model_dump_json()


async def test_expected_tool_error_message_is_returned() -> None:
    budget, tracer, _ = make_scope()
    result = await ToolExecutor(_registry()).execute(
        call("c1", "calculator", operation="divide", left="1", right="0"),
        budget=budget,
        tracer=tracer,
    )
    assert result.error == ErrorInfo(code=ErrorCode.TOOL_EXECUTION, message="division by zero")


@pytest.mark.parametrize(
    ("tool", "name", "limits"),
    [
        (BadOutputTool(), "bad_output", {}),
        (WrongTypeTool(), "wrong_type", {}),
        (BigOutputTool(), "big_output", {"max_tool_output_bytes": 1000}),
    ],
)
async def test_invalid_results_are_rejected(
    tool: Tool,  # type: ignore[type-arg]
    name: str,
    limits: dict[str, int],
) -> None:
    budget, tracer, _ = make_scope(**limits)
    result = await ToolExecutor(_registry(tool)).execute(
        call("c1", name), budget=budget, tracer=tracer
    )
    assert result.output is None
    assert result.error is not None
    assert result.error.code in {ErrorCode.TOOL_OUTPUT_INVALID, ErrorCode.TOOL_OUTPUT_TOO_LARGE}
    if name == "big_output":
        assert result.error.code is ErrorCode.TOOL_OUTPUT_TOO_LARGE
    else:
        assert result.error.code is ErrorCode.TOOL_OUTPUT_INVALID


async def test_tool_timeout_returns_error_and_cancels_the_tool() -> None:
    slow = SlowTool()
    budget, tracer, _ = make_scope(tool_timeout_seconds=0.05, timeout_seconds=30)
    result = await ToolExecutor(_registry(slow)).execute(
        call("c1", "slow", seconds=10), budget=budget, tracer=tracer
    )
    assert result.error is not None
    assert result.error.code is ErrorCode.TOOL_TIMEOUT
    assert slow.cancelled


async def test_deadline_shorter_than_tool_timeout_aborts_execution() -> None:
    budget, tracer, _ = make_scope(tool_timeout_seconds=30, timeout_seconds=0.05)
    with pytest.raises(ExecutionAborted) as info:
        await ToolExecutor(_registry(SlowTool())).execute(
            call("c1", "slow", seconds=10), budget=budget, tracer=tracer
        )
    assert info.value.reason is TerminationReason.DEADLINE_EXCEEDED


class TestAuthorization:
    async def test_denied_side_effect_never_invokes_the_tool(self) -> None:
        tool = WriteNoteTool()
        budget, tracer, sink = make_scope()
        with pytest.raises(ExecutionAborted) as info:
            await ToolExecutor(_registry(tool)).execute(
                call("c1", "write_note", text="x"), budget=budget, tracer=tracer
            )
        assert tool.invocations == 0
        assert info.value.reason is TerminationReason.POLICY_DENIED
        assert info.value.error.code is ErrorCode.POLICY_DENIED
        assert sink.events[-1].event_type is EventType.TOOL_DENIED

    async def test_model_supplied_approval_flag_is_ignored(self) -> None:
        tool = WriteNoteTool()
        budget, tracer, _ = make_scope()
        with pytest.raises(ExecutionAborted):
            await ToolExecutor(_registry(tool)).execute(
                call("c1", "write_note", text="x", approved=True), budget=budget, tracer=tracer
            )
        assert tool.invocations == 0

    async def test_trusted_approval_runs_the_tool_once(self) -> None:
        tool = WriteNoteTool()
        approver = RecordingApprover(True)
        executor = ToolExecutor(_registry(tool), ToolPolicy(approval_handler=approver))
        budget, tracer, _ = make_scope()
        result = await executor.execute(
            call("c1", "write_note", text="x"), budget=budget, tracer=tracer
        )
        assert result.output == {"saved": True}
        assert tool.invocations == 1
        assert approver.requests[0].execution_id == "exec-1"

    async def test_denylisted_read_only_tool_is_denied(self) -> None:
        executor = ToolExecutor(_registry(), ToolPolicy(denylist=["calculator"]))
        budget, tracer, _ = make_scope()
        with pytest.raises(ExecutionAborted) as info:
            await executor.execute(_calc(), budget=budget, tracer=tracer)  # type: ignore[arg-type]
        assert info.value.error.details["reason"] == "denied_by_denylist"

    async def test_hanging_approver_is_bounded_by_the_deadline(self) -> None:
        executor = ToolExecutor(
            _registry(WriteNoteTool()), ToolPolicy(approval_handler=HangingApprover())
        )
        budget, tracer, _ = make_scope(timeout_seconds=0.05)
        with pytest.raises(ExecutionAborted) as info:
            await executor.execute(call("c1", "write_note", text="x"), budget=budget, tracer=tracer)
        assert info.value.reason is TerminationReason.DEADLINE_EXCEEDED

    async def test_cancellation_propagates_from_tool(self) -> None:
        slow = SlowTool()
        budget, tracer, _ = make_scope()
        task = asyncio.create_task(
            ToolExecutor(_registry(slow)).execute(
                call("c1", "slow", seconds=10), budget=budget, tracer=tracer
            )
        )
        await slow.started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert slow.cancelled


def test_calculator_is_registered_read_only() -> None:
    assert CalculatorTool.definition().is_read_only
