"""End-to-end workflows using only the fake provider and built-in tools."""

import runpy
from pathlib import Path

import pytest

from ai_agent_engineering.config import load_settings
from ai_agent_engineering.domain import (
    AgentRequest,
    ExecutionContext,
    ExecutionStatus,
    Message,
    MessageRole,
)
from ai_agent_engineering.infrastructure import (
    FakeLLMProvider,
    text_response,
    tool_call_response,
    tool_calls_response,
)
from ai_agent_engineering.runtime import AgentRuntime, ToolPolicy
from ai_agent_engineering.tools import ToolRegistry
from ai_agent_engineering.tools.builtin import register_builtin_tools
from ai_agent_engineering.tracing import EventType, InMemoryEventSink
from tests.support import RecordingApprover, WriteNoteTool, call, make_request


def _registry() -> ToolRegistry:
    registry = ToolRegistry()
    register_builtin_tools(registry)
    return registry


async def test_research_style_workflow_uses_several_tools() -> None:
    provider = FakeLLMProvider(
        [
            tool_calls_response(
                [
                    call("t1", "unit_converter", value="26.2", from_unit="mi", to_unit="km"),
                    call("t2", "reference_lookup", term="deadline"),
                ]
            ),
            tool_call_response("t3", "text_stats", {"text": "a marathon is long"}),
            text_response("A marathon is about 42.16 km."),
        ]
    )
    sink = InMemoryEventSink()
    runtime = AgentRuntime(provider, _registry(), event_sink=sink)
    report = await runtime.execute(make_request("How long is a marathon in km?"))

    assert report.status is ExecutionStatus.SUCCEEDED
    assert [r.tool_name for r in report.tool_results] == [
        "unit_converter",
        "reference_lookup",
        "text_stats",
    ]
    assert report.tool_results[0].output == {"value": "42.1648128", "unit": "km"}
    assert report.stats.steps == 3
    assert report.stats.tool_calls_succeeded == 3
    # every tool result was visible to the provider before the next answer
    final_request = provider.requests[-1]
    assert sum(m.role is MessageRole.TOOL for m in final_request.messages) == 3
    assert report.response.message is not None
    assert "42.16" in report.response.message.content
    assert sink.events[-1].event_type is EventType.EXECUTION_FINISHED


async def test_model_recovers_from_a_failed_tool_call() -> None:
    provider = FakeLLMProvider(
        [
            tool_call_response(
                "t1", "calculator", {"operation": "divide", "left": "1", "right": "0"}
            ),
            tool_call_response(
                "t2", "calculator", {"operation": "divide", "left": "1", "right": "4"}
            ),
            text_response("The answer is 0.25."),
        ]
    )
    report = await AgentRuntime(provider, _registry()).execute(make_request("1/0 then 1/4"))
    assert report.status is ExecutionStatus.SUCCEEDED
    assert (report.stats.tool_calls_failed, report.stats.tool_calls_succeeded) == (1, 1)
    assert "division by zero" in provider.requests[1].messages[-1].content


async def test_limits_from_settings_are_enforced(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_MAX_STEPS", "2")
    limits = load_settings(env_file=None).execution_limits()
    provider = FakeLLMProvider(
        [tool_call_response(f"t{n}", "text_stats", {"text": "x"}) for n in range(5)]
    )
    request = AgentRequest(
        messages=(Message.user("loop"),), context=ExecutionContext(limits=limits)
    )
    report = await AgentRuntime(provider, _registry()).execute(request)
    assert report.status is ExecutionStatus.LIMIT_EXCEEDED
    assert report.stats.steps == 2


async def test_approved_and_denied_side_effects_in_one_runtime() -> None:
    note = WriteNoteTool()
    registry = _registry()
    registry.register(note)
    script = [tool_call_response("n1", "write_note", {"text": "hello"}), text_response("saved")]

    denied = await AgentRuntime(FakeLLMProvider(script), registry).execute(make_request())
    assert denied.status is ExecutionStatus.POLICY_DENIED
    assert note.invocations == 0

    approver = RecordingApprover(True)
    allowed = await AgentRuntime(
        FakeLLMProvider(script), registry, policy=ToolPolicy(approval_handler=approver)
    ).execute(make_request())
    assert allowed.status is ExecutionStatus.SUCCEEDED
    assert note.invocations == 1
    assert len(approver.requests) == 1


def test_offline_demo_script_runs(capsys: pytest.CaptureFixture[str]) -> None:
    demo = Path(__file__).parents[2] / "examples" / "offline_demo.py"
    runpy.run_path(str(demo), run_name="__main__")
    output = capsys.readouterr().out
    assert "SIMULATED" in output
    assert "status: succeeded (final_response)" in output
    assert "status: policy_denied (policy_denied)" in output
    assert "tool was invoked: False" in output


def test_session_memory_demo_runs_and_shows_its_guarantees(
    capsys: pytest.CaptureFixture[str],
) -> None:
    runpy.run_path(
        str(Path(__file__).parents[2] / "examples" / "session_memory_demo.py"), run_name="__main__"
    )
    output = capsys.readouterr().out
    assert "SIMULATED" in output
    assert "-> EchoLLMProvider" in output
    assert "I can see 2 user message(s)" in output  # memory across turns
    assert "stored messages: alice=4 bob=2" in output  # isolation
    assert "[S U A U]" in output  # trimmed request keeps a valid shape
    assert "status: limit_exceeded (token_limit)" in output
    assert "answer returned to caller: False" in output


def test_live_example_refuses_without_explicit_confirmation(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import sys

    import ai_agent_engineering.infrastructure as infrastructure

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("a provider must not be created without --live")

    monkeypatch.setattr(infrastructure, "create_provider", forbidden)
    monkeypatch.setattr(sys, "argv", ["live_provider.py"])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(
            str(Path(__file__).parents[2] / "examples" / "live_provider.py"), run_name="__main__"
        )
    assert exit_info.value.code == 2
    assert "Pass --live" in capsys.readouterr().out


def test_live_example_with_confirmation_still_requires_explicit_provider_selection(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import sys

    monkeypatch.delenv("AGENT_LLM_PROVIDER", raising=False)
    monkeypatch.chdir(Path(__file__).parents[2] / "tests")  # no .env here
    monkeypatch.setattr(sys, "argv", ["live_provider.py", "--live"])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(
            str(Path(__file__).parents[2] / "examples" / "live_provider.py"), run_name="__main__"
        )
    assert exit_info.value.code == 2
    assert "set it to 'openai' or 'anthropic' explicitly" in capsys.readouterr().out
