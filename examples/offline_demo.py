"""Offline demonstration of the agent runtime.

IMPORTANT: every "model" answer below is SIMULATED. A deterministic scripted
fake provider replays pre-written responses; no language model is involved, no
network is used, and no API key is needed. Run with:

    uv run python examples/offline_demo.py
"""

import asyncio

from ai_agent_engineering.domain import (
    AgentRequest,
    ExecutionContext,
    ExecutionLimits,
    ExecutionReport,
    Message,
    ToolSideEffect,
)
from ai_agent_engineering.infrastructure import FakeLLMProvider, text_response, tool_call_response
from ai_agent_engineering.runtime import AgentRuntime, ToolPolicy
from ai_agent_engineering.tools import Tool, ToolModel, ToolRegistry
from ai_agent_engineering.tools.builtin import register_builtin_tools
from ai_agent_engineering.tracing import InMemoryEventSink


class NoteInput(ToolModel):
    text: str


class NoteOutput(ToolModel):
    saved: bool


class SaveNoteTool(Tool[NoteInput, NoteOutput]):
    """A side-effecting demo tool. It only appends to an in-memory list."""

    name = "save_note"
    description = "Save a note (demo; in-memory only)."
    input_model = NoteInput
    output_model = NoteOutput
    side_effect = ToolSideEffect.SIDE_EFFECTING

    def __init__(self) -> None:
        self.saved_notes: list[str] = []

    async def execute(self, arguments: NoteInput) -> NoteOutput:
        self.saved_notes.append(arguments.text)
        return NoteOutput(saved=True)


def _request(text: str) -> AgentRequest:
    return AgentRequest(
        messages=(Message.system("You are a helpful assistant."), Message.user(text)),
        context=ExecutionContext(limits=ExecutionLimits(max_steps=5, max_tool_calls=5)),
    )


def _print_report(report: ExecutionReport, sink: InMemoryEventSink) -> None:
    for message in report.transcript:
        shown = message.content or f"[tool call: {message.tool_calls[0].name}]"
        print(f"  {message.role.value:>9}: {shown}")
    stats = report.stats
    print(f"  status: {report.status.value} ({report.termination_reason.value})")
    if report.response.error is not None:
        print(f"  error: {report.response.error.code.value}: {report.response.error.message}")
    print(
        f"  usage: prompt={report.usage.prompt_tokens} completion={report.usage.completion_tokens}"
        f" total={report.usage.total_tokens}"
    )
    print(
        f"  stats: steps={stats.steps} provider_requests={stats.provider_requests}"
        f" tool_calls={stats.tool_calls_attempted} (ok={stats.tool_calls_succeeded},"
        f" failed={stats.tool_calls_failed}, denied={stats.tool_calls_denied})"
    )
    print("  trace: " + " > ".join(event.event_type.value for event in sink.events))


async def demo_tool_calling() -> None:
    print("1. Tool calling with a read-only built-in tool")
    registry = ToolRegistry()
    register_builtin_tools(registry)
    provider = FakeLLMProvider(
        [
            tool_call_response(
                "call-1", "calculator", {"operation": "multiply", "left": "12.5", "right": "4"}
            ),
            text_response("12.5 multiplied by 4 is 50."),
        ]
    )
    sink = InMemoryEventSink()
    runtime = AgentRuntime(provider, registry, event_sink=sink)
    _print_report(await runtime.execute(_request("What is 12.5 times 4?")), sink)


async def demo_denied_side_effect() -> None:
    print("2. A side-effecting tool is denied by default")
    note_tool = SaveNoteTool()
    registry = ToolRegistry()
    registry.register(note_tool)
    provider = FakeLLMProvider(
        [tool_call_response("call-1", "save_note", {"text": "remember this"})]
    )
    sink = InMemoryEventSink()
    runtime = AgentRuntime(provider, registry, policy=ToolPolicy(), event_sink=sink)
    _print_report(await runtime.execute(_request("Please save a note.")), sink)
    print(f"  tool was invoked: {bool(note_tool.saved_notes)}")


async def main() -> None:
    print("SIMULATED model responses: deterministic fake provider, not real LLM inference.\n")
    await demo_tool_calling()
    print()
    await demo_denied_side_effect()


if __name__ == "__main__":
    asyncio.run(main())
