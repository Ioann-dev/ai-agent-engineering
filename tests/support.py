"""Shared test doubles. Everything here is deterministic and offline."""

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from pydantic import BaseModel

from ai_agent_engineering.domain import (
    AgentRequest,
    ExecutionContext,
    ExecutionLimits,
    Message,
    ToolCall,
    ToolSideEffect,
)
from ai_agent_engineering.llm import LLMRequest, LLMResponse
from ai_agent_engineering.runtime import ApprovalRequest, ExecutionBudget
from ai_agent_engineering.runtime.tracer import ExecutionTracer
from ai_agent_engineering.tools import Tool
from ai_agent_engineering.tracing import InMemoryEventSink


def make_request(text: str = "hello", **limits: Any) -> AgentRequest:
    context = ExecutionContext(limits=ExecutionLimits(**limits))
    return AgentRequest(messages=(Message.user(text),), context=context)


def call(call_id: str, name: str, **arguments: Any) -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments=arguments)


def make_scope(
    **limits: Any,
) -> tuple[ExecutionBudget, ExecutionTracer, InMemoryEventSink]:
    sink = InMemoryEventSink()
    budget = ExecutionBudget(ExecutionLimits(**limits))
    return budget, ExecutionTracer(sink, "exec-1", budget), sink


class RecordingSleep:
    """Injectable sleep that records requested delays and returns immediately."""

    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, delay: float) -> None:
        self.delays.append(delay)


class CallbackProvider:
    def __init__(self, handler: Callable[[LLMRequest], Awaitable[LLMResponse]]) -> None:
        self._handler = handler
        self.calls = 0

    async def complete(self, request: LLMRequest) -> LLMResponse:
        self.calls += 1
        return await self._handler(request)


class RecordingApprover:
    def __init__(self, answer: object) -> None:
        self.answer = answer
        self.requests: list[ApprovalRequest] = []

    async def approve(self, request: ApprovalRequest) -> bool:
        self.requests.append(request)
        return self.answer  # type: ignore[return-value]


class RaisingApprover:
    async def approve(self, request: ApprovalRequest) -> bool:
        raise RuntimeError("approver crashed")


class HangingApprover:
    async def approve(self, request: ApprovalRequest) -> bool:
        await asyncio.sleep(30)
        return True


class NoteInput(BaseModel):
    text: str
    approved: bool = False


class NoteOutput(BaseModel):
    saved: bool


class WriteNoteTool(Tool[NoteInput, NoteOutput]):
    """Side-effecting tool that counts how often it really ran."""

    name = "write_note"
    description = "Pretend to persist a note."
    input_model = NoteInput
    output_model = NoteOutput
    side_effect = ToolSideEffect.SIDE_EFFECTING

    def __init__(self) -> None:
        self.invocations = 0

    async def execute(self, arguments: NoteInput) -> NoteOutput:
        self.invocations += 1
        return NoteOutput(saved=True)


class SleepInput(BaseModel):
    seconds: float = 0.0


class SleepOutput(BaseModel):
    slept: float


class SlowTool(Tool[SleepInput, SleepOutput]):
    name = "slow"
    description = "Sleeps."
    input_model = SleepInput
    output_model = SleepOutput
    side_effect = ToolSideEffect.READ_ONLY

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.cancelled = False

    async def execute(self, arguments: SleepInput) -> SleepOutput:
        self.started.set()
        try:
            await asyncio.sleep(arguments.seconds)
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        return SleepOutput(slept=arguments.seconds)


class TextOutput(BaseModel):
    value: str


class _Empty(BaseModel):
    pass


class _ReadOnlyTool(Tool[_Empty, TextOutput]):
    input_model = _Empty
    output_model = TextOutput
    side_effect = ToolSideEffect.READ_ONLY


class BadOutputTool(_ReadOnlyTool):
    """Returns an object that claims the right type but violates its schema."""

    name = "bad_output"
    description = "Returns invalid data."

    async def execute(self, arguments: _Empty) -> TextOutput:
        return TextOutput.model_construct(value=123)  # type: ignore[arg-type]


class WrongTypeTool(_ReadOnlyTool):
    name = "wrong_type"
    description = "Returns the wrong model."

    async def execute(self, arguments: _Empty) -> TextOutput:
        return SleepOutput(slept=1.0)  # type: ignore[return-value]


class BigOutputTool(_ReadOnlyTool):
    name = "big_output"
    description = "Returns a lot of text."

    async def execute(self, arguments: _Empty) -> TextOutput:
        return TextOutput(value="x" * 5000)


class CrashTool(_ReadOnlyTool):
    name = "crash"
    description = "Raises an unexpected error."

    async def execute(self, arguments: _Empty) -> TextOutput:
        raise RuntimeError("token=sk-synthetic-secret at /private/path")
