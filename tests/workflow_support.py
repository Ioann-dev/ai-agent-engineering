"""Helpers for building agents and workflows with programmable simulated providers."""

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from ai_agent_engineering.agents import AgentDefinition, AgentExecutor, AgentRegistry
from ai_agent_engineering.domain import ExecutionLimits, MessageRole, TokenUsage
from ai_agent_engineering.infrastructure import text_response
from ai_agent_engineering.llm import LLMRequest, LLMResponse
from ai_agent_engineering.tools import ToolRegistry
from ai_agent_engineering.tools.builtin import register_builtin_tools
from ai_agent_engineering.workflow import (
    StepCondition,
    WorkflowDefinition,
    WorkflowEngine,
    WorkflowLimits,
    WorkflowStep,
)
from tests.support import CallbackProvider

Handler = Callable[[LLMRequest], Awaitable[LLMResponse]]


def agent(agent_id: str, tools: Sequence[str] = (), **limits: Any) -> AgentDefinition:
    return AgentDefinition(
        id=agent_id,
        name=agent_id.title(),
        description=f"{agent_id} test agent",
        instructions=f"You are the {agent_id} agent. TRUSTED-INSTRUCTIONS-{agent_id}",
        allowed_tools=tuple(tools),
        limits=ExecutionLimits(**limits),
    )


def reply(text: str, tokens: int = 10) -> LLMResponse:
    """A final answer reporting exactly ``tokens`` completion tokens and no prompt tokens."""
    return text_response(text).model_copy(
        update={"usage": TokenUsage(prompt_tokens=0, completion_tokens=tokens)}
    )


def constant(text: str, tokens: int = 10) -> Handler:
    async def handler(request: LLMRequest) -> LLMResponse:
        return reply(text, tokens)

    return handler


def user_text(request: LLMRequest) -> str:
    return next(m.content for m in reversed(request.messages) if m.role is MessageRole.USER)


def system_text(request: LLMRequest) -> str:
    return next(m.content for m in request.messages if m.role is MessageRole.SYSTEM)


class Environment:
    def __init__(
        self,
        agents: Sequence[AgentDefinition],
        handlers: Mapping[str, Handler],
        *,
        extra_tools: Sequence[Any] = (),
        **executor_kwargs: Any,
    ) -> None:
        self.tools = ToolRegistry()
        register_builtin_tools(self.tools)
        for tool in extra_tools:
            self.tools.register(tool)
        self.registry = AgentRegistry(self.tools)
        for definition in agents:
            self.registry.register(definition)
        self.providers: list[CallbackProvider] = []
        self.requests: list[tuple[str, LLMRequest]] = []

        def factory(definition: AgentDefinition) -> CallbackProvider:
            inner = handlers[definition.id]

            async def recording(request: LLMRequest) -> LLMResponse:
                self.requests.append((definition.id, request))
                return await inner(request)

            provider = CallbackProvider(recording)
            self.providers.append(provider)
            return provider

        self.executor = AgentExecutor(self.registry, factory, **executor_kwargs)
        self.engine = WorkflowEngine(self.executor, metrics=executor_kwargs.get("metrics"))


def step(step_id: str, agent_id: str | None = None, **kwargs: Any) -> WorkflowStep:
    return WorkflowStep(
        id=step_id,
        agent_id=agent_id or step_id,
        instruction=kwargs.pop("instruction", f"Do {step_id}."),
        **kwargs,
    )


def workflow(
    steps: Sequence[WorkflowStep],
    outputs: Sequence[str] | None = None,
    workflow_id: str = "wf",
    **limits: Any,
) -> WorkflowDefinition:
    return WorkflowDefinition(
        id=workflow_id,
        name="Test workflow",
        description="A workflow for tests.",
        steps=tuple(steps),
        output_steps=tuple(outputs or [steps[-1].id]),
        limits=WorkflowLimits(**limits),
    )


def condition(source: str, operator: str, value: str) -> StepCondition:
    return StepCondition.model_validate({"step": source, "operator": operator, "value": value})


async def sleeper(seconds: float, text: str = "done") -> LLMResponse:
    await asyncio.sleep(seconds)
    return reply(text)
