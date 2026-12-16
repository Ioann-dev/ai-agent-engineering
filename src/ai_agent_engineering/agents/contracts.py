"""Agent contract. Phase 1 defines the interface only; no execution loop exists yet."""

from typing import Protocol, runtime_checkable

from ai_agent_engineering.domain import AgentRequest, AgentResponse


@runtime_checkable
class Agent(Protocol):
    """An asynchronous unit that turns a request into a response."""

    async def run(self, request: AgentRequest) -> AgentResponse: ...
