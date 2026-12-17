"""Registry of trusted agent definitions."""

from ai_agent_engineering.agents.definition import AgentDefinition
from ai_agent_engineering.exceptions import (
    DuplicateRegistrationError,
    ToolNotFoundError,
    UnknownIdentifierError,
    WorkflowValidationError,
)
from ai_agent_engineering.tools import ToolRegistry


class AgentRegistry:
    """Validated registration, lookup and duplicate rejection.

    Registration checks that every allowed tool exists in the tool registry.
    ``freeze()`` makes the registry read-only; applications should freeze it
    after startup so definitions cannot change at runtime.
    """

    def __init__(self, tools: ToolRegistry) -> None:
        self._tools = tools
        self._agents: dict[str, AgentDefinition] = {}
        self._frozen = False

    def register(self, definition: AgentDefinition) -> None:
        if self._frozen:
            raise WorkflowValidationError(["the agent registry is frozen"])
        if definition.id in self._agents:
            raise DuplicateRegistrationError(
                f"agent '{definition.id}' is already registered", details={"agent": definition.id}
            )
        try:
            self._tools.restricted_to(definition.allowed_tools)
        except ToolNotFoundError:
            raise WorkflowValidationError(
                [f"agent '{definition.id}' allows a tool that is not registered"]
            ) from None
        self._agents[definition.id] = definition

    def get(self, agent_id: str) -> AgentDefinition:
        try:
            return self._agents[agent_id]
        except KeyError:
            raise UnknownIdentifierError(
                f"unknown agent '{agent_id}'", details={"agent": agent_id}
            ) from None

    def __contains__(self, agent_id: object) -> bool:
        return agent_id in self._agents

    def __len__(self) -> int:
        return len(self._agents)

    def list(self) -> tuple[AgentDefinition, ...]:
        return tuple(self._agents[key] for key in sorted(self._agents))

    def freeze(self) -> None:
        self._frozen = True

    @property
    def tools(self) -> ToolRegistry:
        return self._tools
