"""Registry of validated workflow definitions."""

from ai_agent_engineering.agents import AgentRegistry
from ai_agent_engineering.exceptions import (
    DuplicateRegistrationError,
    UnknownIdentifierError,
    WorkflowValidationError,
)
from ai_agent_engineering.workflow.models import WorkflowDefinition
from ai_agent_engineering.workflow.validation import validate_workflow


class WorkflowRegistry:
    """Registration validates the definition against the agent registry up front."""

    def __init__(self, agents: AgentRegistry) -> None:
        self._agents = agents
        self._workflows: dict[str, WorkflowDefinition] = {}
        self._frozen = False

    def register(self, definition: WorkflowDefinition) -> None:
        if self._frozen:
            raise WorkflowValidationError(["the workflow registry is frozen"])
        if definition.id in self._workflows:
            raise DuplicateRegistrationError(
                f"workflow '{definition.id}' is already registered",
                details={"workflow": definition.id},
            )
        validate_workflow(definition, self._agents)
        self._workflows[definition.id] = definition

    def get(self, workflow_id: str) -> WorkflowDefinition:
        try:
            return self._workflows[workflow_id]
        except KeyError:
            raise UnknownIdentifierError(
                f"unknown workflow '{workflow_id}'", details={"workflow": workflow_id}
            ) from None

    def __contains__(self, workflow_id: object) -> bool:
        return workflow_id in self._workflows

    def __len__(self) -> int:
        return len(self._workflows)

    def list(self) -> tuple[WorkflowDefinition, ...]:
        return tuple(self._workflows[key] for key in sorted(self._workflows))

    def freeze(self) -> None:
        self._frozen = True
