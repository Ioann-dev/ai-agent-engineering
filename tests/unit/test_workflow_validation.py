import pytest
from pydantic import ValidationError

from ai_agent_engineering.agents import AgentRegistry
from ai_agent_engineering.exceptions import (
    DuplicateRegistrationError,
    UnknownIdentifierError,
    WorkflowValidationError,
)
from ai_agent_engineering.tools import ToolRegistry
from ai_agent_engineering.workflow import WorkflowDefinition, WorkflowRegistry, validate_workflow
from tests.workflow_support import agent, condition, step, workflow


def _agents(*names: str) -> AgentRegistry:
    registry = AgentRegistry(ToolRegistry())
    for name in names:
        registry.register(agent(name))
    return registry


def _problems(definition, agents: AgentRegistry) -> str:  # type: ignore[no-untyped-def]
    with pytest.raises(WorkflowValidationError) as info:
        validate_workflow(definition, agents)
    return " | ".join(info.value.problems)


def test_a_valid_diamond_is_accepted() -> None:
    definition = workflow(
        [
            step("a"),
            step("b", depends_on=("a",)),
            step("c", depends_on=("a",)),
            step("d", depends_on=("b", "c"), receives=("b", "c")),
        ]
    )
    validate_workflow(definition, _agents("a", "b", "c", "d"))


def test_duplicate_step_ids() -> None:
    problems = _problems(workflow([step("a"), step("a")]), _agents("a"))
    assert "duplicate step id 'a'" in problems


def test_unknown_agent() -> None:
    problems = _problems(workflow([step("a", "ghost")]), _agents("a"))
    assert "unknown agent 'ghost'" in problems


def test_unknown_self_and_repeated_dependencies() -> None:
    definition = workflow(
        [step("a", depends_on=("a",)), step("b", depends_on=("zzz", "a", "a"))], outputs=["b"]
    )
    problems = _problems(definition, _agents("a", "b"))
    assert "depends on itself" in problems
    assert "unknown step 'zzz'" in problems
    assert "lists a dependency twice" in problems


@pytest.mark.parametrize(
    "steps",
    [
        [step("a", depends_on=("b",)), step("b", depends_on=("a",))],
        [
            step("a", depends_on=("c",)),
            step("b", depends_on=("a",)),
            step("c", depends_on=("b",)),
            step("ok"),
        ],
    ],
)
def test_cycles_are_rejected(steps: list) -> None:  # type: ignore[type-arg]
    definition = workflow(steps, outputs=[steps[0].id])
    problems = _problems(definition, _agents(*[s.id for s in steps]))
    assert "dependency cycle" in problems
    assert "ok" not in problems


def test_handoff_and_routing_sources_must_be_dependencies() -> None:
    definition = workflow(
        [
            step("a"),
            step("b"),
            step(
                "c",
                depends_on=("a",),
                receives=("b",),
                condition=condition("b", "equals", "x"),
            ),
        ]
    )
    problems = _problems(definition, _agents("a", "b", "c"))
    assert "receives 'b' without depending on it" in problems
    assert "routes on 'b', which is not a dependency" in problems


def test_unknown_output_step() -> None:
    problems = _problems(workflow([step("a")], outputs=["nope"]), _agents("a"))
    assert "unknown output step 'nope'" in problems


def test_every_problem_is_reported_at_once() -> None:
    definition = workflow([step("a", "ghost", depends_on=("zzz",))], outputs=["nope"])
    with pytest.raises(WorkflowValidationError) as info:
        validate_workflow(definition, _agents())
    assert len(info.value.problems) == 3


def test_size_and_shape_limits() -> None:
    with pytest.raises(ValidationError):
        workflow([step(f"s{n}", "a") for n in range(51)], outputs=["s0"])
    with pytest.raises(ValidationError):
        WorkflowDefinition(id="w", name="n", description="d", steps=(step("a"),), output_steps=())
    with pytest.raises(ValidationError):
        step("Bad-Id")
    with pytest.raises(ValidationError):
        condition("a", "matches_regex", "x")  # no expression language


def test_workflow_registry_validates_and_rejects_duplicates() -> None:
    registry = WorkflowRegistry(_agents("a"))
    registry.register(workflow([step("a")], workflow_id="one"))
    with pytest.raises(DuplicateRegistrationError):
        registry.register(workflow([step("a")], workflow_id="one"))
    with pytest.raises(WorkflowValidationError):
        registry.register(workflow([step("a", "ghost")], workflow_id="bad"))
    assert [w.id for w in registry.list()] == ["one"]
    assert "one" in registry
    assert len(registry) == 1
    with pytest.raises(UnknownIdentifierError):
        registry.get("ghost")
    registry.freeze()
    with pytest.raises(WorkflowValidationError):
        registry.register(workflow([step("a")], workflow_id="two"))
