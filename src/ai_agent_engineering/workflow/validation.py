"""Static validation of workflow definitions (run before any execution)."""

from collections import Counter

from ai_agent_engineering.agents.registry import AgentRegistry
from ai_agent_engineering.exceptions import WorkflowValidationError
from ai_agent_engineering.workflow.models import WorkflowDefinition


def validate_workflow(definition: WorkflowDefinition, agents: AgentRegistry) -> None:
    """Raise ``WorkflowValidationError`` listing every problem found.

    Checks: duplicate step ids, unknown agents, unknown/self/duplicate
    dependencies, handoff and routing sources that are not dependencies, unknown
    output steps, and dependency cycles (so no recursion is possible).
    """
    problems: list[str] = []
    ids = [step.id for step in definition.steps]
    known = set(ids)
    for step_id, count in Counter(ids).items():
        if count > 1:
            problems.append(f"duplicate step id '{step_id}'")
    for step in definition.steps:
        if step.agent_id not in agents:
            problems.append(f"step '{step.id}' uses unknown agent '{step.agent_id}'")
        if len(set(step.depends_on)) != len(step.depends_on):
            problems.append(f"step '{step.id}' lists a dependency twice")
        for dependency in step.depends_on:
            if dependency == step.id:
                problems.append(f"step '{step.id}' depends on itself")
            elif dependency not in known:
                problems.append(f"step '{step.id}' depends on unknown step '{dependency}'")
        for source in step.receives:
            if source not in step.depends_on:
                problems.append(f"step '{step.id}' receives '{source}' without depending on it")
        if step.condition is not None and step.condition.step not in step.depends_on:
            problems.append(
                f"step '{step.id}' routes on '{step.condition.step}', which is not a dependency"
            )
    for output in definition.output_steps:
        if output not in known:
            problems.append(f"unknown output step '{output}'")
    problems.extend(_cycle_problems(definition))
    if problems:
        raise WorkflowValidationError(problems)


def _cycle_problems(definition: WorkflowDefinition) -> list[str]:
    known = {step.id for step in definition.steps}
    remaining = {
        step.id: {d for d in step.depends_on if d in known and d != step.id}
        for step in definition.steps
    }
    resolved: set[str] = set()
    while True:
        ready = [
            step for step, deps in remaining.items() if step not in resolved and deps <= resolved
        ]
        if not ready:
            break
        resolved.update(ready)
    stuck = sorted(set(remaining) - resolved)
    if not stuck:
        return []
    # A node that only depends on itself is reported as a self-dependency already.
    cyclic = [s for s in stuck if any(d in stuck for d in remaining[s]) or s in remaining[s]]
    return [f"dependency cycle involving {', '.join(cyclic or stuck)}"]
