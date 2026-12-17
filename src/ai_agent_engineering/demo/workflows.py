"""Demonstration workflows: sequential, parallel, and conditionally routed."""

from ai_agent_engineering.workflow import (
    ConditionOperator,
    StepCondition,
    WorkflowDefinition,
    WorkflowLimits,
    WorkflowStep,
)

_LIMITS = WorkflowLimits(
    max_steps=40,
    max_agent_invocations=10,
    max_provider_requests=40,
    max_tool_calls=40,
    max_total_tokens=100_000,
    max_parallel=3,
    timeout_seconds=60,
)

_RESEARCH = WorkflowStep(
    id="research",
    agent_id="research",
    instruction="Look up the glossary term 'idempotency'.",
    include_input=True,
)
_ANALYZE = WorkflowStep(
    id="analyze",
    agent_id="analysis",
    instruction="Analyze the material below.",
    depends_on=("research",),
    receives=("research",),
    include_input=True,
)
_REVIEW = WorkflowStep(
    id="review",
    agent_id="review",
    instruction="Review the analysis below against the quality gate.",
    depends_on=("analyze",),
    receives=("analyze",),
)

SEQUENTIAL = WorkflowDefinition(
    id="engineering-brief",
    name="Engineering brief (sequential)",
    description="Research, then analysis, then review, one step after another.",
    steps=(_RESEARCH, _ANALYZE, _REVIEW),
    output_steps=("review",),
    limits=_LIMITS,
)

PARALLEL = WorkflowDefinition(
    id="parallel-survey",
    name="Parallel survey",
    description="Two independent research steps run concurrently; analysis and review join them.",
    steps=(
        WorkflowStep(
            id="research_a",
            agent_id="research",
            instruction="Look up the glossary term 'idempotency'.",
        ),
        WorkflowStep(
            id="research_b",
            agent_id="research",
            instruction="Look up the glossary term 'exponential backoff'.",
        ),
        WorkflowStep(
            id="analyze",
            agent_id="analysis",
            instruction="Analyze the combined material below.",
            depends_on=("research_a", "research_b"),
            receives=("research_a", "research_b"),
            include_input=True,
        ),
        _REVIEW,
    ),
    output_steps=("review",),
    limits=_LIMITS,
)

ROUTED = WorkflowDefinition(
    id="routed-review",
    name="Routed review",
    description=(
        "Research, analysis and review; then an approved result is analyzed again for "
        "publication while a rejected one is supplemented with more research."
    ),
    steps=(
        _RESEARCH,
        _ANALYZE,
        _REVIEW,
        WorkflowStep(
            id="publish",
            agent_id="analysis",
            instruction="Produce the final measurements for the approved material below.",
            depends_on=("review", "analyze"),
            receives=("analyze",),
            condition=StepCondition(
                step="review", operator=ConditionOperator.STARTS_WITH, value="APPROVED"
            ),
        ),
        WorkflowStep(
            id="supplement",
            agent_id="research",
            instruction="Look up the glossary term 'deadline' to supplement the rejected material.",
            depends_on=("review",),
            condition=StepCondition(
                step="review", operator=ConditionOperator.STARTS_WITH, value="REJECTED"
            ),
        ),
    ),
    output_steps=("publish", "supplement"),
    limits=_LIMITS,
)

DEMO_WORKFLOWS = (SEQUENTIAL, PARALLEL, ROUTED)
