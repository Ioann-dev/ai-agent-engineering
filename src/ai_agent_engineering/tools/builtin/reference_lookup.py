"""Lookup of a small, synthetic engineering glossary."""

from types import MappingProxyType

from pydantic import Field

from ai_agent_engineering.domain import ToolSideEffect
from ai_agent_engineering.exceptions import ToolExecutionError
from ai_agent_engineering.tools.base import Tool, ToolModel

GLOSSARY = MappingProxyType(
    {
        "idempotency": (
            "An operation is idempotent if repeating it has the same effect as running it once."
        ),
        "exponential_backoff": (
            "A retry delay that grows by a constant factor after each failed attempt."
        ),
        "deadline": "An absolute point in time after which work is abandoned.",
        "timeout": "A bound on how long a single operation may take.",
        "circuit_breaker": (
            "A guard that stops calls to a failing dependency for a cooling-off period."
        ),
        "least_privilege": "Grant a component only the permissions it needs for its task.",
    }
)


class ReferenceLookupInput(ToolModel):
    term: str = Field(pattern=r"^[a-z][a-z_]{0,39}$", description="Glossary term in snake_case.")


class ReferenceLookupOutput(ToolModel):
    term: str
    definition: str


class ReferenceLookupTool(Tool[ReferenceLookupInput, ReferenceLookupOutput]):
    name = "reference_lookup"
    description = "Look up a synthetic engineering glossary term."
    input_model = ReferenceLookupInput
    output_model = ReferenceLookupOutput
    side_effect = ToolSideEffect.READ_ONLY
    tags = ("demo", "reference")

    async def execute(self, arguments: ReferenceLookupInput) -> ReferenceLookupOutput:
        definition = GLOSSARY.get(arguments.term)
        if definition is None:
            known = ", ".join(sorted(GLOSSARY))
            raise ToolExecutionError(f"unknown term; known terms: {known}")
        return ReferenceLookupOutput(term=arguments.term, definition=definition)
