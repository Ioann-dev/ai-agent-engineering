"""Typed tool contract."""

from abc import ABC, abstractmethod
from typing import ClassVar

from pydantic import BaseModel, ConfigDict

from ai_agent_engineering.domain import ToolDefinition, ToolSideEffect


class ToolModel(BaseModel):
    """Recommended base for tool input and output models: frozen, rejects unknown fields.

    Without ``extra="forbid"`` Pydantic silently drops unexpected arguments,
    hiding model mistakes from the caller.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")


class Tool[InputT: BaseModel, OutputT: BaseModel](ABC):
    """Base class for tools with typed, validated input and output.

    Subclasses declare their metadata as class attributes and implement
    ``execute``. Side-effecting tools must say so explicitly; the default is
    the safer, more restrictive ``SIDE_EFFECTING`` classification.
    """

    name: ClassVar[str]
    description: ClassVar[str]
    input_model: ClassVar[type[BaseModel]]
    output_model: ClassVar[type[BaseModel]]
    side_effect: ClassVar[ToolSideEffect] = ToolSideEffect.SIDE_EFFECTING
    tags: ClassVar[tuple[str, ...]] = ()

    @abstractmethod
    async def execute(self, arguments: InputT) -> OutputT:
        """Run the tool with already-validated arguments."""

    @classmethod
    def definition(cls) -> ToolDefinition:
        """Build the LLM-facing definition (also validates the declared metadata)."""
        return ToolDefinition(
            name=cls.name,
            description=cls.description,
            side_effect=cls.side_effect,
            tags=cls.tags,
            input_schema=cls.input_model.model_json_schema(),
            output_schema=cls.output_model.model_json_schema(),
        )
