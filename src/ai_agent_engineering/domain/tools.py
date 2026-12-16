"""Tool definitions, calls and results."""

from typing import Self

from pydantic import Field, model_validator

from ai_agent_engineering.domain.base import DomainModel
from ai_agent_engineering.domain.enums import ToolSideEffect
from ai_agent_engineering.domain.errors import ErrorInfo
from ai_agent_engineering.domain.frozen import FrozenJsonObject

TOOL_NAME_PATTERN = r"^[a-z][a-z0-9_]{0,63}$"


class ToolDefinition(DomainModel):
    """Description of a tool that can be offered to an LLM."""

    name: str = Field(pattern=TOOL_NAME_PATTERN)
    description: str = Field(min_length=1, max_length=1000)
    side_effect: ToolSideEffect
    tags: tuple[str, ...] = ()
    input_schema: FrozenJsonObject
    output_schema: FrozenJsonObject

    @property
    def is_read_only(self) -> bool:
        return self.side_effect is ToolSideEffect.READ_ONLY


class ToolCall(DomainModel):
    """A model-generated request to run a tool."""

    id: str = Field(min_length=1, max_length=128)
    name: str = Field(pattern=TOOL_NAME_PATTERN)
    arguments: FrozenJsonObject = Field(default_factory=dict, validate_default=True)


class ToolResult(DomainModel):
    """Outcome of a tool call: exactly one of ``output`` or ``error``."""

    call_id: str = Field(min_length=1, max_length=128)
    tool_name: str = Field(pattern=TOOL_NAME_PATTERN)
    output: FrozenJsonObject | None = None
    error: ErrorInfo | None = None

    @model_validator(mode="after")
    def _exactly_one_outcome(self) -> Self:
        if (self.output is None) == (self.error is None):
            raise ValueError("a tool result must contain exactly one of 'output' or 'error'")
        return self

    @property
    def is_error(self) -> bool:
        return self.error is not None
