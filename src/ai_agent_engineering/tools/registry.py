"""Tool registry: registration, lookup and validated execution."""

from collections.abc import Iterable
from typing import Any

from pydantic import BaseModel, ValidationError

from ai_agent_engineering.domain import ToolCall, ToolDefinition, ToolResult
from ai_agent_engineering.exceptions import (
    AgentEngineeringError,
    DuplicateToolError,
    ToolExecutionError,
    ToolNotFoundError,
    ToolValidationError,
)
from ai_agent_engineering.tools.base import Tool

type AnyTool = Tool[Any, Any]


class ToolRegistry:
    """Holds uniquely named tools and runs model-generated calls safely."""

    def __init__(self) -> None:
        self._tools: dict[str, AnyTool] = {}

    def register(self, tool: AnyTool) -> None:
        """Register a tool. Raises ``DuplicateToolError`` if its name is taken."""
        definition = tool.definition()
        if definition.name in self._tools:
            raise DuplicateToolError(
                f"tool '{definition.name}' is already registered",
                details={"tool": definition.name},
            )
        self._tools[definition.name] = tool

    def get(self, name: str) -> AnyTool:
        """Return a tool by name. Raises ``ToolNotFoundError`` if unknown."""
        try:
            return self._tools[name]
        except KeyError:
            raise ToolNotFoundError(f"unknown tool '{name}'", details={"tool": name}) from None

    def restricted_to(self, names: Iterable[str]) -> "ToolRegistry":
        """A new registry holding only the named tools (the same tool objects).

        Used to give each agent exactly its permitted tools: the model is never
        even offered the others. Unknown names raise ``ToolNotFoundError``.
        """
        subset = ToolRegistry()
        for name in sorted(set(names)):
            subset.register(self.get(name))
        return subset

    def definitions(self) -> tuple[ToolDefinition, ...]:
        """Definitions of all registered tools, sorted by name."""
        return tuple(self._tools[name].definition() for name in sorted(self._tools))

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    async def execute(self, call: ToolCall) -> ToolResult:
        """Execute a tool call and always return a ``ToolResult``.

        Unknown tools, invalid arguments and tool failures become error results
        so they can be reported back to the model. Unexpected exceptions are
        reported generically, without leaking internal details.
        """
        try:
            output = await self._run(call)
        except AgentEngineeringError as exc:
            return ToolResult(call_id=call.id, tool_name=call.name, error=exc.to_error_info())
        except Exception:
            error = ToolExecutionError(
                f"tool '{call.name}' failed unexpectedly", details={"tool": call.name}
            )
            return ToolResult(call_id=call.id, tool_name=call.name, error=error.to_error_info())
        return ToolResult(call_id=call.id, tool_name=call.name, output=output)

    async def _run(self, call: ToolCall) -> dict[str, Any]:
        tool = self.get(call.name)
        try:
            arguments = tool.input_model.model_validate(call.arguments)
        except ValidationError as exc:
            raise ToolValidationError(
                f"invalid arguments for tool '{call.name}'",
                details={"fields": ",".join(_error_fields(exc))},
            ) from None
        result: BaseModel = await tool.execute(arguments)
        return result.model_dump(mode="json")


def _error_fields(exc: ValidationError) -> list[str]:
    return sorted({".".join(str(part) for part in err["loc"]) or "<root>" for err in exc.errors()})
