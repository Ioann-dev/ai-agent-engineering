"""Deterministic, read-only demonstration tools. No I/O, no network, no code evaluation."""

from ai_agent_engineering.tools.builtin.calculator import CalculatorTool
from ai_agent_engineering.tools.builtin.reference_lookup import ReferenceLookupTool
from ai_agent_engineering.tools.builtin.text_stats import TextStatsTool
from ai_agent_engineering.tools.builtin.unit_converter import UnitConverterTool
from ai_agent_engineering.tools.registry import ToolRegistry


def register_builtin_tools(registry: ToolRegistry) -> None:
    """Register all built-in demonstration tools."""
    for tool in (CalculatorTool(), TextStatsTool(), UnitConverterTool(), ReferenceLookupTool()):
        registry.register(tool)


__all__ = [
    "CalculatorTool",
    "ReferenceLookupTool",
    "TextStatsTool",
    "UnitConverterTool",
    "register_builtin_tools",
]
