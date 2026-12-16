"""Decimal arithmetic with explicitly enumerated operations. Never evaluates expressions."""

from collections.abc import Callable
from decimal import Context, Decimal, DivisionByZero, InvalidOperation, Overflow
from enum import StrEnum

from pydantic import Field

from ai_agent_engineering.domain import ToolSideEffect
from ai_agent_engineering.exceptions import ToolExecutionError
from ai_agent_engineering.tools.base import Tool, ToolModel

NUMBER_PATTERN = r"^-?\d{1,20}(\.\d{1,20})?$"


class Operation(StrEnum):
    ADD = "add"
    SUBTRACT = "subtract"
    MULTIPLY = "multiply"
    DIVIDE = "divide"


_OPERATIONS: dict[Operation, Callable[[Context, Decimal, Decimal], Decimal]] = {
    Operation.ADD: Context.add,
    Operation.SUBTRACT: Context.subtract,
    Operation.MULTIPLY: Context.multiply,
    Operation.DIVIDE: Context.divide,
}


class CalculatorInput(ToolModel):
    operation: Operation
    left: str = Field(pattern=NUMBER_PATTERN, description="Decimal number, e.g. '12.5'.")
    right: str = Field(pattern=NUMBER_PATTERN, description="Decimal number, e.g. '4'.")


class CalculatorOutput(ToolModel):
    result: str


class CalculatorTool(Tool[CalculatorInput, CalculatorOutput]):
    name = "calculator"
    description = "Add, subtract, multiply or divide two decimal numbers (28 significant digits)."
    input_model = CalculatorInput
    output_model = CalculatorOutput
    side_effect = ToolSideEffect.READ_ONLY
    tags = ("demo", "math")

    async def execute(self, arguments: CalculatorInput) -> CalculatorOutput:
        context = Context(prec=28, traps=[DivisionByZero, InvalidOperation, Overflow])
        left, right = Decimal(arguments.left), Decimal(arguments.right)
        try:
            result = _OPERATIONS[arguments.operation](context, left, right)
        except (DivisionByZero, InvalidOperation):
            raise ToolExecutionError("division by zero") from None
        return CalculatorOutput(result="0" if result == 0 else format(result.normalize(), "f"))
