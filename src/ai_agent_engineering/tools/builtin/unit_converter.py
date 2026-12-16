"""Conversion between a fixed set of length, mass and temperature units."""

from decimal import Context, Decimal
from enum import StrEnum

from pydantic import Field

from ai_agent_engineering.domain import ToolSideEffect
from ai_agent_engineering.exceptions import ToolExecutionError
from ai_agent_engineering.tools.base import Tool, ToolModel
from ai_agent_engineering.tools.builtin.calculator import NUMBER_PATTERN


class Unit(StrEnum):
    METER = "m"
    KILOMETER = "km"
    CENTIMETER = "cm"
    MILLIMETER = "mm"
    MILE = "mi"
    FOOT = "ft"
    INCH = "in"
    KILOGRAM = "kg"
    GRAM = "g"
    POUND = "lb"
    OUNCE = "oz"
    CELSIUS = "c"
    FAHRENHEIT = "f"
    KELVIN = "k"


# (category, factor to the category's base unit); temperature is handled separately.
_LINEAR: dict[Unit, tuple[str, Decimal]] = {
    Unit.METER: ("length", Decimal(1)),
    Unit.KILOMETER: ("length", Decimal(1000)),
    Unit.CENTIMETER: ("length", Decimal("0.01")),
    Unit.MILLIMETER: ("length", Decimal("0.001")),
    Unit.MILE: ("length", Decimal("1609.344")),
    Unit.FOOT: ("length", Decimal("0.3048")),
    Unit.INCH: ("length", Decimal("0.0254")),
    Unit.KILOGRAM: ("mass", Decimal(1)),
    Unit.GRAM: ("mass", Decimal("0.001")),
    Unit.POUND: ("mass", Decimal("0.45359237")),
    Unit.OUNCE: ("mass", Decimal("0.028349523125")),
}
_TEMPERATURE = frozenset({Unit.CELSIUS, Unit.FAHRENHEIT, Unit.KELVIN})
_CONTEXT = Context(prec=15)


class UnitConverterInput(ToolModel):
    value: str = Field(pattern=NUMBER_PATTERN)
    from_unit: Unit
    to_unit: Unit


class UnitConverterOutput(ToolModel):
    value: str
    unit: Unit


class UnitConverterTool(Tool[UnitConverterInput, UnitConverterOutput]):
    name = "unit_converter"
    description = "Convert a value between units of the same kind (length, mass or temperature)."
    input_model = UnitConverterInput
    output_model = UnitConverterOutput
    side_effect = ToolSideEffect.READ_ONLY
    tags = ("demo", "units")

    async def execute(self, arguments: UnitConverterInput) -> UnitConverterOutput:
        value = Decimal(arguments.value)
        source, target = arguments.from_unit, arguments.to_unit
        if source in _TEMPERATURE and target in _TEMPERATURE:
            result = _from_celsius(_to_celsius(value, source), target)
        elif source in _LINEAR and target in _LINEAR and _LINEAR[source][0] == _LINEAR[target][0]:
            base = _CONTEXT.multiply(value, _LINEAR[source][1])
            result = _CONTEXT.divide(base, _LINEAR[target][1])
        else:
            raise ToolExecutionError(f"cannot convert {source.value} to {target.value}")
        text = "0" if result == 0 else format(_CONTEXT.normalize(result), "f")
        return UnitConverterOutput(value=text, unit=target)


def _to_celsius(value: Decimal, unit: Unit) -> Decimal:
    match unit:
        case Unit.FAHRENHEIT:
            return _CONTEXT.divide(_CONTEXT.multiply(value - 32, Decimal(5)), Decimal(9))
        case Unit.KELVIN:
            return value - Decimal("273.15")
        case _:
            return value


def _from_celsius(celsius: Decimal, unit: Unit) -> Decimal:
    match unit:
        case Unit.FAHRENHEIT:
            return _CONTEXT.divide(_CONTEXT.multiply(celsius, Decimal(9)), Decimal(5)) + 32
        case Unit.KELVIN:
            return celsius + Decimal("273.15")
        case _:
            return celsius
