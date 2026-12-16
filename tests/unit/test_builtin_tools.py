import pytest

from ai_agent_engineering.domain import ErrorCode, ToolCall
from ai_agent_engineering.exceptions import ToolExecutionError
from ai_agent_engineering.tools import ToolRegistry
from ai_agent_engineering.tools.builtin import (
    CalculatorTool,
    ReferenceLookupTool,
    TextStatsTool,
    UnitConverterTool,
    register_builtin_tools,
)
from ai_agent_engineering.tools.builtin.calculator import CalculatorInput, Operation
from ai_agent_engineering.tools.builtin.reference_lookup import GLOSSARY, ReferenceLookupInput
from ai_agent_engineering.tools.builtin.text_stats import TextStatsInput
from ai_agent_engineering.tools.builtin.unit_converter import Unit, UnitConverterInput


def test_all_builtin_tools_are_read_only_and_registered_once() -> None:
    registry = ToolRegistry()
    register_builtin_tools(registry)
    definitions = registry.definitions()
    assert [d.name for d in definitions] == [
        "calculator",
        "reference_lookup",
        "text_stats",
        "unit_converter",
    ]
    assert all(d.is_read_only for d in definitions)


class TestCalculator:
    @pytest.mark.parametrize(
        ("operation", "left", "right", "expected"),
        [
            (Operation.ADD, "0.1", "0.2", "0.3"),
            (Operation.SUBTRACT, "1", "2.5", "-1.5"),
            (Operation.MULTIPLY, "12.5", "4", "50"),
            (Operation.DIVIDE, "1", "3", "0.3333333333333333333333333333"),
            (Operation.SUBTRACT, "5", "5", "0"),
            (Operation.MULTIPLY, "-0", "3", "0"),
        ],
    )
    async def test_operations(
        self, operation: Operation, left: str, right: str, expected: str
    ) -> None:
        output = await CalculatorTool().execute(
            CalculatorInput(operation=operation, left=left, right=right)
        )
        assert output.result == expected

    @pytest.mark.parametrize("left", ["1", "0"])
    async def test_division_by_zero(self, left: str) -> None:
        with pytest.raises(ToolExecutionError, match="division by zero"):
            await CalculatorTool().execute(
                CalculatorInput(operation=Operation.DIVIDE, left=left, right="0")
            )

    @pytest.mark.parametrize(
        "value", ["", "abc", "1e5", "1/2", "NaN", "Infinity", "1" * 21, "1.", ".5"]
    )
    def test_rejects_non_decimal_text(self, value: str) -> None:
        with pytest.raises(ValueError, match="left"):
            CalculatorInput(operation=Operation.ADD, left=value, right="1")

    async def test_large_operands_stay_bounded(self) -> None:
        big = "9" * 20 + "." + "9" * 20
        output = await CalculatorTool().execute(
            CalculatorInput(operation=Operation.MULTIPLY, left=big, right=big)
        )
        assert len(output.result) < 100


class TestTextStats:
    async def test_counts(self) -> None:
        output = await TextStatsTool().execute(TextStatsInput(text="The cat\nthe dog  sat"))
        assert (output.characters, output.words, output.lines, output.unique_words) == (20, 5, 2, 4)

    @pytest.mark.parametrize("text", ["", "x" * 10_001])
    def test_size_bounds(self, text: str) -> None:
        with pytest.raises(ValueError, match="text"):
            TextStatsInput(text=text)


class TestUnitConverter:
    @pytest.mark.parametrize(
        ("value", "source", "target", "expected"),
        [
            ("1", Unit.KILOMETER, Unit.METER, "1000"),
            ("1", Unit.MILE, Unit.KILOMETER, "1.609344"),
            ("12", Unit.INCH, Unit.FOOT, "1"),
            ("1", Unit.POUND, Unit.GRAM, "453.59237"),
            ("100", Unit.CELSIUS, Unit.FAHRENHEIT, "212"),
            ("32", Unit.FAHRENHEIT, Unit.CELSIUS, "0"),
            ("0", Unit.CELSIUS, Unit.KELVIN, "273.15"),
            ("273.15", Unit.KELVIN, Unit.CELSIUS, "0"),
            ("212", Unit.FAHRENHEIT, Unit.KELVIN, "373.15"),
            ("5", Unit.METER, Unit.METER, "5"),
        ],
    )
    async def test_conversions(self, value: str, source: Unit, target: Unit, expected: str) -> None:
        output = await UnitConverterTool().execute(
            UnitConverterInput(value=value, from_unit=source, to_unit=target)
        )
        assert output.value == expected
        assert output.unit is target

    @pytest.mark.parametrize(
        ("source", "target"),
        [(Unit.METER, Unit.KILOGRAM), (Unit.CELSIUS, Unit.METER), (Unit.GRAM, Unit.KELVIN)],
    )
    async def test_incompatible_units(self, source: Unit, target: Unit) -> None:
        with pytest.raises(ToolExecutionError, match="cannot convert"):
            await UnitConverterTool().execute(
                UnitConverterInput(value="1", from_unit=source, to_unit=target)
            )

    def test_unknown_unit_rejected(self) -> None:
        with pytest.raises(ValueError, match="from_unit"):
            UnitConverterInput.model_validate({"value": "1", "from_unit": "parsec", "to_unit": "m"})


class TestReferenceLookup:
    async def test_known_term(self) -> None:
        output = await ReferenceLookupTool().execute(ReferenceLookupInput(term="idempotency"))
        assert output.definition == GLOSSARY["idempotency"]

    async def test_unknown_term_lists_known_terms(self) -> None:
        with pytest.raises(ToolExecutionError, match="idempotency"):
            await ReferenceLookupTool().execute(ReferenceLookupInput(term="nonexistent"))

    @pytest.mark.parametrize("term", ["", "Upper", "../etc/passwd", "a" * 41, "1abc"])
    def test_term_pattern(self, term: str) -> None:
        with pytest.raises(ValueError, match="term"):
            ReferenceLookupInput(term=term)

    def test_glossary_is_read_only(self) -> None:
        with pytest.raises(TypeError):
            GLOSSARY["new"] = "x"  # type: ignore[index]


async def test_registry_path_validates_builtin_inputs() -> None:
    registry = ToolRegistry()
    register_builtin_tools(registry)
    bad = await registry.execute(
        ToolCall(id="c1", name="calculator", arguments={"operation": "pow"})
    )
    assert bad.error is not None
    assert bad.error.code is ErrorCode.TOOL_VALIDATION
