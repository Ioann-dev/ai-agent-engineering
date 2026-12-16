import pytest
from pydantic import BaseModel, Field, ValidationError

from ai_agent_engineering.domain import ErrorCode, ToolCall, ToolSideEffect
from ai_agent_engineering.exceptions import (
    DuplicateToolError,
    PublicToolError,
    ToolExecutionError,
    ToolNotFoundError,
)
from ai_agent_engineering.tools import Tool, ToolRegistry


class EchoInput(BaseModel):
    text: str = Field(min_length=1)
    times: int = Field(default=1, ge=1, le=3)


class EchoOutput(BaseModel):
    text: str


class EchoTool(Tool[EchoInput, EchoOutput]):
    name = "echo"
    description = "Repeat text."
    input_model = EchoInput
    output_model = EchoOutput
    side_effect = ToolSideEffect.READ_ONLY
    tags = ("text",)

    async def execute(self, arguments: EchoInput) -> EchoOutput:
        return EchoOutput(text=arguments.text * arguments.times)


class FailingTool(Tool[EchoInput, EchoOutput]):
    name = "failing"
    description = "Always fails."
    input_model = EchoInput
    output_model = EchoOutput

    async def execute(self, arguments: EchoInput) -> EchoOutput:
        raise ToolExecutionError("expected failure")


class PublicFailingTool(FailingTool):
    name = "public_failing"

    async def execute(self, arguments: EchoInput) -> EchoOutput:
        raise PublicToolError("safe to show")


class CrashingTool(FailingTool):
    name = "crashing"

    async def execute(self, arguments: EchoInput) -> EchoOutput:
        raise RuntimeError("internal path /secret/location")


class BadNameTool(EchoTool):
    name = "Bad-Name"


@pytest.fixture
def registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(EchoTool())
    return registry


def test_definition_exposes_metadata_and_schemas() -> None:
    definition = EchoTool.definition()
    assert definition.name == "echo"
    assert definition.is_read_only
    assert definition.tags == ("text",)
    assert "text" in definition.input_schema["properties"]
    assert "text" in definition.output_schema["properties"]


def test_side_effecting_is_the_default_classification() -> None:
    assert not FailingTool.definition().is_read_only


def test_register_and_lookup(registry: ToolRegistry) -> None:
    assert "echo" in registry
    assert "other" not in registry
    assert len(registry) == 1
    assert isinstance(registry.get("echo"), EchoTool)


def test_duplicate_registration_is_rejected(registry: ToolRegistry) -> None:
    with pytest.raises(DuplicateToolError, match="echo"):
        registry.register(EchoTool())
    assert len(registry) == 1


def test_invalid_tool_metadata_is_rejected_at_registration() -> None:
    with pytest.raises(ValidationError, match="name"):
        ToolRegistry().register(BadNameTool())


def test_unknown_lookup_raises(registry: ToolRegistry) -> None:
    with pytest.raises(ToolNotFoundError, match="missing"):
        registry.get("missing")


def test_definitions_are_sorted() -> None:
    registry = ToolRegistry()
    registry.register(FailingTool())
    registry.register(EchoTool())
    assert [d.name for d in registry.definitions()] == ["echo", "failing"]


async def test_execute_success(registry: ToolRegistry) -> None:
    call = ToolCall(id="c1", name="echo", arguments={"text": "ab", "times": 2})
    result = await registry.execute(call)
    assert result.output == {"text": "abab"}
    assert result.call_id == "c1"
    assert not result.is_error


async def test_execute_unknown_tool_returns_error_result(registry: ToolRegistry) -> None:
    result = await registry.execute(ToolCall(id="c1", name="missing"))
    assert result.error is not None
    assert result.error.code is ErrorCode.TOOL_NOT_FOUND


@pytest.mark.parametrize(
    ("arguments", "field"),
    [({}, "text"), ({"text": ""}, "text"), ({"text": "a", "times": 9}, "times")],
)
async def test_execute_invalid_arguments(
    registry: ToolRegistry, arguments: dict[str, object], field: str
) -> None:
    result = await registry.execute(ToolCall(id="c1", name="echo", arguments=arguments))
    assert result.error is not None
    assert result.error.code is ErrorCode.TOOL_VALIDATION
    assert result.error.details["fields"] == field


async def test_validation_error_does_not_echo_input_values(registry: ToolRegistry) -> None:
    call = ToolCall(id="c1", name="echo", arguments={"text": "a", "times": "sensitive-value"})
    result = await registry.execute(call)
    assert result.error is not None
    assert "sensitive-value" not in result.error.model_dump_json()


async def test_expected_tool_failure_is_reported() -> None:
    registry = ToolRegistry()
    registry.register(FailingTool())
    result = await registry.execute(ToolCall(id="c1", name="failing", arguments={"text": "a"}))
    assert result.error is not None
    assert result.error.message == "tool execution failed"  # plain tool errors are masked
    assert "expected failure" not in result.error.model_dump_json()


async def test_public_tool_error_message_is_reported() -> None:
    registry = ToolRegistry()
    registry.register(PublicFailingTool())
    result = await registry.execute(
        ToolCall(id="c1", name="public_failing", arguments={"text": "a"})
    )
    assert result.error is not None
    assert result.error.message == "safe to show"


async def test_unexpected_exception_is_masked() -> None:
    registry = ToolRegistry()
    registry.register(CrashingTool())
    result = await registry.execute(ToolCall(id="c1", name="crashing", arguments={"text": "a"}))
    assert result.error is not None
    assert result.error.code is ErrorCode.TOOL_EXECUTION
    assert "secret" not in result.error.model_dump_json()
