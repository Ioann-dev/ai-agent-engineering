"""Nested data protection: validated domain objects cannot be altered through aliases."""

from typing import Any

import pytest

from ai_agent_engineering.domain import (
    AgentRequest,
    ErrorCode,
    ErrorInfo,
    ExecutionContext,
    Message,
    MessageRole,
    ToolCall,
    ToolDefinition,
    ToolResult,
    ToolSideEffect,
    freeze,
    thaw,
)


def test_caller_changes_after_construction_do_not_leak_in() -> None:
    inner: list[int] = [2]
    items: list[Any] = [1, {"deep": inner}]
    arguments: dict[str, Any] = {"items": items, "name": "x"}
    call = ToolCall(id="c1", name="t", arguments=arguments)
    arguments["name"] = "changed"
    items.append(99)
    inner.append(3)
    assert call.arguments == {"items": (1, {"deep": (2,)}), "name": "x"}


def test_nested_values_cannot_be_mutated_in_place() -> None:
    call = ToolCall(id="c1", name="t", arguments={"items": [1], "nested": {"k": "v"}})
    with pytest.raises(TypeError):
        call.arguments["new"] = 1  # type: ignore[index]
    with pytest.raises(TypeError):
        call.arguments["nested"]["k"] = "changed"
    assert isinstance(call.arguments["items"], tuple)
    assert not hasattr(call.arguments["items"], "append")


def test_default_empty_containers_are_frozen_too() -> None:
    call = ToolCall(id="c1", name="t")
    with pytest.raises(TypeError):
        call.arguments["x"] = 1  # type: ignore[index]
    with pytest.raises(TypeError):
        ErrorInfo(code=ErrorCode.INTERNAL, message="m").details["x"] = "y"  # type: ignore[index]
    with pytest.raises(TypeError):
        Message.user("hi").provider_state["x"] = 1  # type: ignore[index]
    with pytest.raises(TypeError):
        ExecutionContext().metadata["x"] = "y"  # type: ignore[index]


def test_every_nested_mapping_field_is_protected() -> None:
    definition = ToolDefinition(
        name="t",
        description="d",
        side_effect=ToolSideEffect.READ_ONLY,
        input_schema={"properties": {"a": {"type": "string"}}},
        output_schema={},
    )
    result = ToolResult(call_id="c1", tool_name="t", output={"rows": [{"id": 1}]})
    with pytest.raises(TypeError):
        definition.input_schema["properties"]["a"]["type"] = "x"
    with pytest.raises(TypeError):
        result.output["rows"][0]["id"] = 2  # type: ignore[index]


def test_serialization_returns_plain_json_types() -> None:
    call = ToolCall(id="c1", name="t", arguments={"items": [1, {"a": [2]}]})
    dumped = call.model_dump()
    assert dumped["arguments"] == {"items": [1, {"a": [2]}]}
    assert type(dumped["arguments"]) is dict
    assert call.model_dump_json() == ('{"id":"c1","name":"t","arguments":{"items":[1,{"a":[2]}]}}')


def test_round_trip_through_json_preserves_equality() -> None:
    message = Message(
        role=MessageRole.ASSISTANT,
        content="x",
        tool_calls=(ToolCall(id="c1", name="t", arguments={"a": [1, 2]}),),
        provider_state={"openai": {"reasoning_items": [{"id": "rs_1"}]}},
    )
    assert Message.model_validate_json(message.model_dump_json()) == message


def test_nested_models_stay_independent_after_copy() -> None:
    request = AgentRequest(messages=(Message.user("hi"),))
    copy = AgentRequest.model_validate(request.model_dump())
    assert copy == request
    assert copy.messages is not request.messages


def test_freeze_and_thaw_are_inverse_on_json_data() -> None:
    data = {"a": [1, {"b": [True, None, "x"]}], "c": 1.5}
    assert thaw(freeze(data)) == data
    assert type(thaw(freeze(data))["a"]) is list


def test_provider_state_is_assistant_only() -> None:
    with pytest.raises(ValueError, match="provider state"):
        Message(role=MessageRole.USER, content="hi", provider_state={"x": {}})


def test_thawing_also_refuses_pathological_nesting() -> None:
    deep: Any = "leaf"
    for _ in range(200):
        deep = (deep,)
    with pytest.raises(ValueError, match="nested too deeply"):
        thaw(deep)
    with pytest.raises(ValueError, match="nested too deeply"):
        freeze({"a": [deep]})
