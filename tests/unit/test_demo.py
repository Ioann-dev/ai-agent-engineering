import json
from typing import Any

import pytest

from ai_agent_engineering.demo import (
    DEMO_AGENTS,
    DEMO_WORKFLOWS,
    MIN_WORDS,
    RoleBasedDemoProvider,
    build_demo_environment,
    demo_provider_for,
)
from ai_agent_engineering.domain import Message, ToolSideEffect
from ai_agent_engineering.llm import LLMRequest
from ai_agent_engineering.workflow import (
    StepStatus,
    WorkflowInput,
    WorkflowStatus,
    validate_workflow,
)

LONG = " ".join(f"word{n}" for n in range(40))


def _request(user: str, *tool_outputs: dict[str, Any], tools: tuple[str, ...] = ()) -> LLMRequest:
    from ai_agent_engineering.domain import ToolDefinition

    definitions = tuple(
        ToolDefinition(
            name=name,
            description="d",
            side_effect=ToolSideEffect.READ_ONLY,
            input_schema={},
            output_schema={},
        )
        for name in tools
    )
    messages = [Message.system("s"), Message.user(user)]
    for index, output in enumerate(tool_outputs):
        from ai_agent_engineering.domain import ToolCall

        call = ToolCall(id=f"call_{index}", name="x")
        messages += [
            Message.assistant(tool_calls=(call,)),
            Message.tool(f"call_{index}", json.dumps(output)),
        ]
    return LLMRequest(messages=tuple(messages), tools=definitions)


def test_demo_agents_have_only_safe_read_only_tools() -> None:
    env = build_demo_environment()
    for definition in DEMO_AGENTS:
        for name in definition.allowed_tools:
            assert env.tools.get(name).side_effect is ToolSideEffect.READ_ONLY
    assert {d.id for d in DEMO_AGENTS} == {"research", "analysis", "review"}


def test_demo_workflows_validate_and_are_registered() -> None:
    env = build_demo_environment()
    for workflow in DEMO_WORKFLOWS:
        validate_workflow(workflow, env.agents)
    assert [w.id for w in env.workflows.list()] == [
        "engineering-brief",
        "parallel-survey",
        "routed-review",
    ]


def test_unknown_role_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown demo role"):
        RoleBasedDemoProvider("hacker")
    assert isinstance(demo_provider_for("demo-review"), RoleBasedDemoProvider)


class TestResearch:
    async def test_looks_up_a_term_mentioned_in_the_request(self) -> None:
        response = await RoleBasedDemoProvider("research").complete(
            _request("Please define exponential backoff", tools=("reference_lookup",))
        )
        assert response.message.tool_calls[0].arguments == {"term": "exponential_backoff"}

    async def test_defaults_when_no_term_is_mentioned(self) -> None:
        response = await RoleBasedDemoProvider("research").complete(
            _request("nothing relevant", tools=("reference_lookup",))
        )
        assert response.message.tool_calls[0].arguments == {"term": "idempotency"}

    async def test_never_calls_a_tool_that_was_not_offered(self) -> None:
        response = await RoleBasedDemoProvider("research").complete(_request("define timeout"))
        assert not response.message.tool_calls
        assert "no lookup tool is permitted" in response.message.content

    async def test_summarizes_the_tool_result_or_reports_failure(self) -> None:
        provider = RoleBasedDemoProvider("research")
        good = await provider.complete(
            _request("x", {"output": {"term": "deadline", "definition": "A point in time."}})
        )
        bad = await provider.complete(_request("x", {"error": {"code": "tool_execution_error"}}))
        assert good.message.content == "RESEARCH term=deadline: A point in time."
        assert "failed" in bad.message.content


class TestAnalysis:
    async def test_measures_only_the_untrusted_blocks(self) -> None:
        user = 'Analyze.\n<untrusted-data source="a">\nBLOCK TEXT\n</untrusted-data>'
        response = await RoleBasedDemoProvider("analysis").complete(
            _request(user, tools=("text_stats", "calculator"))
        )
        assert response.message.tool_calls[0].arguments == {"text": "BLOCK TEXT"}

    async def test_falls_back_to_the_whole_request_without_blocks(self) -> None:
        response = await RoleBasedDemoProvider("analysis").complete(
            _request("plain text", tools=("text_stats",))
        )
        assert response.message.tool_calls[0].arguments == {"text": "plain text"}

    async def test_needs_its_tools(self) -> None:
        response = await RoleBasedDemoProvider("analysis").complete(_request("x"))
        assert "no analysis tool is permitted" in response.message.content

    async def test_averages_with_the_calculator_then_reports(self) -> None:
        provider = RoleBasedDemoProvider("analysis")
        stats = {"output": {"words": 4, "characters": 20, "unique_words": 3, "lines": 1}}
        second = await provider.complete(_request("x", stats, tools=("text_stats", "calculator")))
        assert second.message.tool_calls[0].arguments == {
            "operation": "divide",
            "left": "20",
            "right": "4",
        }
        final = await provider.complete(
            _request("x", stats, {"output": {"result": "5"}}, tools=("text_stats", "calculator"))
        )
        assert final.message.content == "ANALYSIS words=4 unique=3 avg_word_length=5"

    async def test_reports_without_a_calculator_and_handles_tool_errors(self) -> None:
        provider = RoleBasedDemoProvider("analysis")
        stats = {"output": {"words": 4, "characters": 20, "unique_words": 3, "lines": 1}}
        final = await provider.complete(_request("x", stats, tools=("text_stats",)))
        assert final.message.content == "ANALYSIS words=4 unique=3 avg_word_length=n/a"
        failed = await provider.complete(_request("x", {"error": {}}, tools=("text_stats",)))
        assert "failed" in failed.message.content


class TestReview:
    async def test_rejects_unstructured_input(self) -> None:
        response = await RoleBasedDemoProvider("review").complete(_request("no numbers here"))
        assert response.message.content == "REJECTED reason=no_structured_analysis"

    async def test_needs_the_calculator(self) -> None:
        response = await RoleBasedDemoProvider("review").complete(_request("words=50"))
        assert "no_calculator_permitted" in response.message.content

    @pytest.mark.parametrize(
        ("words", "difference", "verdict"),
        [(50, "20", "APPROVED"), (10, "-20", "REJECTED"), (MIN_WORDS, "0", "APPROVED")],
    )
    async def test_verifies_with_the_calculator(
        self, words: int, difference: str, verdict: str
    ) -> None:
        provider = RoleBasedDemoProvider("review")
        asked = await provider.complete(_request(f"words={words}", tools=("calculator",)))
        assert asked.message.tool_calls[0].arguments["right"] == str(MIN_WORDS)
        final = await provider.complete(
            _request(f"words={words}", {"output": {"result": difference}}, tools=("calculator",))
        )
        assert final.message.content.startswith(verdict)


async def test_all_demo_workflows_complete_end_to_end() -> None:
    env = build_demo_environment()
    for workflow in DEMO_WORKFLOWS:
        result = await env.engine.run(workflow, WorkflowInput(input=LONG))
        assert result.status is WorkflowStatus.SUCCEEDED, workflow.id
        assert result.output
        assert all(s.status is not StepStatus.FAILED for s in result.steps)
        assert result.usage.total_tokens > 0
