import pytest
from pydantic import ValidationError

from ai_agent_engineering.agents import AgentDefinition, AgentRegistry, AgentTask
from ai_agent_engineering.domain import (
    ErrorCode,
    ExecutionLimits,
    ExecutionStatus,
    MessageRole,
    TerminationReason,
)
from ai_agent_engineering.exceptions import (
    DuplicateRegistrationError,
    ToolNotFoundError,
    UnknownIdentifierError,
    WorkflowValidationError,
)
from ai_agent_engineering.infrastructure import tool_call_response
from ai_agent_engineering.tools import ToolRegistry
from ai_agent_engineering.tools.builtin import register_builtin_tools
from tests.support import WriteNoteTool
from tests.workflow_support import Environment, agent, constant, reply, system_text

ADD = {"operation": "add", "left": "1", "right": "2"}


def _registry() -> AgentRegistry:
    tools = ToolRegistry()
    register_builtin_tools(tools)
    return AgentRegistry(tools)


class TestDefinition:
    @pytest.mark.parametrize("bad", ["", "Upper", "1abc", "has space", "x" * 49])
    def test_ids_are_validated(self, bad: str) -> None:
        with pytest.raises(ValidationError):
            agent(bad)

    def test_tools_must_be_unique_and_valid(self) -> None:
        with pytest.raises(ValidationError, match="duplicates"):
            agent("a", ["calculator", "calculator"])
        with pytest.raises(ValidationError, match="invalid tool name"):
            agent("a", ["Bad-Name"])

    def test_definitions_are_immutable_and_sorted(self) -> None:
        definition = agent("a", ["text_stats", "calculator"])
        assert definition.allowed_tools == ("calculator", "text_stats")
        with pytest.raises(ValidationError):
            definition.allowed_tools = ()  # type: ignore[misc]

    def test_unknown_fields_are_rejected(self) -> None:
        with pytest.raises(ValidationError):
            AgentDefinition.model_validate(
                {**agent("a").model_dump(), "api_key": "sk-secret-value"}
            )

    def test_task_bounds(self) -> None:
        with pytest.raises(ValidationError):
            AgentTask(task="")


class TestRegistry:
    def test_register_lookup_list(self) -> None:
        registry = _registry()
        registry.register(agent("b", ["calculator"]))
        registry.register(agent("a"))
        assert [d.id for d in registry.list()] == ["a", "b"]
        assert registry.get("b").allowed_tools == ("calculator",)
        assert "a" in registry
        assert len(registry) == 2

    def test_duplicates_are_rejected(self) -> None:
        registry = _registry()
        registry.register(agent("a"))
        with pytest.raises(DuplicateRegistrationError):
            registry.register(agent("a"))
        assert len(registry) == 1

    def test_unknown_agent(self) -> None:
        with pytest.raises(UnknownIdentifierError):
            _registry().get("ghost")

    def test_allowed_tools_must_exist(self) -> None:
        registry = _registry()
        with pytest.raises(WorkflowValidationError, match="1 problem"):
            registry.register(agent("a", ["no_such_tool"]))
        assert "a" not in registry

    def test_frozen_registry_rejects_changes(self) -> None:
        registry = _registry()
        registry.register(agent("a"))
        registry.freeze()
        with pytest.raises(WorkflowValidationError):
            registry.register(agent("b"))

    def test_restricted_tool_registry(self) -> None:
        registry = _registry()
        subset = registry.tools.restricted_to(["calculator"])
        assert [d.name for d in subset.definitions()] == ["calculator"]
        with pytest.raises(ToolNotFoundError):
            registry.tools.restricted_to(["nope"])


class TestExecution:
    async def test_runs_with_trusted_instructions_in_the_system_message(self) -> None:
        env = Environment([agent("a")], {"a": constant("hello")})
        result = await env.executor.run("a", AgentTask(task="USER-TEXT"))
        assert result.status is ExecutionStatus.SUCCEEDED
        assert result.output == "hello"
        _, request = env.requests[0]
        assert request.messages[0].role is MessageRole.SYSTEM
        assert "TRUSTED-INSTRUCTIONS-a" in system_text(request)
        assert "USER-TEXT" not in system_text(request)

    async def test_the_model_is_offered_only_the_agents_tools(self) -> None:
        env = Environment(
            [agent("narrow", ["calculator"]), agent("wide", ["calculator", "text_stats"])],
            {"narrow": constant("x"), "wide": constant("y")},
        )
        await env.executor.run("narrow", AgentTask(task="t"))
        await env.executor.run("wide", AgentTask(task="t"))
        offered = {name: [t.name for t in request.tools] for name, request in env.requests}
        assert offered == {"narrow": ["calculator"], "wide": ["calculator", "text_stats"]}

    async def test_a_tool_outside_the_allowlist_is_never_run(self) -> None:
        calls = 0

        async def handler(request):  # type: ignore[no-untyped-def]
            nonlocal calls
            calls += 1
            if calls == 1:  # the model asks for a tool it was never offered
                return tool_call_response("c1", "text_stats", {"text": "x"})
            return reply("done")

        env = Environment([agent("narrow", ["calculator"])], {"narrow": handler})
        result = await env.executor.run("narrow", AgentTask(task="t"))
        assert result.stats.tool_calls_attempted == 1
        assert result.stats.tool_calls_succeeded == 0  # rejected: unknown to this agent
        assert result.status is ExecutionStatus.SUCCEEDED

    async def test_side_effecting_tools_stay_denied_without_a_trusted_approver(self) -> None:
        note = WriteNoteTool()

        async def handler(request):  # type: ignore[no-untyped-def]
            return tool_call_response("c1", "write_note", {"text": "x"})

        env = Environment(
            [agent("writer", ["write_note"])], {"writer": handler}, extra_tools=[note]
        )
        result = await env.executor.run("writer", AgentTask(task="t"))
        assert result.status is ExecutionStatus.POLICY_DENIED
        assert result.termination_reason is TerminationReason.POLICY_DENIED
        assert note.invocations == 0

    async def test_limits_can_be_tightened_by_trusted_callers_only(self) -> None:
        env = Environment([agent("a")], {"a": constant("x")})
        limits = ExecutionLimits(max_steps=1)
        result = await env.executor.run("a", AgentTask(task="t"), limits=limits)
        assert result.status is ExecutionStatus.SUCCEEDED

    async def test_result_contains_no_transcript_or_provider_state(self) -> None:
        env = Environment([agent("a")], {"a": constant("x")})
        dumped = (await env.executor.run("a", AgentTask(task="SECRET-PROMPT"))).model_dump_json()
        assert "SECRET-PROMPT" not in dumped
        assert "TRUSTED-INSTRUCTIONS" not in dumped
        assert "provider_state" not in dumped

    async def test_failure_is_reported_without_provider_text(self) -> None:
        from ai_agent_engineering.exceptions import ProviderError

        async def handler(request):  # type: ignore[no-untyped-def]
            raise ProviderError("provider said SECRET-BODY")

        env = Environment([agent("a")], {"a": handler})
        result = await env.executor.run("a", AgentTask(task="t"))
        assert result.status is ExecutionStatus.FAILED
        assert result.error is not None
        assert result.error.code is ErrorCode.PROVIDER
        assert "SECRET-BODY" not in result.model_dump_json()
