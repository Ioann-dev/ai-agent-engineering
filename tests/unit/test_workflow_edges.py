"""Workflow engine edge cases: defense in depth, internal failures and unusual routing."""

import asyncio
from typing import Any

import pytest
from pydantic import ValidationError

from ai_agent_engineering.agents import AgentResult
from ai_agent_engineering.domain import (
    ErrorCode,
    ErrorInfo,
    ExecutionStats,
    ExecutionStatus,
    TerminationReason,
    TokenUsage,
)
from ai_agent_engineering.infrastructure import tool_call_response
from ai_agent_engineering.llm import LLMRequest, LLMResponse
from ai_agent_engineering.workflow import (
    JoinMode,
    StepStatus,
    WorkflowEngine,
    WorkflowInput,
    WorkflowResult,
    WorkflowStats,
    WorkflowStatus,
    WorkflowTermination,
)
from tests.workflow_support import Environment, agent, condition, constant, reply, step, workflow

INPUT = WorkflowInput(input="edge")


def _stats(steps: int = 1) -> ExecutionStats:
    return ExecutionStats(
        steps=steps,
        provider_requests=steps,
        provider_retries=0,
        tool_calls_attempted=0,
        tool_calls_succeeded=0,
        tool_calls_failed=0,
        tool_calls_denied=0,
        elapsed_seconds=0.0,
    )


class StubExecutor:
    """Stands in for AgentExecutor so the engine's own safeguards can be tested directly."""

    def __init__(self, env: Environment, result: AgentResult | Exception) -> None:
        self.registry = env.registry
        self._result = result

    async def run(self, agent_id: str, task: Any, **kwargs: Any) -> AgentResult:
        if isinstance(self._result, Exception):
            raise self._result
        return self._result.model_copy(update={"agent_id": agent_id})


def _result(status: ExecutionStatus, reason: TerminationReason, tokens: int = 1) -> AgentResult:
    failed = status is not ExecutionStatus.SUCCEEDED
    return AgentResult(
        agent_id="a",
        execution_id="e" * 32,
        status=status,
        termination_reason=reason,
        output=None if failed else "out",
        error=ErrorInfo(code=ErrorCode.LIMIT_EXCEEDED, message="x") if failed else None,
        usage=TokenUsage(completion_tokens=tokens),
        stats=_stats(),
    )


def _engine(env: Environment, result: AgentResult | Exception) -> WorkflowEngine:
    return WorkflowEngine(StubExecutor(env, result))  # type: ignore[arg-type]


class TestSafeguards:
    async def test_the_engine_enforces_the_workflow_limit_even_if_an_agent_overshoots(self) -> None:
        env = Environment([agent("a")], {"a": constant("x")})
        overshoot = _result(ExecutionStatus.SUCCEEDED, TerminationReason.FINAL_RESPONSE, tokens=500)
        result = await _engine(env, overshoot).run(
            workflow([step("a")], max_total_tokens=100), INPUT
        )
        assert result.status is WorkflowStatus.LIMIT_EXCEEDED
        assert result.error is not None
        assert result.error.details["limit"] == "tokens"
        assert result.usage.total_tokens == 500  # the actual figure is still recorded

    async def test_an_unexpected_executor_failure_fails_the_step_cleanly(self) -> None:
        env = Environment([agent("a"), agent("b")], {"a": constant("x"), "b": constant("y")})
        result = await _engine(env, RuntimeError("SECRET-BODY /private")).run(
            workflow([step("a"), step("b", depends_on=("a",))]), INPUT
        )
        assert result.termination is WorkflowTermination.STEP_FAILED
        assert result.steps[0].error is not None
        assert result.steps[0].error.code is ErrorCode.INTERNAL
        assert result.steps[1].status is StepStatus.NOT_RUN
        assert "SECRET-BODY" not in result.model_dump_json()

    async def test_an_agent_timeout_caused_by_the_workflow_deadline_is_a_workflow_timeout(
        self,
    ) -> None:
        env = Environment([agent("a")], {"a": constant("x")})
        timed_out = _result(ExecutionStatus.TIMED_OUT, TerminationReason.DEADLINE_EXCEEDED)
        # workflow deadline (5s) < agent timeout (30s default): the time bound was the workflow's
        result = await _engine(env, timed_out).run(workflow([step("a")], timeout_seconds=5), INPUT)
        assert result.status is WorkflowStatus.TIMED_OUT

    async def test_an_agent_timeout_from_its_own_limit_is_just_a_step_failure(self) -> None:
        env = Environment([agent("a", timeout_seconds=1)], {"a": constant("x")})
        timed_out = _result(ExecutionStatus.TIMED_OUT, TerminationReason.DEADLINE_EXCEEDED)
        result = await _engine(env, timed_out).run(workflow([step("a")], timeout_seconds=60), INPUT)
        assert result.status is WorkflowStatus.FAILED
        assert result.termination is WorkflowTermination.STEP_FAILED

    async def test_an_agents_own_limit_is_a_step_failure_not_a_workflow_budget_failure(
        self,
    ) -> None:
        calls = 0

        async def loop(request: LLMRequest) -> LLMResponse:
            nonlocal calls
            calls += 1
            return tool_call_response(f"c{calls}", "text_stats", {"text": "x"})

        env = Environment([agent("a", ["text_stats"], max_steps=2)], {"a": loop})
        result = await env.engine.run(workflow([step("a")]), INPUT)
        assert result.status is WorkflowStatus.FAILED
        assert result.error is not None
        assert result.error.details == {"step": "a", "cause": "step_limit"}


class TestRoutingEdges:
    async def test_join_any_with_every_dependency_skipped_is_skipped(self) -> None:
        env = Environment(
            [agent("g"), agent("l"), agent("r"), agent("join")],
            {
                "g": constant("NEITHER"),
                "l": constant("L"),
                "r": constant("R"),
                "join": constant("J"),
            },
        )
        definition = workflow(
            [
                step("g"),
                step("l", depends_on=("g",), condition=condition("g", "contains", "LEFT")),
                step("r", depends_on=("g",), condition=condition("g", "contains", "RIGHT")),
                step("join", depends_on=("l", "r"), join=JoinMode.ANY),
            ],
            outputs=["join", "g"],
        )
        result = await env.engine.run(definition, INPUT)
        statuses = {s.step_id: s.status for s in result.steps}
        assert statuses["join"] is StepStatus.SKIPPED
        assert result.output == "NEITHER"  # the first output step that succeeded

    async def test_skipped_sources_are_not_handed_off(self) -> None:
        env = Environment(
            [agent("g"), agent("l"), agent("r"), agent("join")],
            {
                "g": constant("LEFT"),
                "l": constant("FROM-L"),
                "r": constant("FROM-R"),
                "join": constant("J"),
            },
        )
        definition = workflow(
            [
                step("g"),
                step("l", depends_on=("g",), condition=condition("g", "equals", "LEFT")),
                step("r", depends_on=("g",), condition=condition("g", "equals", "RIGHT")),
                step("join", depends_on=("l", "r"), receives=("l", "r"), join=JoinMode.ANY),
            ]
        )
        result = await env.engine.run(definition, INPUT)
        text = next(r for name, r in env.requests if name == "join").messages[-1].content
        assert "FROM-L" in text
        assert "FROM-R" not in text
        assert [h.source_step for h in result.handoffs] == ["l"]

    async def test_a_step_started_in_the_same_pass_as_an_invalid_handoff_is_cancelled_cleanly(
        self,
    ) -> None:
        env = Environment(
            [agent("d"), agent("x"), agent("y")],
            {"d": constant("p" * 300), "x": constant("never-runs"), "y": constant("never")},
        )
        definition = workflow(
            [
                step("d"),
                step("x", depends_on=("d",)),
                step("y", depends_on=("d",), receives=("d",)),
            ],
            outputs=["x"],
            max_handoff_bytes=100,
        )
        result = await env.engine.run(definition, INPUT)
        assert result.termination is WorkflowTermination.HANDOFF_INVALID
        statuses = {s.step_id: s.status for s in result.steps}
        assert statuses["x"] is StepStatus.CANCELLED  # cancelled before its first instruction ran
        assert statuses["y"] is StepStatus.NOT_RUN
        assert not [t for t in asyncio.all_tasks() if t.get_name().startswith("workflow-step-")]

    async def test_a_clock_that_runs_past_the_deadline_stops_the_workflow(self) -> None:
        ticks = iter(range(0, 10_000, 100))
        env = Environment([agent("a"), agent("b")], {"a": constant("x"), "b": constant("y")})
        engine = WorkflowEngine(env.executor, clock=lambda: float(next(ticks)))
        result = await engine.run(
            workflow([step("a"), step("b", depends_on=("a",))], timeout_seconds=1), INPUT
        )
        assert result.status is WorkflowStatus.TIMED_OUT
        assert result.termination is WorkflowTermination.DEADLINE_EXCEEDED


class TestConcurrentTermination:
    async def test_only_the_first_of_two_simultaneous_failures_decides_the_outcome(self) -> None:
        from ai_agent_engineering.exceptions import ProviderAuthenticationError

        async def fail(request: LLMRequest) -> LLMResponse:
            raise ProviderAuthenticationError("x")

        env = Environment([agent("a"), agent("b")], {"a": fail, "b": fail})
        result = await env.engine.run(workflow([step("a"), step("b")], outputs=["a"]), INPUT)
        assert result.termination is WorkflowTermination.STEP_FAILED
        assert result.error is not None
        assert (
            result.error.details["step"] == "a"
        )  # definition order breaks the tie deterministically
        assert {s.status for s in result.steps} == {StepStatus.FAILED}

    async def test_a_cancellation_resistant_step_that_finishes_anyway_is_still_accounted_for(
        self,
    ) -> None:
        from ai_agent_engineering.exceptions import ProviderAuthenticationError

        resistant_started = asyncio.Event()

        async def stubborn(request: LLMRequest) -> LLMResponse:
            resistant_started.set()
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                return reply(
                    "finished despite cancellation"
                )  # cooperative cancellation is only a request
            return reply("late")

        async def fail(request: LLMRequest) -> LLMResponse:
            await resistant_started.wait()
            raise ProviderAuthenticationError("x")

        env = Environment([agent("bad"), agent("stubborn")], {"bad": fail, "stubborn": stubborn})
        result = await env.engine.run(workflow([step("bad"), step("stubborn")]), INPUT)
        assert result.status is WorkflowStatus.FAILED
        by_step = {s.step_id: s for s in result.steps}
        assert by_step["stubborn"].status is StepStatus.SUCCEEDED
        assert by_step["stubborn"].output == "finished despite cancellation"
        assert result.usage.total_tokens > 0


class TestResultConsistency:
    def _build(self, **overrides: Any) -> WorkflowResult:
        fields: dict[str, Any] = {
            "workflow_id": "w",
            "run_id": "r",
            "status": WorkflowStatus.SUCCEEDED,
            "termination": WorkflowTermination.COMPLETED,
            "output": "x",
            "steps": (),
            "usage": TokenUsage(),
            "stats": WorkflowStats(
                agent_invocations=0,
                steps=0,
                provider_requests=0,
                tool_calls=0,
                peak_parallelism=0,
                elapsed_seconds=0,
            ),
        }
        return WorkflowResult.model_validate({**fields, **overrides})

    def test_a_consistent_result_is_accepted(self) -> None:
        assert self._build().status is WorkflowStatus.SUCCEEDED

    def test_termination_must_match_status(self) -> None:
        with pytest.raises(ValidationError, match="does not match status"):
            self._build(status=WorkflowStatus.FAILED)

    def test_success_needs_an_output_and_no_error(self) -> None:
        error = ErrorInfo(code=ErrorCode.INTERNAL, message="x")
        with pytest.raises(ValidationError, match="needs an output"):
            self._build(output=None)
        with pytest.raises(ValidationError, match="needs an output"):
            self._build(error=error)

    def test_failure_needs_an_error(self) -> None:
        with pytest.raises(ValidationError, match="needs an error"):
            self._build(
                status=WorkflowStatus.FAILED,
                termination=WorkflowTermination.STEP_FAILED,
                output=None,
            )


async def _unused() -> LLMResponse:
    return reply("x")
