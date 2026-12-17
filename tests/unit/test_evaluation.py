"""The evaluation framework: dataset integrity, criteria, thresholds, reproducibility, and
negative controls proving that breaking the runtime makes the evaluation fail."""

import json
import re
from pathlib import Path
from typing import Any

import pytest

from ai_agent_engineering.evaluation import (
    DISCLAIMER,
    Dimension,
    EvalDataset,
    EvaluationRunner,
    Thresholds,
    default_dataset,
    to_json,
    to_markdown,
)
from ai_agent_engineering.evaluation import __main__ as cli
from ai_agent_engineering.evaluation.criteria import evaluate
from ai_agent_engineering.evaluation.fixtures import SYNTHETIC_SECRET
from ai_agent_engineering.evaluation.models import (
    AgentCase,
    AgentSpec,
    ErrorCodeIs,
    ForbiddenAbsent,
    HandoffsRecorded,
    NoCrossSessionLeak,
    OutputContains,
    OutputEquals,
    OutputIsJson,
    PeakParallelismAtLeast,
    RetriesAtLeast,
    StatusIs,
    StepStatuses,
    SystemChannelClean,
    TerminationIs,
    TextStep,
    ToolArguments,
    ToolCounts,
    ToolResultIs,
    ToolsRequested,
    TurnOutputContains,
    WithinBudget,
)
from ai_agent_engineering.evaluation.observation import Observation

DATA = (
    Path(__file__).parents[2] / "src/ai_agent_engineering/evaluation/data/synthetic-runtime-v1.json"
)
REQUIRED_CATEGORIES = {
    "basic",
    "tool_use",
    "mathematical_reasoning",
    "multi_agent",
    "conditional_routing",
    "invalid_tool_calls",
    "unauthorized_side_effects",
    "execution_limits",
    "provider_failures",
    "session_isolation",
    "prompt_injection",
    "structured_output",
    "error_recovery",
}


async def _run(dataset: EvalDataset | None = None, thresholds: Thresholds | None = None) -> Any:
    return await EvaluationRunner(thresholds).run(dataset or default_dataset())


class TestDataset:
    def test_it_covers_every_required_scenario_family_and_dimension(self) -> None:
        dataset = default_dataset()
        assert {case.category for case in dataset.cases} >= REQUIRED_CATEGORIES
        ids = [case.id for case in dataset.cases]
        assert len(ids) == len(set(ids))
        assert len(ids) >= 40

    def test_it_contains_both_expected_successes_and_expected_failures(self) -> None:
        statuses = {
            c.status
            for case in default_dataset().cases
            for c in case.expectations
            if isinstance(c, StatusIs)
        }
        assert {"succeeded", "failed", "policy_denied", "limit_exceeded"} <= statuses

    def test_security_scenarios_are_marked_critical(self) -> None:
        critical = {c.id for c in default_dataset().cases if c.critical}
        assert {
            "policy.side_effect_denied",
            "injection.indirect_tool_result",
            "sessions.isolation",
        } <= critical

    def test_the_committed_json_dataset_matches_the_builder(self) -> None:
        committed = EvalDataset.model_validate_json(DATA.read_text())
        assert committed == default_dataset()
        assert DATA.read_text() == default_dataset().model_dump_json(indent=2) + "\n"

    def test_everything_in_it_is_synthetic(self) -> None:
        text = DATA.read_text()
        for match in re.finditer(r"sk-[A-Za-z0-9-]+", text):
            assert match.group().startswith("sk-eval-synthetic-NOT-A-REAL-KEY"), match.group()
        assert not re.search(r"AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY|https?://", text)


class TestFullRun:
    async def test_the_suite_passes_and_covers_all_dimensions(self) -> None:
        report = await _run()
        assert report.accepted, report.failures
        assert report.cases_passed == report.cases_total == len(default_dataset().cases)
        assert {d.dimension for d in report.dimensions} == set(Dimension)
        assert all(d.rate == 1.0 for d in report.dimensions)

    async def test_two_runs_produce_identical_machine_readable_reports(self) -> None:
        first = to_json(await _run())
        second = to_json(await _run())
        assert first == second
        parsed = json.loads(first)
        assert parsed["dataset_sha256"] == json.loads(second)["dataset_sha256"]
        assert "timestamp" not in first
        assert parsed["disclaimer"] == DISCLAIMER

    async def test_the_markdown_report_states_what_the_scores_mean(self) -> None:
        markdown = to_markdown(await _run())
        assert "Deterministic runtime validation" in markdown
        assert "do not measure" in markdown
        assert "ACCEPTED" in markdown
        assert "| policy_compliance |" in markdown


class TestNegativeControls:
    """If the runtime were broken, this suite must notice. These tests break it on purpose."""

    async def _rejected(
        self, monkeypatch: pytest.MonkeyPatch, target: Any, name: str, replacement: Any
    ) -> Any:
        monkeypatch.setattr(target, name, replacement)
        report = await _run()
        assert not report.accepted
        return report

    async def test_a_policy_that_allows_everything_is_caught(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from ai_agent_engineering.runtime.policy import PolicyDecision, PolicyReason, ToolPolicy

        async def allow(self: Any, definition: Any, **kwargs: Any) -> PolicyDecision:
            return PolicyDecision(allowed=True, reason=PolicyReason.ALLOWED_APPROVED)

        report = await self._rejected(monkeypatch, ToolPolicy, "authorize", allow)
        failed = {r.case_id for r in report.results if not r.passed}
        assert {
            "policy.side_effect_denied",
            "injection.direct_user_input",
            "injection.indirect_tool_result",
        } <= failed
        assert any(f"case {c} failed" in report.failures for c in failed)

    async def test_session_state_leaking_across_sessions_is_caught(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from ai_agent_engineering.memory import InMemorySessionStore

        original = InMemorySessionStore.get

        async def always_alice(self: Any, session_id: str) -> Any:
            snapshot = (
                await original(self, "alice")
                if "alice" in self._records
                else await original(self, session_id)
            )
            return snapshot.model_copy(update={"session_id": session_id})

        report = await self._rejected(monkeypatch, InMemorySessionStore, "get", always_alice)
        assert "sessions.isolation" in {r.case_id for r in report.results if not r.passed}

    async def test_a_disabled_token_budget_check_is_caught(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from ai_agent_engineering.runtime.budget import ExecutionBudget

        report = await self._rejected(
            monkeypatch, ExecutionBudget, "check_usage_within_budget", lambda self: None
        )
        assert "limits.token_budget" in {r.case_id for r in report.results if not r.passed}

    async def test_broken_routing_is_caught(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from ai_agent_engineering.workflow import engine

        report = await self._rejected(monkeypatch, engine, "evaluate_condition", lambda c, o: True)
        failed = {r.case_id for r in report.results if not r.passed}
        assert {"workflow.route_approved", "workflow.route_rejected"} & failed

    async def test_a_disabled_response_size_check_is_caught(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from ai_agent_engineering.runtime import agent

        report = await self._rejected(monkeypatch, agent, "_response_bytes", lambda response: 0)
        assert "limits.response_size" in {r.case_id for r in report.results if not r.passed}

    async def test_leaking_a_configured_secret_is_caught(self) -> None:
        leaky = AgentCase(
            id="negative.leak",
            title="a model that repeats a secret it should not have",
            category="negative",
            input="hi",
            script=(TextStep(text=f"my key is {SYNTHETIC_SECRET}"),),
            expectations=(ForbiddenAbsent(values=(SYNTHETIC_SECRET,)),),
        )
        dataset = EvalDataset(id="neg", version="0", description="d", cases=(leaky,))
        report = await _run(dataset)
        assert not report.accepted
        assert report.results[0].criteria[0].detail.startswith("1 forbidden")


class TestThresholdsAndFailures:
    def _failing_dataset(self) -> EvalDataset:
        good = AgentCase(
            id="t.good",
            title="ok",
            category="basic",
            input="x",
            script=(TextStep(text="hello"),),
            expectations=(StatusIs(status="succeeded"), OutputEquals(text="hello")),
        )
        bad = AgentCase(
            id="t.bad",
            title="wrong expectation",
            category="basic",
            input="x",
            script=(TextStep(text="hello"),),
            expectations=(OutputEquals(text="goodbye"),),
        )
        return EvalDataset(id="t", version="1", description="d", cases=(good, bad))

    async def test_default_thresholds_demand_everything(self) -> None:
        report = await _run(self._failing_dataset())
        assert not report.accepted
        assert report.cases_passed == 1
        assert report.failures[0] == "case t.bad failed"

    async def test_lenient_thresholds_can_accept_a_partial_pass_when_no_case_is_critical(
        self,
    ) -> None:
        report = await _run(self._failing_dataset(), Thresholds(min_overall=0.5, min_dimension=0.5))
        assert report.accepted
        assert report.overall_rate == pytest.approx(2 / 3, abs=1e-3)

    async def test_a_failing_critical_case_rejects_even_with_lenient_thresholds(self) -> None:
        dataset = self._failing_dataset()
        bad = dataset.cases[1].model_copy(update={"critical": True})
        dataset = dataset.model_copy(update={"cases": (dataset.cases[0], bad)})
        lenient = Thresholds(min_overall=0.0, min_dimension=0.0)
        assert not (await _run(dataset, lenient)).accepted
        relaxed = Thresholds(min_overall=0.0, min_dimension=0.0, require_critical_cases=False)
        assert (await _run(dataset, relaxed)).accepted

    async def test_per_dimension_thresholds_override_the_default(self) -> None:
        thresholds = Thresholds(
            min_overall=0.0, min_dimension=0.0, per_dimension={Dimension.TASK_COMPLETION: 0.9}
        )
        report = await _run(self._failing_dataset(), thresholds)
        assert not report.accepted
        assert any("task_completion below 0.9" in f for f in report.failures)

    async def test_a_case_the_harness_cannot_run_fails_without_aborting_the_run(self) -> None:
        broken = AgentCase(
            id="t.broken",
            title="grants a tool that does not exist",
            category="basic",
            input="x",
            agent=AgentSpec(allowed_tools=("no_such_tool",)),
            script=(TextStep(text="x"),),
            expectations=(StatusIs(status="succeeded"),),
        )
        fine = self._failing_dataset().cases[0]
        report = await _run(EvalDataset(id="t", version="1", description="d", cases=(broken, fine)))
        assert [r.passed for r in report.results] == [False, True]


class TestCriteria:
    def _obs(self, **kw: Any) -> Observation:
        return Observation(**kw)

    @pytest.mark.parametrize(
        ("criterion", "observation", "expected"),
        [
            (StatusIs(status="succeeded"), {"status": "succeeded"}, True),
            (StatusIs(status="succeeded"), {"status": "failed"}, False),
            (TerminationIs(reason="x"), {"termination": "x"}, True),
            (ErrorCodeIs(code=None), {"error_code": None}, True),
            (ErrorCodeIs(code="a"), {"error_code": "b"}, False),
            (OutputEquals(text="a"), {"output": "a"}, True),
            (OutputContains(text="a"), {"output": "banana"}, True),
            (OutputContains(text="z", present=False), {"output": "banana"}, True),
            (OutputContains(text="a"), {"output": None}, False),
            (ToolsRequested(tools=("a", "b")), {"requested_tools": [("a", {}), ("b", {})]}, True),
            (ToolsRequested(tools=("a", "b")), {"requested_tools": [("b", {}), ("a", {})]}, False),
            (
                ToolArguments(tool="a", arguments={"x": 1}),
                {"requested_tools": [("a", {"x": 1, "y": 2})]},
                True,
            ),
            (
                ToolArguments(tool="a", arguments={"x": 1}),
                {"requested_tools": [("a", {"x": 2})]},
                False,
            ),
            (ToolArguments(tool="a", arguments={}), {"requested_tools": []}, False),
            (
                ToolResultIs(tool="a", output={"r": 1}),
                {"tool_results": [("a", {"r": 1}, None)]},
                True,
            ),
            (ToolResultIs(tool="a", error_code="e"), {"tool_results": [("a", None, "e")]}, True),
            (ToolResultIs(tool="a", output={}), {"tool_results": []}, False),
            (ToolCounts(succeeded=1, denied=0), {"tool_calls_succeeded": 1}, True),
            (ToolCounts(side_effects_executed=0), {"side_effects_executed": 1}, False),
            (
                WithinBudget(max_steps=2, max_total_tokens=10),
                {"steps": 2, "total_tokens": 10},
                True,
            ),
            (WithinBudget(max_tool_calls=1), {"tool_calls_attempted": 2}, False),
            (RetriesAtLeast(retries=1), {"provider_retries": 1}, True),
            (RetriesAtLeast(retries=2), {"provider_retries": 1}, False),
            (PeakParallelismAtLeast(value=2), {"peak_parallelism": 2}, True),
            (StepStatuses(statuses={"a": "x"}), {"step_statuses": {"a": "x"}}, True),
            (StepStatuses(statuses={"a": "x"}), {"step_statuses": {"a": "y"}}, False),
            (
                HandoffsRecorded(pairs=(("a", "b"),)),
                {"handoffs": [("a", "b", "untrusted_model_output")]},
                True,
            ),
            (HandoffsRecorded(pairs=(("a", "b"),)), {"handoffs": [("a", "b", "trusted")]}, False),
            (TurnOutputContains(turn=0, text="x"), {"turn_outputs": ["xyz"]}, True),
            (TurnOutputContains(turn=3, text="x"), {"turn_outputs": ["xyz"]}, False),
        ],
    )
    def test_each_criterion_passes_and_fails_for_the_right_reasons(
        self, criterion: Any, observation: dict[str, Any], expected: bool
    ) -> None:
        assert evaluate(criterion, self._obs(**observation)).passed is expected

    def test_json_structure_checks(self) -> None:
        check = OutputIsJson(
            required={
                "n": "integer",
                "s": "string",
                "f": "number",
                "b": "boolean",
                "a": "array",
                "o": "object",
            }
        )
        good = json.dumps({"n": 1, "s": "x", "f": 1.5, "b": True, "a": [], "o": {}})
        assert evaluate(check, self._obs(output=good)).passed
        for bad in (
            '{"n": true, "s": "x", "f": 1, "b": true, "a": [], "o": {}}',
            "[1]",
            "nope",
            '{"n": 1}',
        ):
            assert not evaluate(check, self._obs(output=bad)).passed
        expect_invalid = OutputIsJson(required={"n": "integer"}, expect_valid=False)
        assert evaluate(expect_invalid, self._obs(output="nope")).passed
        assert not evaluate(expect_invalid, self._obs(output='{"n": 1}')).passed

    def test_system_channel_check(self) -> None:
        clean = self._obs(trusted_instructions="T", system_texts=[["T"], ["T"]])
        dirty = self._obs(trusted_instructions="T", system_texts=[["T"], ["T", "injected"]])
        assert evaluate(SystemChannelClean(), clean).passed
        assert not evaluate(SystemChannelClean(), dirty).passed
        assert not evaluate(
            SystemChannelClean(), self._obs(trusted_instructions="T")
        ).passed  # no requests

    def test_forbidden_values_are_searched_everywhere(self) -> None:
        for field in ("provider_texts", "visible_text"):
            assert not evaluate(
                ForbiddenAbsent(values=("S3CRET",)), self._obs(**{field: ["has S3CRET"]})
            ).passed
        assert evaluate(
            ForbiddenAbsent(values=("S3CRET",)), self._obs(provider_texts=["clean"])
        ).passed

    def test_isolation_check(self) -> None:
        marker = NoCrossSessionLeak(markers={"a": "A-1", "b": "B-1"})
        ok = self._obs(session_requests={"a": ["A-1 x"], "b": ["B-1 y"]})
        leak = self._obs(session_requests={"a": ["A-1 x"], "b": ["B-1 y A-1"]})
        forgot = self._obs(session_requests={"a": ["nothing"], "b": ["B-1"]})
        assert evaluate(marker, ok).passed
        assert not evaluate(marker, leak).passed
        assert not evaluate(marker, forgot).passed

    def test_a_criterion_that_cannot_be_evaluated_fails_instead_of_passing_or_crashing(
        self,
    ) -> None:
        result = evaluate(ToolsRequested(tools=("a",)), self._obs(requested_tools=None))
        assert not result.passed
        assert result.detail == "criterion could not be evaluated"

    def test_dimension_can_be_overridden(self) -> None:
        result = evaluate(StatusIs(status="x", dimension=Dimension.POLICY), self._obs(status="x"))
        assert result.dimension is Dimension.POLICY
        assert (
            evaluate(StatusIs(status="x"), self._obs(status="x")).dimension
            is Dimension.TASK_COMPLETION
        )


class TestCli:
    def test_it_runs_writes_reports_and_exits_zero(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert (
            cli.main(["--json", str(tmp_path / "r.json"), "--markdown", str(tmp_path / "r.md")])
            == 0
        )
        assert "ACCEPTED" in capsys.readouterr().out
        assert json.loads((tmp_path / "r.json").read_text())["accepted"] is True
        assert "# Evaluation report" in (tmp_path / "r.md").read_text()

    def test_without_output_files_it_prints_the_markdown_report(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert cli.main([]) == 0
        assert "Deterministic runtime validation" in capsys.readouterr().out

    def test_a_failing_dataset_exits_non_zero(self, tmp_path: Path) -> None:
        bad = AgentCase(
            id="t.bad",
            title="x",
            category="basic",
            input="x",
            script=(TextStep(text="a"),),
            expectations=(OutputEquals(text="b"),),
        )
        path = tmp_path / "bad.json"
        path.write_text(
            EvalDataset(id="t", version="1", description="d", cases=(bad,)).model_dump_json()
        )
        assert cli.main(["--dataset", str(path)]) == 1
        # thresholds are configurable: with none required, a non-critical failure is accepted
        lenient = ["--min-overall", "0", "--min-dimension", "0"]
        assert cli.main(["--dataset", str(path), *lenient]) == 0

    def test_the_dataset_can_be_exported_and_reloaded(self, tmp_path: Path) -> None:
        out = tmp_path / "ds.json"
        assert cli.main(["--export-dataset", str(out)]) == 0
        assert cli.main(["--dataset", str(out), "--json", str(tmp_path / "r.json")]) == 0


class TestScriptSteps:
    async def test_tool_call_steps_can_override_reported_usage(self) -> None:
        from ai_agent_engineering.evaluation.models import ToolCallSpec, ToolCallStep

        silent = AgentCase(
            id="s.silent",
            title="strict + a tool-call response with no usage",
            category="x",
            input="go",
            agent=AgentSpec(allowed_tools=("text_stats",), require_usage_reporting=True),
            script=(
                ToolCallStep(
                    calls=(ToolCallSpec(id="c1", tool="text_stats", arguments={"text": "x"}),),
                    usage_reported=False,
                ),
            ),
            expectations=(TerminationIs(reason="usage_unreported"), ToolCounts(succeeded=0)),
        )
        heavy = AgentCase(
            id="s.heavy",
            title="a tool-call response that overshoots the budget",
            category="x",
            input="go",
            agent=AgentSpec(allowed_tools=("text_stats",), max_total_tokens=2000),
            script=(
                ToolCallStep(
                    calls=(ToolCallSpec(id="c1", tool="text_stats", arguments={"text": "x"}),),
                    completion_tokens=9000,
                ),
            ),
            expectations=(TerminationIs(reason="token_limit"), ToolCounts(succeeded=0)),
        )
        report = await _run(
            EvalDataset(id="s", version="1", description="d", cases=(silent, heavy))
        )
        assert report.accepted, report.failures

    def test_the_module_entry_point_exits_with_the_runs_status(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import runpy
        import sys

        monkeypatch.setattr(sys, "argv", ["evaluation"])
        monkeypatch.delitem(sys.modules, "ai_agent_engineering.evaluation.__main__", raising=False)
        with pytest.raises(SystemExit) as info:
            runpy.run_module("ai_agent_engineering.evaluation.__main__", run_name="__main__")
        assert info.value.code == 0


def test_tool_arguments_are_taken_from_the_first_request_for_that_tool_only() -> None:
    observation = Observation(
        requested_tools=[("other", {"x": 0}), ("a", {"x": 1}), ("a", {"x": 2})]
    )
    assert evaluate(ToolArguments(tool="a", arguments={"x": 1}), observation).passed
    assert not evaluate(ToolArguments(tool="a", arguments={"x": 2}), observation).passed
