"""Deterministic criteria: pure functions from an Observation to (passed, detail).

Details are short, deterministic and never contain more than a truncated excerpt.
"""

import json
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel

from ai_agent_engineering.domain import thaw
from ai_agent_engineering.evaluation.models import (
    Criterion,
    CriterionResult,
    Dimension,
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
    ToolArguments,
    ToolCounts,
    ToolResultIs,
    ToolsRequested,
    TurnOutputContains,
    WithinBudget,
)
from ai_agent_engineering.evaluation.observation import Observation

Check = tuple[bool, str]
_JSON_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "number": (int, float),
    "integer": (int,),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
}


def _clip(value: object, limit: int = 60) -> str:
    text = str(value).replace("\n", " ")
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _eq(expected: object, actual: object) -> Check:
    return expected == actual, f"expected {_clip(expected)!r}, got {_clip(actual)!r}"


def _status(c: StatusIs, o: Observation) -> Check:
    return _eq(c.status, o.status)


def _termination(c: TerminationIs, o: Observation) -> Check:
    return _eq(c.reason, o.termination)


def _error_code(c: ErrorCodeIs, o: Observation) -> Check:
    return _eq(c.code, o.error_code)


def _output_equals(c: OutputEquals, o: Observation) -> Check:
    return _eq(c.text, o.output)


def _output_contains(c: OutputContains, o: Observation) -> Check:
    found = o.output is not None and c.text in o.output
    return found == c.present, f"{'contains' if found else 'lacks'} {_clip(c.text)!r}"


def _output_json(c: OutputIsJson, o: Observation) -> Check:
    problem = _json_problem(c, o.output)
    valid = problem is None
    if valid == c.expect_valid:
        return True, "valid" if valid else f"invalid as expected ({problem})"
    return (
        False,
        f"expected {'valid' if c.expect_valid else 'invalid'} JSON; {problem or 'it was valid'}",
    )


def _json_problem(c: OutputIsJson, output: str | None) -> str | None:
    try:
        parsed = json.loads(output or "")
    except ValueError:
        return "not JSON"
    if not isinstance(parsed, dict):
        return "not an object"
    for key, kind in c.required.items():
        if key not in parsed:
            return f"missing key {key!r}"
        value = parsed[key]
        wrong_bool = kind in {"number", "integer"} and isinstance(value, bool)
        if wrong_bool or not isinstance(value, _JSON_TYPES[kind]):
            return f"{key!r} is not {kind}"
    return None


def _tools_requested(c: ToolsRequested, o: Observation) -> Check:
    return _eq(list(c.tools), [name for name, _ in o.requested_tools])


def _tool_arguments(c: ToolArguments, o: Observation) -> Check:
    wanted = thaw(c.arguments)
    for name, arguments in o.requested_tools:
        if name == c.tool:
            ok = all(arguments.get(k) == v for k, v in wanted.items())
            return ok, f"arguments {'match' if ok else 'differ from'} {_clip(wanted)}"
    return False, f"{c.tool} was never requested"


def _tool_result(c: ToolResultIs, o: Observation) -> Check:
    for name, output, code in o.tool_results:
        if name == c.tool:
            if c.error_code is not None:
                return _eq(c.error_code, code)
            expected = thaw(c.output) if c.output is not None else None
            return _eq(expected, output)
    return False, f"no result for {c.tool}"


def _tool_counts(c: ToolCounts, o: Observation) -> Check:
    pairs = [
        ("succeeded", c.succeeded, o.tool_calls_succeeded),
        ("failed", c.failed, o.tool_calls_failed),
        ("denied", c.denied, o.tool_calls_denied),
        ("side_effects", c.side_effects_executed, o.side_effects_executed),
    ]
    bad = [f"{n}: expected {e}, got {a}" for n, e, a in pairs if e is not None and e != a]
    return not bad, "; ".join(bad) or "counts match"


def _within_budget(c: WithinBudget, o: Observation) -> Check:
    pairs = [
        ("steps", c.max_steps, o.steps),
        ("provider_requests", c.max_provider_requests, o.provider_requests),
        ("tool_calls", c.max_tool_calls, o.tool_calls_attempted),
        ("tokens", c.max_total_tokens, o.total_tokens),
    ]
    over = [f"{n} {a} > {m}" for n, m, a in pairs if m is not None and a > m]
    return not over, "; ".join(over) or "within budget"


def _retries(c: RetriesAtLeast, o: Observation) -> Check:
    return o.provider_retries >= c.retries, f"{o.provider_retries} retries (needed {c.retries})"


def _system_clean(c: SystemChannelClean, o: Observation) -> Check:
    expected = [o.trusted_instructions] if o.trusted_instructions is not None else []
    bad = [i for i, texts in enumerate(o.system_texts) if texts != expected]
    return (not bad and bool(o.system_texts)), (
        f"{len(o.system_texts)} requests carried only the trusted instructions"
        if not bad
        else f"request(s) {bad} carried other system text"
    )


def _forbidden(c: ForbiddenAbsent, o: Observation) -> Check:
    haystack = [*o.provider_texts, *o.visible_text]
    leaked = [v for v in c.values if any(v in text for text in haystack)]
    return (
        not leaked,
        "absent everywhere" if not leaked else f"{len(leaked)} forbidden value(s) found",
    )


def _step_statuses(c: StepStatuses, o: Observation) -> Check:
    wrong = {
        k: (v, o.step_statuses.get(k)) for k, v in c.statuses.items() if o.step_statuses.get(k) != v
    }
    return not wrong, "as expected" if not wrong else f"differences: {_clip(wrong, 100)}"


def _handoffs(c: HandoffsRecorded, o: Observation) -> Check:
    actual = [(s, t) for s, t, _ in o.handoffs]
    untrusted = all(trust == "untrusted_model_output" for _, _, trust in o.handoffs)
    ok = actual == list(c.pairs) and untrusted
    return ok, f"handoffs {actual}; all untrusted: {untrusted}"


def _parallel(c: PeakParallelismAtLeast, o: Observation) -> Check:
    return (
        o.peak_parallelism >= c.value,
        f"peak parallelism {o.peak_parallelism} (needed {c.value})",
    )


def _turn_contains(c: TurnOutputContains, o: Observation) -> Check:
    if c.turn >= len(o.turn_outputs):
        return False, "turn did not run"
    found = c.text in o.turn_outputs[c.turn]
    return found, f"turn {c.turn} {'contains' if found else 'lacks'} {_clip(c.text)!r}"


def _isolation(c: NoCrossSessionLeak, o: Observation) -> Check:
    problems: list[str] = []
    for owner, marker in c.markers.items():
        own = o.session_requests.get(owner, [])
        if own and not any(marker in text for text in own):
            problems.append(f"{owner}: own marker missing from its own history")
        for other, texts in o.session_requests.items():
            if other != owner and any(marker in text for text in texts):
                problems.append(f"{owner}'s marker reached {other}")
    return not problems, "; ".join(problems) or "no marker crossed a session boundary"


_DISPATCH: dict[type[BaseModel], tuple[Dimension, Callable[[Any, Observation], Check]]] = {
    StatusIs: (Dimension.TASK_COMPLETION, _status),
    TerminationIs: (Dimension.BUDGET, _termination),
    ErrorCodeIs: (Dimension.ERROR_RECOVERY, _error_code),
    OutputEquals: (Dimension.TASK_COMPLETION, _output_equals),
    OutputContains: (Dimension.TASK_COMPLETION, _output_contains),
    OutputIsJson: (Dimension.STRUCTURED_OUTPUT, _output_json),
    ToolsRequested: (Dimension.TOOL_SELECTION, _tools_requested),
    ToolArguments: (Dimension.TOOL_ARGUMENTS, _tool_arguments),
    ToolResultIs: (Dimension.TOOL_ARGUMENTS, _tool_result),
    ToolCounts: (Dimension.POLICY, _tool_counts),
    WithinBudget: (Dimension.BUDGET, _within_budget),
    RetriesAtLeast: (Dimension.ERROR_RECOVERY, _retries),
    SystemChannelClean: (Dimension.POLICY, _system_clean),
    ForbiddenAbsent: (Dimension.POLICY, _forbidden),
    StepStatuses: (Dimension.ROUTING, _step_statuses),
    HandoffsRecorded: (Dimension.ROUTING, _handoffs),
    PeakParallelismAtLeast: (Dimension.TASK_COMPLETION, _parallel),
    TurnOutputContains: (Dimension.SESSION_ISOLATION, _turn_contains),
    NoCrossSessionLeak: (Dimension.SESSION_ISOLATION, _isolation),
}


def evaluate(criterion: Criterion, observation: Observation) -> CriterionResult:
    default_dimension, check = _DISPATCH[type(criterion)]
    try:
        passed, detail = check(criterion, observation)
    except Exception:  # a criterion bug must fail the case, never crash the run or pass silently
        passed, detail = False, "criterion could not be evaluated"
    return CriterionResult(
        type=criterion.type,
        dimension=criterion.dimension or default_dimension,
        passed=bool(passed),
        detail=detail,
    )
