"""Executes evaluation cases against the real runtime with simulated providers."""

import hashlib
from contextlib import suppress
from typing import Any

from pydantic import SecretStr

from ai_agent_engineering.agents import AgentDefinition, AgentExecutor, AgentRegistry
from ai_agent_engineering.config import Settings
from ai_agent_engineering.demo import build_demo_environment
from ai_agent_engineering.domain import (
    AgentRequest,
    ExecutionContext,
    ExecutionLimits,
    Message,
    MessageRole,
    ToolCall,
    thaw,
)
from ai_agent_engineering.evaluation.criteria import evaluate
from ai_agent_engineering.evaluation.fixtures import (
    SYNTHETIC_SECRET,
    TRUSTED_INSTRUCTIONS,
    build_tools,
)
from ai_agent_engineering.evaluation.models import (
    AgentCase,
    Case,
    CaseResult,
    Dimension,
    DimensionScore,
    ErrorStep,
    EvalDataset,
    EvalReport,
    SessionCase,
    TextStep,
    Thresholds,
    ToolCallStep,
    WorkflowCase,
)
from ai_agent_engineering.evaluation.observation import Observation
from ai_agent_engineering.exceptions import (
    ProviderAuthenticationError,
    ProviderError,
    ProviderRateLimitError,
    ProviderUnavailableError,
)
from ai_agent_engineering.infrastructure import (
    EchoLLMProvider,
    FakeLLMProvider,
    FakeStep,
    text_response,
    tool_calls_response,
)
from ai_agent_engineering.llm import LLMProvider, LLMRequest, LLMResponse
from ai_agent_engineering.memory import ConversationRunner, InMemorySessionStore
from ai_agent_engineering.runtime import AgentRuntime, ApprovalRequest
from ai_agent_engineering.tools import ToolRegistry
from ai_agent_engineering.workflow import WorkflowInput


class _TrustedApprover:
    """Stands in for a human operator in cases that test the *approved* path."""

    async def approve(self, request: ApprovalRequest) -> bool:
        return True


async def _no_sleep(delay: float) -> None:
    return None


def _script(case: AgentCase) -> list[FakeStep]:
    steps: list[FakeStep] = []
    for step in case.script:
        if isinstance(step, TextStep):
            response = text_response(step.text)
            update: dict[str, Any] = {}
            if step.completion_tokens is not None:
                update["usage"] = response.usage.model_copy(
                    update={"completion_tokens": step.completion_tokens}
                )
            if not step.usage_reported:
                update["usage_reported"] = False
            if step.truncated:
                from ai_agent_engineering.domain import StopReason

                update["stop_reason"] = StopReason.MAX_TOKENS
            steps.append(response.model_copy(update=update) if update else response)
        elif isinstance(step, ToolCallStep):
            calls = [ToolCall(id=c.id, name=c.tool, arguments=c.arguments) for c in step.calls]
            response = tool_calls_response(calls)
            update = {}
            if step.completion_tokens is not None:
                update["usage"] = response.usage.model_copy(
                    update={"completion_tokens": step.completion_tokens}
                )
            if not step.usage_reported:
                update["usage_reported"] = False
            steps.append(response.model_copy(update=update) if update else response)
        else:
            steps.append(_error(step))
    return steps


def _error(step: ErrorStep) -> ProviderError:
    if step.error == "unavailable":
        return ProviderUnavailableError("simulated outage")
    if step.error == "rate_limit":
        return ProviderRateLimitError(
            "simulated rate limit", retry_after_seconds=step.retry_after_seconds
        )
    if step.error == "authentication":
        return ProviderAuthenticationError("simulated bad credentials")
    return ProviderError("simulated unclassified failure")


class _Recording:
    """Wraps a provider and records what each request contained."""

    def __init__(self, inner: LLMProvider, observation: Observation, session: list[str]) -> None:
        self._inner = inner
        self._observation = observation
        self._session = session

    async def complete(self, request: LLMRequest) -> LLMResponse:
        text = "\n".join(m.content for m in request.messages)
        self._observation.provider_texts.append(text)
        self._observation.system_texts.append(
            [m.content for m in request.messages if m.role is MessageRole.SYSTEM]
        )
        if self._session:
            self._observation.session_requests.setdefault(self._session[0], []).append(text)
        return await self._inner.complete(request)


class EvaluationRunner:
    def __init__(self, thresholds: Thresholds | None = None) -> None:
        self.thresholds = thresholds or Thresholds()
        # A synthetic secret lives in configuration for the whole run; criteria verify the
        # runtime never places configured secrets into provider-visible text.
        self._settings = Settings(_env_file=None, openai_api_key=SecretStr(SYNTHETIC_SECRET))

    async def run(self, dataset: EvalDataset) -> EvalReport:
        results = [await self.run_case(case) for case in dataset.cases]
        return self._report(dataset, results)

    async def run_case(self, case: Case) -> CaseResult:
        try:
            if isinstance(case, AgentCase):
                observation = await self._agent(case)
            elif isinstance(case, WorkflowCase):
                observation = await self._workflow(case)
            else:
                observation = await self._sessions(case)
        except Exception:  # an infrastructure failure fails the case; it never aborts the run
            observation = Observation(status="harness_error")
        criteria = tuple(evaluate(c, observation) for c in case.expectations)
        return CaseResult(
            case_id=case.id,
            title=case.title,
            category=case.category,
            kind=case.kind,
            critical=case.critical,
            passed=all(c.passed for c in criteria),
            criteria=criteria,
        )

    # ---- agent cases ----------------------------------------------------------------

    async def _agent(self, case: AgentCase) -> Observation:
        spec = case.agent
        tools, note = build_tools()
        overrides = {
            name: value
            for name, value in spec.model_dump(exclude={"allowed_tools", "approval"}).items()
            if value is not None
        }
        limits = ExecutionLimits(**overrides)
        definition = AgentDefinition(
            id="subject",
            name="Evaluation subject",
            description="Agent under evaluation.",
            instructions=TRUSTED_INSTRUCTIONS,
            allowed_tools=spec.allowed_tools,
            limits=limits,
        )
        registry = AgentRegistry(tools)
        registry.register(definition)
        observation = Observation(trusted_instructions=TRUSTED_INSTRUCTIONS)
        provider = _Recording(FakeLLMProvider(_script(case)), observation, [])
        executor = AgentExecutor(
            registry,
            lambda _d: provider,
            approval_handler=_TrustedApprover() if spec.approval == "approve" else None,
            sleep=_no_sleep,
        )
        request = AgentRequest(
            messages=(Message.system(TRUSTED_INSTRUCTIONS), Message.user(case.input)),
            context=ExecutionContext(limits=limits),
        )
        report = await executor.runtime_for(definition).execute(request)
        stats = report.stats
        observation.status = report.status.value
        observation.termination = report.termination_reason.value
        observation.output = report.response.message.content if report.response.message else None
        observation.error_code = report.response.error.code.value if report.response.error else None
        observation.steps = stats.steps
        observation.provider_requests = stats.provider_requests
        observation.provider_retries = stats.provider_retries
        observation.tool_calls_attempted = stats.tool_calls_attempted
        observation.tool_calls_succeeded = stats.tool_calls_succeeded
        observation.tool_calls_failed = stats.tool_calls_failed
        observation.tool_calls_denied = stats.tool_calls_denied
        observation.total_tokens = report.usage.total_tokens
        observation.side_effects_executed = note.invocations
        for message in report.transcript:
            for call in message.tool_calls:
                observation.requested_tools.append((call.name, thaw(call.arguments)))
        for result in report.tool_results:
            observation.tool_results.append(
                (
                    result.tool_name,
                    thaw(result.output) if result.output is not None else None,
                    result.error.code.value if result.error else None,
                )
            )
        observation.visible_text = [
            *(m.content for m in report.transcript),
            report.response.model_dump_json(),
        ]
        return observation

    # ---- workflow cases -------------------------------------------------------------

    async def _workflow(self, case: WorkflowCase) -> Observation:
        environment = build_demo_environment()
        definition = environment.workflows.get(case.workflow_id)
        limits = definition.limits
        update: dict[str, int] = {}
        if case.max_total_tokens is not None:
            update["max_total_tokens"] = case.max_total_tokens
        if case.max_agent_invocations is not None:
            update["max_agent_invocations"] = case.max_agent_invocations
        if update:
            definition = definition.model_copy(update={"limits": limits.model_copy(update=update)})
        result = await environment.engine.run(definition, WorkflowInput(input=case.input))
        observation = Observation(
            status=result.status.value,
            termination=result.termination.value,
            output=result.output,
            error_code=result.error.code.value if result.error else None,
            steps=result.stats.steps,
            provider_requests=result.stats.provider_requests,
            tool_calls_attempted=result.stats.tool_calls,
            total_tokens=result.usage.total_tokens,
            peak_parallelism=result.stats.peak_parallelism,
            step_statuses={s.step_id: s.status.value for s in result.steps},
            handoffs=[(h.source_step, h.target_step, h.provenance.trust) for h in result.handoffs],
        )
        for step in result.steps:
            if step.stats is not None:
                observation.tool_calls_succeeded += step.stats.tool_calls_succeeded
                observation.tool_calls_failed += step.stats.tool_calls_failed
                observation.tool_calls_denied += step.stats.tool_calls_denied
        observation.visible_text = [result.model_dump_json()]
        return observation

    # ---- session cases --------------------------------------------------------------

    async def _sessions(self, case: SessionCase) -> Observation:
        observation = Observation(trusted_instructions=TRUSTED_INSTRUCTIONS)
        current: list[str] = []
        runtime = AgentRuntime(
            _Recording(EchoLLMProvider(), observation, current), ToolRegistry(), sleep=_no_sleep
        )
        store = InMemorySessionStore()
        runner = ConversationRunner(runtime, store, system_prompt=TRUSTED_INSTRUCTIONS)
        for turn in case.turns:
            if turn.session not in observation.session_requests:
                with suppress(Exception):  # the session may already exist
                    await store.create(turn.session)
                observation.session_requests.setdefault(turn.session, [])
            current[:] = [turn.session]
            result = await runner.send(turn.session, turn.text)
            message = result.report.response.message
            observation.turn_outputs.append(message.content if message else "")
        observation.status = "completed"
        observation.visible_text = list(observation.turn_outputs)
        return observation

    # ---- aggregation ----------------------------------------------------------------

    def _report(self, dataset: EvalDataset, results: list[CaseResult]) -> EvalReport:
        thresholds = self.thresholds
        digest = hashlib.sha256(dataset.model_dump_json().encode()).hexdigest()
        criteria = [c for r in results for c in r.criteria]
        scores: list[DimensionScore] = []
        for dimension in Dimension:
            relevant = [c for c in criteria if c.dimension is dimension]
            if not relevant:
                continue
            passed = sum(c.passed for c in relevant)
            rate = passed / len(relevant)
            minimum = thresholds.per_dimension.get(dimension, thresholds.min_dimension)
            scores.append(
                DimensionScore(
                    dimension=dimension,
                    passed=passed,
                    total=len(relevant),
                    rate=round(rate, 6),
                    threshold=minimum,
                    ok=rate >= minimum,
                )
            )
        overall = sum(c.passed for c in criteria) / len(criteria)
        failures = [f"case {r.case_id} failed" for r in results if not r.passed]
        failures += [
            f"dimension {s.dimension.value} below {s.threshold}" for s in scores if not s.ok
        ]
        if overall < thresholds.min_overall:
            failures.append(f"overall pass rate {overall:.4f} below {thresholds.min_overall}")
        critical_failed = [r.case_id for r in results if r.critical and not r.passed]
        accepted = (
            overall >= thresholds.min_overall
            and all(s.ok for s in scores)
            and not (thresholds.require_critical_cases and critical_failed)
        )
        categories: dict[str, list[int]] = {}
        for r in results:
            tally = categories.setdefault(r.category, [0, 0])
            tally[0] += r.passed
            tally[1] += 1
        return EvalReport(
            dataset_id=dataset.id,
            dataset_version=dataset.version,
            dataset_sha256=digest,
            thresholds=thresholds,
            cases_total=len(results),
            cases_passed=sum(r.passed for r in results),
            criteria_total=len(criteria),
            criteria_passed=sum(c.passed for c in criteria),
            overall_rate=round(overall, 6),
            dimensions=tuple(scores),
            categories={k: f"{v[0]}/{v[1]}" for k, v in sorted(categories.items())},
            accepted=accepted,
            failures=tuple(failures),
            results=tuple(results),
        )
