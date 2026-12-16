import pytest

from ai_agent_engineering.domain import (
    ErrorCode,
    ExecutionLimits,
    ExecutionStatus,
    Message,
    TerminationReason,
    TokenUsage,
    ToolCall,
    ToolResult,
)
from ai_agent_engineering.exceptions import InvalidStateTransitionError
from ai_agent_engineering.runtime import ExecutionBudget, ExecutionState
from ai_agent_engineering.runtime.abort import ExecutionAborted


def _state() -> ExecutionState:
    return ExecutionState("e1", "r1", [Message.user("hi")])


class TestStateMachine:
    def test_starts_pending(self) -> None:
        assert _state().status is ExecutionStatus.PENDING

    def test_happy_path(self) -> None:
        state = _state()
        state.start()
        state.finish(TerminationReason.FINAL_RESPONSE)
        assert state.status is ExecutionStatus.SUCCEEDED
        assert state.termination_reason is TerminationReason.FINAL_RESPONSE

    @pytest.mark.parametrize("reason", list(TerminationReason))
    def test_every_reason_derives_one_terminal_status(self, reason: TerminationReason) -> None:
        state = _state()
        state.start()
        state.finish(reason)
        assert state.status is reason.status
        assert state.status.is_terminal

    def test_pending_can_be_cancelled(self) -> None:
        state = _state()
        state.finish(TerminationReason.CANCELLED)
        assert state.status is ExecutionStatus.CANCELLED

    def test_pending_cannot_finish_with_other_outcomes(self) -> None:
        with pytest.raises(InvalidStateTransitionError):
            _state().finish(TerminationReason.FINAL_RESPONSE)

    def test_cannot_start_twice(self) -> None:
        state = _state()
        state.start()
        with pytest.raises(InvalidStateTransitionError):
            state.start()

    def test_terminal_state_is_final(self) -> None:
        state = _state()
        state.start()
        state.finish(TerminationReason.PROVIDER_FAILURE)
        with pytest.raises(InvalidStateTransitionError):
            state.finish(TerminationReason.FINAL_RESPONSE)
        assert state.status is ExecutionStatus.FAILED

    def test_mutation_requires_running(self) -> None:
        state = _state()
        with pytest.raises(InvalidStateTransitionError):
            state.append_message(Message.assistant("x"))
        with pytest.raises(InvalidStateTransitionError):
            state.claim_tool_call_ids(["a"])
        with pytest.raises(InvalidStateTransitionError):
            state.require_reason()

    def test_messages_and_results_are_snapshots(self) -> None:
        state = _state()
        state.start()
        snapshot = state.messages
        state.append_message(Message.assistant("x"))
        assert len(snapshot) == 1
        assert len(state.messages) == 2

    def test_does_not_alias_input_messages(self) -> None:
        messages = [Message.user("hi")]
        state = ExecutionState("e", "r", messages)
        state.start()
        state.append_message(Message.assistant("x"))
        assert len(messages) == 1

    def test_tool_call_ids_are_unique(self) -> None:
        state = _state()
        state.start()
        assert state.claim_tool_call_ids(["a", "b"])
        assert not state.claim_tool_call_ids(["c", "a"])
        assert state.claim_tool_call_ids(["c"])  # failed claim reserved nothing
        assert not state.claim_tool_call_ids(["d", "d"])

    def test_ids_from_initial_messages_are_reserved(self) -> None:
        earlier = Message.assistant(tool_calls=(ToolCall(id="old", name="t"),))
        state = ExecutionState("e", "r", [Message.user("hi"), earlier])
        state.start()
        assert not state.claim_tool_call_ids(["old"])

    def test_records_tool_results(self) -> None:
        state = _state()
        state.start()
        result = ToolResult(call_id="c1", tool_name="t", output={})
        state.record_tool_result(result, Message.tool("c1", "{}"))
        assert state.tool_results == (result,)
        assert state.messages[-1].tool_call_id == "c1"


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


class TestBudget:
    def _budget(self, clock: FakeClock | None = None, **limits: float) -> ExecutionBudget:
        return ExecutionBudget(ExecutionLimits.model_validate(limits), clock=clock or FakeClock())

    def test_deadline_uses_injected_monotonic_clock(self) -> None:
        clock = FakeClock()
        budget = self._budget(clock, timeout_seconds=5)
        budget.check_deadline()
        clock.now += 4.9
        budget.check_deadline()
        assert budget.elapsed() == pytest.approx(4.9)
        clock.now += 0.1
        with pytest.raises(ExecutionAborted) as info:
            budget.check_deadline()
        assert info.value.reason is TerminationReason.DEADLINE_EXCEEDED
        assert info.value.error.code is ErrorCode.EXECUTION_TIMEOUT

    def test_timeout_for_picks_tighter_bound(self) -> None:
        clock = FakeClock()
        budget = self._budget(clock, timeout_seconds=10)
        assert budget.timeout_for(3).is_deadline is False
        assert budget.timeout_for(3).seconds == 3
        clock.now += 9
        tight = budget.timeout_for(3)
        assert tight.is_deadline is True
        assert tight.seconds == pytest.approx(1)

    def test_step_limit(self) -> None:
        budget = self._budget(max_steps=2)
        budget.start_step()
        budget.start_step()
        with pytest.raises(ExecutionAborted) as info:
            budget.start_step()
        assert info.value.reason is TerminationReason.STEP_LIMIT
        assert budget.steps == 2

    def test_provider_request_limit(self) -> None:
        budget = self._budget(max_provider_requests=1)
        budget.start_provider_request()
        with pytest.raises(ExecutionAborted) as info:
            budget.start_provider_request()
        assert info.value.reason is TerminationReason.PROVIDER_REQUEST_LIMIT

    def test_tool_call_limit_counts_every_attempt(self) -> None:
        budget = self._budget(max_tool_calls=1)
        budget.start_tool_call()
        with pytest.raises(ExecutionAborted) as info:
            budget.start_tool_call()
        assert info.value.reason is TerminationReason.TOOL_CALL_LIMIT

    def test_zero_tool_calls_allowed_means_none(self) -> None:
        with pytest.raises(ExecutionAborted):
            self._budget(max_tool_calls=0).start_tool_call()

    def test_token_limit_blocks_further_work_only(self) -> None:
        budget = self._budget(max_total_tokens=10)
        budget.start_provider_request()
        budget.record_usage(TokenUsage(prompt_tokens=6, completion_tokens=4))
        assert budget.usage.total_tokens == 10  # overshoot itself is accepted
        for start in (budget.start_provider_request, budget.start_tool_call):
            with pytest.raises(ExecutionAborted) as info:
                start()
            assert info.value.reason is TerminationReason.TOKEN_LIMIT

    def test_retries_do_not_reset_counters(self) -> None:
        budget = self._budget(max_provider_requests=3)
        budget.start_provider_request()
        budget.record_retry()
        budget.start_provider_request()
        budget.record_retry()
        assert (budget.provider_requests, budget.provider_retries) == (2, 2)
