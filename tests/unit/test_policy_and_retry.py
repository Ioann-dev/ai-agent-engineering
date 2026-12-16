import pytest
from pydantic import ValidationError

from ai_agent_engineering.domain import ToolDefinition, ToolSideEffect
from ai_agent_engineering.runtime import PolicyReason, RetryPolicy, ToolPolicy
from tests.support import HangingApprover, RaisingApprover, RecordingApprover  # noqa: F401


def _definition(name: str, side_effect: ToolSideEffect) -> ToolDefinition:
    return ToolDefinition(
        name=name, description="d", side_effect=side_effect, input_schema={}, output_schema={}
    )


READ = _definition("reader", ToolSideEffect.READ_ONLY)
WRITE = _definition("writer", ToolSideEffect.SIDE_EFFECTING)


async def _authorize(policy: ToolPolicy, definition: ToolDefinition) -> PolicyReason:
    decision = await policy.authorize(
        definition, execution_id="e", call_id="c", arguments={"k": "v"}
    )
    assert decision.allowed == decision.reason.value.startswith("allowed")
    return decision.reason


async def test_read_only_allowed_by_default() -> None:
    assert await _authorize(ToolPolicy(), READ) is PolicyReason.ALLOWED_READ_ONLY


async def test_side_effects_denied_by_default() -> None:
    assert await _authorize(ToolPolicy(), WRITE) is PolicyReason.DENIED_NOT_APPROVED


async def test_denylist_beats_everything() -> None:
    policy = ToolPolicy(allowlist=["reader"], denylist=["reader"])
    assert await _authorize(policy, READ) is PolicyReason.DENIED_BY_DENYLIST


async def test_allowlist_excludes_unlisted_tools() -> None:
    policy = ToolPolicy(allowlist=["other"])
    assert await _authorize(policy, READ) is PolicyReason.DENIED_NOT_IN_ALLOWLIST


async def test_allowlist_does_not_approve_side_effects() -> None:
    policy = ToolPolicy(allowlist=["writer"])
    assert await _authorize(policy, WRITE) is PolicyReason.DENIED_NOT_APPROVED


async def test_empty_allowlist_denies_everything() -> None:
    assert await _authorize(ToolPolicy(allowlist=[]), READ) is PolicyReason.DENIED_NOT_IN_ALLOWLIST


async def test_trusted_approval_allows_side_effect() -> None:
    approver = RecordingApprover(True)
    policy = ToolPolicy(approval_handler=approver)
    assert await _authorize(policy, WRITE) is PolicyReason.ALLOWED_APPROVED
    assert approver.requests[0].tool_name == "writer"
    assert approver.requests[0].arguments == {"k": "v"}


async def test_approver_is_not_asked_for_read_only_tools() -> None:
    approver = RecordingApprover(True)
    await _authorize(ToolPolicy(approval_handler=approver), READ)
    assert approver.requests == []


@pytest.mark.parametrize("answer", [False, None, 1, "yes"])
async def test_only_exactly_true_approves(answer: object) -> None:
    policy = ToolPolicy(approval_handler=RecordingApprover(answer))
    assert await _authorize(policy, WRITE) is PolicyReason.DENIED_NOT_APPROVED


async def test_approver_failure_fails_closed() -> None:
    policy = ToolPolicy(approval_handler=RaisingApprover())
    assert await _authorize(policy, WRITE) is PolicyReason.DENIED_APPROVAL_FAILED


class TestRetryPolicy:
    def test_exponential_with_cap(self) -> None:
        policy = RetryPolicy(initial_delay_seconds=1, multiplier=2, max_delay_seconds=5)
        assert [policy.delay_for(n) for n in (1, 2, 3, 4)] == [1, 2, 4, 5]

    def test_defaults_are_bounded(self) -> None:
        assert RetryPolicy().delay_for(50) == 8.0

    @pytest.mark.parametrize("field", ["initial_delay_seconds", "max_delay_seconds"])
    def test_rejects_negative(self, field: str) -> None:
        with pytest.raises(ValidationError):
            RetryPolicy.model_validate({field: -1})

    def test_rejects_shrinking_multiplier(self) -> None:
        with pytest.raises(ValidationError):
            RetryPolicy(multiplier=0.5)
