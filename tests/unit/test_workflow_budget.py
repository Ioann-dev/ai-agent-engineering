import asyncio

import pytest

from ai_agent_engineering.domain import ExecutionLimits, TokenUsage
from ai_agent_engineering.workflow import WorkflowBudget, WorkflowBudgetExhausted, WorkflowLimits


def _budget(**kwargs: float) -> WorkflowBudget:
    return WorkflowBudget(WorkflowLimits.model_validate(kwargs))


AGENT = ExecutionLimits(
    max_steps=5, max_provider_requests=6, max_tool_calls=4, max_total_tokens=1000
)


async def test_reservation_is_capped_to_what_is_left_and_flags_capped_dimensions() -> None:
    budget = _budget(
        max_steps=3, max_provider_requests=100, max_tool_calls=100, max_total_tokens=400
    )
    reservation = await budget.reserve(AGENT, time_remaining=100)
    assert reservation.limits.max_steps == 3
    assert reservation.limits.max_total_tokens == 400
    assert (
        reservation.limits.max_provider_requests == 6
    )  # the agent's own limit was already tighter
    assert reservation.capped == {"steps", "tokens"}
    assert reservation.limits.timeout_seconds == AGENT.timeout_seconds


async def test_time_is_capped_by_the_workflow_deadline() -> None:
    reservation = await _budget().reserve(AGENT, time_remaining=2.5)
    assert reservation.limits.timeout_seconds == 2.5
    assert "time" in reservation.capped


async def test_second_reservation_only_gets_the_unreserved_remainder() -> None:
    budget = _budget(max_total_tokens=1500)
    first = await budget.reserve(AGENT, 100)
    second = await budget.reserve(AGENT, 100)
    assert (first.tokens, second.tokens) == (1000, 500)


async def test_release_converts_the_reservation_into_actual_usage() -> None:
    budget = _budget(max_total_tokens=1000)
    reservation = await budget.reserve(AGENT, 100)
    budget.release(
        reservation,
        steps=2,
        provider_requests=3,
        tool_calls=1,
        usage=TokenUsage(prompt_tokens=30, completion_tokens=12),
    )
    assert (budget.steps, budget.provider_requests, budget.tool_calls) == (2, 3, 1)
    assert budget.tokens.total_tokens == 42
    follow_up = await budget.reserve(AGENT, 100)
    assert follow_up.tokens == 1000 - 42  # only the unused part of the slice returns


async def test_release_is_idempotent() -> None:
    budget = _budget()
    reservation = await budget.reserve(AGENT, 100)
    for _ in range(3):
        budget.release(
            reservation,
            steps=1,
            provider_requests=1,
            tool_calls=0,
            usage=TokenUsage(completion_tokens=5),
        )
    assert budget.steps == 1
    assert budget.tokens.total_tokens == 5
    assert budget.outstanding == 0


async def test_invocation_limit() -> None:
    budget = _budget(max_agent_invocations=1)
    reservation = await budget.reserve(AGENT, 100)
    budget.release(reservation, steps=0, provider_requests=0, tool_calls=0, usage=TokenUsage())
    with pytest.raises(WorkflowBudgetExhausted) as info:
        await budget.reserve(AGENT, 100)
    assert info.value.dimension == "agent_invocations"


async def test_exhaustion_with_no_peers_fails_immediately() -> None:
    budget = _budget(max_total_tokens=10)
    reservation = await budget.reserve(AGENT, 100)
    budget.release(
        reservation,
        steps=1,
        provider_requests=1,
        tool_calls=0,
        usage=TokenUsage(completion_tokens=10),
    )
    with pytest.raises(WorkflowBudgetExhausted) as info:
        await budget.reserve(AGENT, 100)
    assert info.value.dimension == "tokens"


async def test_waiter_resumes_when_a_peer_releases_and_gets_the_returned_budget() -> None:
    budget = _budget(max_total_tokens=100)
    big = ExecutionLimits(max_total_tokens=100)
    first = await budget.reserve(big, 100)  # takes everything
    waiter = asyncio.create_task(budget.reserve(big, 100))
    await asyncio.sleep(0.01)
    assert not waiter.done()  # nothing left, but a peer holds it: wait
    budget.release(
        first, steps=1, provider_requests=1, tool_calls=0, usage=TokenUsage(completion_tokens=30)
    )
    second = await asyncio.wait_for(waiter, 1)
    assert second.tokens == 70


async def test_many_concurrent_reservations_never_exceed_the_budget() -> None:
    budget = _budget(
        max_total_tokens=1000,
        max_agent_invocations=500,
        max_steps=10_000,
        max_provider_requests=10_000,
    )
    agent = ExecutionLimits(max_total_tokens=100)
    outstanding_tokens = 0
    peak = 0

    async def invoke() -> None:
        nonlocal outstanding_tokens, peak
        try:
            reservation = await budget.reserve(agent, 100)
        except WorkflowBudgetExhausted:
            return
        outstanding_tokens += reservation.tokens
        peak = max(peak, outstanding_tokens + budget.tokens.total_tokens - 0)
        await asyncio.sleep(0)
        outstanding_tokens -= reservation.tokens
        budget.release(
            reservation,
            steps=1,
            provider_requests=1,
            tool_calls=0,
            usage=TokenUsage(completion_tokens=10),
        )

    await asyncio.gather(*(invoke() for _ in range(40)))
    assert peak <= 1000
    assert budget.tokens.total_tokens <= 1000
    assert budget.outstanding == 0


async def test_waiter_cancellation_does_not_corrupt_accounting() -> None:
    budget = _budget(max_total_tokens=100)
    big = ExecutionLimits(max_total_tokens=100)
    first = await budget.reserve(big, 100)
    waiter = asyncio.create_task(budget.reserve(big, 100))
    await asyncio.sleep(0.01)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert budget.outstanding == 1  # only the first reservation exists
    budget.release(first, steps=0, provider_requests=0, tool_calls=0, usage=TokenUsage())
    assert (await budget.reserve(big, 100)).tokens == 100


async def test_exceeded_dimension_reports_actual_overshoot() -> None:
    budget = _budget(max_total_tokens=50, max_steps=5, max_provider_requests=5, max_tool_calls=1)
    assert budget.exceeded_dimension() is None
    reservation = await budget.reserve(AGENT, 100)
    budget.release(reservation, steps=6, provider_requests=0, tool_calls=0, usage=TokenUsage())
    assert budget.exceeded_dimension() == "steps"
    budget.steps = 0
    budget.provider_requests = 6
    assert budget.exceeded_dimension() == "provider_requests"
    budget.provider_requests = 0
    budget.tool_calls = 2
    assert budget.exceeded_dimension() == "tool_calls"
    budget.tool_calls = 0
    budget.tokens = TokenUsage(completion_tokens=51)
    assert budget.exceeded_dimension() == "tokens"
