"""Workflow-wide budget with reservations.

Every agent invocation first *reserves* a slice of what is still unreserved and
unused, and runs with limits capped to that slice. Parallel invocations
therefore cannot all spend the same remaining budget. When the invocation ends
(normally, failed or cancelled) the reservation is replaced by the usage that
is actually known. Missing provider usage is never estimated.

Everything here is synchronous bookkeeping on one event loop, so there is no
await between a check and its update: no locks are needed and no wake-up can
be lost. Token accounting stays retrospective: usage is known only after a
response, and an invocation's own token cap (its reservation) is what bounds it.
"""

import asyncio
from dataclasses import dataclass, field

from ai_agent_engineering.domain import ExecutionLimits, TokenUsage
from ai_agent_engineering.workflow.models import WorkflowLimits


class WorkflowBudgetExhausted(Exception):  # noqa: N818 - internal control-flow signal
    def __init__(self, dimension: str) -> None:
        super().__init__(dimension)
        self.dimension = dimension


@dataclass(slots=True)
class Reservation:
    limits: ExecutionLimits
    """Per-invocation limits, capped to the reserved slice."""
    steps: int
    provider_requests: int
    tool_calls: int
    tokens: int
    capped: frozenset[str]
    """Dimensions where the slice is smaller than the agent's own limit."""
    released: bool = field(default=False)


class WorkflowBudget:
    def __init__(self, limits: WorkflowLimits) -> None:
        self._limits = limits
        self.invocations = 0
        self.steps = 0
        self.provider_requests = 0
        self.tool_calls = 0
        self.unreported_responses = 0
        self.tokens = TokenUsage()
        self._reserved_steps = 0
        self._reserved_requests = 0
        self._reserved_tools = 0
        self._reserved_tokens = 0
        self._outstanding = 0
        self._changed = asyncio.Event()

    @property
    def outstanding(self) -> int:
        return self._outstanding

    async def reserve(self, agent_limits: ExecutionLimits, time_remaining: float) -> Reservation:
        """Reserve a slice for one invocation, waiting for peers to release if necessary.

        Raises ``WorkflowBudgetExhausted`` when the budget cannot cover an
        invocation and no running invocation could free any.
        """
        while True:
            waiter = self._changed
            reservation = self._try_reserve(agent_limits, time_remaining)
            if reservation is not None:
                return reservation
            await waiter.wait()

    def _try_reserve(self, agent: ExecutionLimits, time_remaining: float) -> Reservation | None:
        if self.invocations >= self._limits.max_agent_invocations:
            raise WorkflowBudgetExhausted("agent_invocations")
        available = {
            "steps": self._limits.max_steps - self.steps - self._reserved_steps,
            "provider_requests": self._limits.max_provider_requests
            - self.provider_requests
            - self._reserved_requests,
            "tool_calls": self._limits.max_tool_calls - self.tool_calls - self._reserved_tools,
            "tokens": self._limits.max_total_tokens
            - self.tokens.total_tokens
            - self._reserved_tokens,
        }
        for dimension in ("steps", "provider_requests", "tokens"):
            if available[dimension] < 1:
                if self._outstanding == 0:
                    raise WorkflowBudgetExhausted(dimension)
                return None  # peers hold the rest; wait for a release
        steps = min(agent.max_steps, available["steps"])
        requests = min(agent.max_provider_requests, available["provider_requests"])
        tools = min(agent.max_tool_calls, max(0, available["tool_calls"]))
        tokens = min(agent.max_total_tokens, available["tokens"])
        capped = {
            name
            for name, reserved, own in (
                ("steps", steps, agent.max_steps),
                ("provider_requests", requests, agent.max_provider_requests),
                ("tool_calls", tools, agent.max_tool_calls),
                ("tokens", tokens, agent.max_total_tokens),
            )
            if reserved < own
        }
        if time_remaining < agent.timeout_seconds:
            capped.add("time")
        strict = agent.require_usage_reporting or self._limits.require_usage_reporting
        if strict and not agent.require_usage_reporting:
            capped.add("usage_reporting")
        limits = agent.model_copy(
            update={
                "max_steps": steps,
                "max_provider_requests": requests,
                "max_tool_calls": tools,
                "max_total_tokens": tokens,
                "timeout_seconds": max(1e-3, min(agent.timeout_seconds, time_remaining)),
                "require_usage_reporting": strict,
            }
        )
        self.invocations += 1
        self._outstanding += 1
        self._reserved_steps += steps
        self._reserved_requests += requests
        self._reserved_tools += tools
        self._reserved_tokens += tokens
        return Reservation(limits, steps, requests, tools, tokens, frozenset(capped))

    def release(
        self,
        reservation: Reservation,
        *,
        steps: int,
        provider_requests: int,
        tool_calls: int,
        usage: TokenUsage,
        unreported: int = 0,
    ) -> None:
        """Replace a reservation with the usage that is actually known (idempotent)."""
        if reservation.released:
            return
        reservation.released = True
        self._reserved_steps -= reservation.steps
        self._reserved_requests -= reservation.provider_requests
        self._reserved_tools -= reservation.tool_calls
        self._reserved_tokens -= reservation.tokens
        self._outstanding -= 1
        self.steps += steps
        self.provider_requests += provider_requests
        self.tool_calls += tool_calls
        self.unreported_responses += unreported
        self.tokens = self.tokens + usage
        previous, self._changed = self._changed, asyncio.Event()
        previous.set()

    def exceeded_dimension(self) -> str | None:
        """A dimension whose *actual* usage is past its limit (e.g. a retrospective overshoot)."""
        if self.tokens.total_tokens > self._limits.max_total_tokens:
            return "tokens"
        if self.steps > self._limits.max_steps:
            return "steps"
        if self.provider_requests > self._limits.max_provider_requests:
            return "provider_requests"
        if self.tool_calls > self._limits.max_tool_calls:
            return "tool_calls"
        return None
