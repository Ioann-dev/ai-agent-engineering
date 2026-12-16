"""Per-execution budgets: steps, requests, tool calls, tokens and time.

A budget belongs to exactly one execution and is never reset, including
across retries. Deadlines use a monotonic clock.

Token accounting is retrospective: providers report usage only after a
response, so the cap is checked before *additional* work starts and a single
response can overshoot it. A hard pre-invocation token cap needs provider support.
"""

import time
from collections.abc import Callable
from typing import NamedTuple

from ai_agent_engineering.domain import ErrorCode, ExecutionLimits, TerminationReason, TokenUsage
from ai_agent_engineering.runtime.abort import ExecutionAborted


class EffectiveTimeout(NamedTuple):
    seconds: float
    is_deadline: bool
    """True when the overall deadline, not the specific timeout, is the binding bound."""


class ExecutionBudget:
    def __init__(
        self,
        limits: ExecutionLimits,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.limits = limits
        self._clock = clock
        self._started = clock()
        self._deadline = self._started + limits.timeout_seconds
        self.steps = 0
        self.provider_requests = 0
        self.provider_retries = 0
        self.tool_calls = 0
        self.usage = TokenUsage()
        self.unreported_responses = 0

    def elapsed(self) -> float:
        return max(0.0, self._clock() - self._started)

    def remaining_time(self) -> float:
        return self._deadline - self._clock()

    def check_deadline(self) -> None:
        if self.remaining_time() <= 0:
            raise self.deadline_exceeded()

    @staticmethod
    def deadline_exceeded() -> ExecutionAborted:
        return ExecutionAborted(
            TerminationReason.DEADLINE_EXCEEDED,
            ErrorCode.EXECUTION_TIMEOUT,
            "The execution deadline was exceeded.",
        )

    def timeout_for(self, specific_seconds: float) -> EffectiveTimeout:
        """The tighter of a specific timeout and the time left before the deadline."""
        remaining = self.remaining_time()
        if remaining <= specific_seconds:
            return EffectiveTimeout(max(remaining, 0.0), True)
        return EffectiveTimeout(specific_seconds, False)

    def start_step(self) -> None:
        self.check_deadline()
        self._check(self.steps, self.limits.max_steps, TerminationReason.STEP_LIMIT, "step")
        self.steps += 1

    def start_provider_request(self) -> None:
        self.check_deadline()
        self._check_tokens()
        self._check(
            self.provider_requests,
            self.limits.max_provider_requests,
            TerminationReason.PROVIDER_REQUEST_LIMIT,
            "provider request",
        )
        self.provider_requests += 1

    def start_tool_call(self) -> None:
        """Count an attempted tool call (accepted or later rejected)."""
        self.check_deadline()
        self._check_tokens()
        self._check(
            self.tool_calls,
            self.limits.max_tool_calls,
            TerminationReason.TOOL_CALL_LIMIT,
            "tool call",
        )
        self.tool_calls += 1

    def record_retry(self) -> None:
        self.provider_retries += 1

    def record_usage(self, usage: TokenUsage) -> None:
        self.usage = self.usage + usage

    def remaining_tokens(self) -> int:
        return max(0, self.limits.max_total_tokens - self.usage.total_tokens)

    def output_token_cap(self, estimated_prompt_tokens: int) -> int:
        """Output-token limit to request, or abort if no useful budget is left.

        ``min(configured max_output_tokens, remaining budget - estimated prompt)``.
        The prompt figure is an *estimate*; a provider that counts differently
        can still overshoot, which is caught (retrospectively) after the response.
        """
        cap = min(self.limits.max_output_tokens, self.remaining_tokens() - estimated_prompt_tokens)
        if cap < 1:
            raise self.token_budget_exhausted("The token budget cannot cover another request.")
        return cap

    def check_usage_within_budget(self) -> None:
        """Abort if provider-reported usage exceeds the budget (actual usage stays recorded)."""
        if self.usage.total_tokens > self.limits.max_total_tokens:
            raise self.token_budget_exhausted("The token budget was exceeded by the provider.")

    @staticmethod
    def token_budget_exhausted(message: str, limit: str = "token") -> ExecutionAborted:
        return ExecutionAborted(
            TerminationReason.TOKEN_LIMIT,
            ErrorCode.LIMIT_EXCEEDED,
            message,
            details={"limit": limit},
        )

    def _check_tokens(self) -> None:
        if self.usage.total_tokens >= self.limits.max_total_tokens:
            raise ExecutionAborted(
                TerminationReason.TOKEN_LIMIT,
                ErrorCode.LIMIT_EXCEEDED,
                "The token budget is exhausted.",
                details={"limit": "token"},
            )

    @staticmethod
    def _check(used: int, maximum: int, reason: TerminationReason, label: str) -> None:
        if used >= maximum:
            raise ExecutionAborted(
                reason,
                ErrorCode.LIMIT_EXCEEDED,
                f"The {label} limit was reached.",
                details={"limit": label.replace(" ", "_")},
            )
