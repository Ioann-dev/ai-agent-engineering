"""Tool permission policy.

This is an application-level authorization layer, not an operating-system
sandbox. Registered tool implementations are trusted application code; the
policy only decides whether a model-requested call may reach them.

Decisions come from static configuration and from a trusted ``ApprovalHandler``
supplied by the caller. Nothing the model or a tool returns can grant approval.
"""

from collections.abc import Iterable, Mapping
from enum import StrEnum
from typing import Any, Protocol

from ai_agent_engineering.domain import ToolDefinition, ToolSideEffect
from ai_agent_engineering.domain.base import DomainModel
from ai_agent_engineering.domain.frozen import FrozenJsonObject


class PolicyReason(StrEnum):
    ALLOWED_READ_ONLY = "allowed_read_only"
    ALLOWED_APPROVED = "allowed_approved"
    DENIED_BY_DENYLIST = "denied_by_denylist"
    DENIED_NOT_IN_ALLOWLIST = "denied_not_in_allowlist"
    DENIED_NOT_APPROVED = "denied_not_approved"
    DENIED_APPROVAL_FAILED = "denied_approval_failed"


class PolicyDecision(DomainModel):
    allowed: bool
    reason: PolicyReason


class ApprovalRequest(DomainModel):
    """What a trusted approver sees. Arguments are for the approver only; they are not traced."""

    execution_id: str
    call_id: str
    tool_name: str
    arguments: FrozenJsonObject


class ApprovalHandler(Protocol):
    """Decides whether one side-effecting call may run. Supplied by trusted code."""

    async def approve(self, request: ApprovalRequest) -> bool: ...


class DenyAllApprovalHandler:
    """Default handler: no side effect is ever approved."""

    async def approve(self, request: ApprovalRequest) -> bool:
        return False


class ToolPolicy:
    """Evaluates, in order: denylist, allowlist, then read-only vs. side-effecting.

    Read-only tools pass. Side-effecting tools are denied unless the approval
    handler returns exactly ``True`` for that specific call. Any handler error
    denies (fail closed).
    """

    def __init__(
        self,
        *,
        allowlist: Iterable[str] | None = None,
        denylist: Iterable[str] = (),
        approval_handler: ApprovalHandler | None = None,
    ) -> None:
        self._allowlist = None if allowlist is None else frozenset(allowlist)
        self._denylist = frozenset(denylist)
        self._approval_handler = approval_handler or DenyAllApprovalHandler()

    async def authorize(
        self,
        definition: ToolDefinition,
        *,
        execution_id: str,
        call_id: str,
        arguments: Mapping[str, Any],
    ) -> PolicyDecision:
        if definition.name in self._denylist:
            return PolicyDecision(allowed=False, reason=PolicyReason.DENIED_BY_DENYLIST)
        if self._allowlist is not None and definition.name not in self._allowlist:
            return PolicyDecision(allowed=False, reason=PolicyReason.DENIED_NOT_IN_ALLOWLIST)
        if definition.side_effect is ToolSideEffect.READ_ONLY:
            return PolicyDecision(allowed=True, reason=PolicyReason.ALLOWED_READ_ONLY)
        return await self._ask_approver(definition.name, execution_id, call_id, arguments)

    async def _ask_approver(
        self, tool_name: str, execution_id: str, call_id: str, arguments: Mapping[str, Any]
    ) -> PolicyDecision:
        request = ApprovalRequest(
            execution_id=execution_id, call_id=call_id, tool_name=tool_name, arguments=arguments
        )
        try:
            approved = await self._approval_handler.approve(request)
        except Exception:
            return PolicyDecision(allowed=False, reason=PolicyReason.DENIED_APPROVAL_FAILED)
        if approved is True:
            return PolicyDecision(allowed=True, reason=PolicyReason.ALLOWED_APPROVED)
        return PolicyDecision(allowed=False, reason=PolicyReason.DENIED_NOT_APPROVED)
