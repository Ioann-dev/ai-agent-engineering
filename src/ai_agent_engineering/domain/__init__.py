"""Core domain models. This package has no dependencies on other project packages."""

from ai_agent_engineering.domain.enums import (
    ErrorCode,
    ExecutionStatus,
    MessageRole,
    StopReason,
    TerminationReason,
    ToolSideEffect,
)
from ai_agent_engineering.domain.errors import ErrorInfo
from ai_agent_engineering.domain.execution import AgentRequest, AgentResponse, ExecutionContext
from ai_agent_engineering.domain.frozen import freeze, thaw
from ai_agent_engineering.domain.messages import Message
from ai_agent_engineering.domain.report import ExecutionReport, ExecutionStats
from ai_agent_engineering.domain.tools import ToolCall, ToolDefinition, ToolResult
from ai_agent_engineering.domain.usage import ExecutionLimits, TokenUsage

__all__ = [
    "AgentRequest",
    "AgentResponse",
    "ErrorCode",
    "ErrorInfo",
    "ExecutionContext",
    "ExecutionLimits",
    "ExecutionReport",
    "ExecutionStats",
    "ExecutionStatus",
    "Message",
    "MessageRole",
    "StopReason",
    "TerminationReason",
    "TokenUsage",
    "ToolCall",
    "ToolDefinition",
    "ToolResult",
    "ToolSideEffect",
    "freeze",
    "thaw",
]
