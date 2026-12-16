import pytest
from pydantic import ValidationError

from ai_agent_engineering.domain import (
    AgentRequest,
    AgentResponse,
    ErrorCode,
    ErrorInfo,
    ExecutionContext,
    ExecutionLimits,
    ExecutionReport,
    ExecutionStats,
    ExecutionStatus,
    Message,
    MessageRole,
    TerminationReason,
    TokenUsage,
    ToolCall,
    ToolDefinition,
    ToolResult,
    ToolSideEffect,
)


def _call() -> ToolCall:
    return ToolCall(id="c1", name="lookup", arguments={"q": "x"})


def _definition(side_effect: ToolSideEffect) -> ToolDefinition:
    return ToolDefinition(
        name="t", description="d", side_effect=side_effect, input_schema={}, output_schema={}
    )


class TestMessage:
    def test_factories_set_roles(self) -> None:
        assert Message.system("s").role is MessageRole.SYSTEM
        assert Message.user("u").role is MessageRole.USER
        assert Message.assistant("a").role is MessageRole.ASSISTANT
        assert Message.tool("c1", "r").role is MessageRole.TOOL

    def test_is_immutable(self) -> None:
        message = Message.user("hi")
        with pytest.raises(ValidationError):
            message.content = "changed"  # type: ignore[misc]

    def test_rejects_unknown_fields(self) -> None:
        with pytest.raises(ValidationError):
            Message(role=MessageRole.USER, content="hi", extra="x")  # type: ignore[call-arg]

    @pytest.mark.parametrize("role", [MessageRole.SYSTEM, MessageRole.USER, MessageRole.ASSISTANT])
    def test_rejects_blank_content(self, role: MessageRole) -> None:
        with pytest.raises(ValidationError, match="must not be empty"):
            Message(role=role, content="   ")

    def test_assistant_may_have_only_tool_calls(self) -> None:
        message = Message.assistant(tool_calls=(_call(),))
        assert message.content == ""
        assert message.tool_calls[0].name == "lookup"

    def test_tool_calls_only_on_assistant(self) -> None:
        with pytest.raises(ValidationError, match="only assistant"):
            Message(role=MessageRole.USER, content="hi", tool_calls=(_call(),))

    def test_tool_message_requires_call_id(self) -> None:
        with pytest.raises(ValidationError, match="tool_call_id"):
            Message(role=MessageRole.TOOL, content="result")

    def test_call_id_rejected_on_non_tool_message(self) -> None:
        with pytest.raises(ValidationError, match="only valid on tool"):
            Message(role=MessageRole.USER, content="hi", tool_call_id="c1")


class TestTools:
    @pytest.mark.parametrize("name", ["", "Upper", "1abc", "has-dash", "x" * 65])
    def test_rejects_invalid_tool_names(self, name: str) -> None:
        with pytest.raises(ValidationError):
            ToolCall(id="c1", name=name)

    def test_definition_read_only_flag(self) -> None:
        assert _definition(ToolSideEffect.READ_ONLY).is_read_only
        assert not _definition(ToolSideEffect.SIDE_EFFECTING).is_read_only

    def test_result_requires_exactly_one_outcome(self) -> None:
        error = ErrorInfo(code=ErrorCode.TOOL_EXECUTION, message="boom")
        with pytest.raises(ValidationError, match="exactly one"):
            ToolResult(call_id="c1", tool_name="t")
        with pytest.raises(ValidationError, match="exactly one"):
            ToolResult(call_id="c1", tool_name="t", output={}, error=error)

    def test_result_error_flag(self) -> None:
        error = ErrorInfo(code=ErrorCode.TOOL_EXECUTION, message="boom")
        assert ToolResult(call_id="c1", tool_name="t", error=error).is_error
        assert not ToolResult(call_id="c1", tool_name="t", output={}).is_error


class TestUsageAndLimits:
    def test_usage_totals_and_adds(self) -> None:
        total = TokenUsage(prompt_tokens=3, completion_tokens=2) + TokenUsage(prompt_tokens=1)
        assert total == TokenUsage(prompt_tokens=4, completion_tokens=2)
        assert total.total_tokens == 6

    def test_usage_rejects_negative(self) -> None:
        with pytest.raises(ValidationError):
            TokenUsage(prompt_tokens=-1)

    @pytest.mark.parametrize(
        "field",
        [
            "max_steps=0",
            "max_steps=101",
            "max_tool_calls=-1",
            "max_tool_calls=501",
            "timeout_seconds=0",
            "timeout_seconds=3601",
        ],
    )
    def test_limits_reject_out_of_range(self, field: str) -> None:
        name, value = field.split("=")
        with pytest.raises(ValidationError):
            ExecutionLimits.model_validate({name: float(value)})

    def test_limits_allow_zero_tool_calls(self) -> None:
        assert ExecutionLimits(max_tool_calls=0).max_tool_calls == 0


class TestRequestAndResponse:
    def test_request_requires_messages(self) -> None:
        with pytest.raises(ValidationError):
            AgentRequest(messages=())

    def test_contexts_get_unique_ids(self) -> None:
        assert ExecutionContext().request_id != ExecutionContext().request_id

    def test_succeeded_response_needs_message(self) -> None:
        with pytest.raises(ValidationError, match="requires a message"):
            AgentResponse(request_id="r", status=ExecutionStatus.SUCCEEDED)

    def test_succeeded_response_rejects_error(self) -> None:
        error = ErrorInfo(code=ErrorCode.PROVIDER, message="x")
        with pytest.raises(ValidationError, match="no error"):
            AgentResponse(
                request_id="r",
                status=ExecutionStatus.SUCCEEDED,
                message=Message.assistant("ok"),
                error=error,
            )

    @pytest.mark.parametrize(
        "status",
        [ExecutionStatus.FAILED, ExecutionStatus.TIMED_OUT, ExecutionStatus.LIMIT_EXCEEDED],
    )
    def test_failed_statuses_need_error(self, status: ExecutionStatus) -> None:
        with pytest.raises(ValidationError, match="requires an error"):
            AgentResponse(request_id="r", status=status)

    def test_non_terminal_response_needs_nothing(self) -> None:
        response = AgentResponse(request_id="r", status=ExecutionStatus.RUNNING)
        assert not response.status.is_terminal

    def test_error_info_rejects_empty_message(self) -> None:
        with pytest.raises(ValidationError):
            ErrorInfo(code=ErrorCode.PROVIDER, message="")


class TestPhaseTwoDomain:
    def test_policy_denied_is_a_terminal_status(self) -> None:
        assert ExecutionStatus.POLICY_DENIED.is_terminal

    def test_every_termination_reason_maps_to_a_terminal_status(self) -> None:
        assert all(reason.status.is_terminal for reason in TerminationReason)
        assert TerminationReason.FINAL_RESPONSE.status is ExecutionStatus.SUCCEEDED

    def test_new_limits_have_safe_defaults(self) -> None:
        limits = ExecutionLimits()
        assert limits.max_provider_requests >= 1
        assert limits.max_total_tokens >= 1
        assert 0 < limits.tool_timeout_seconds <= limits.timeout_seconds

    @pytest.mark.parametrize(
        "field",
        [
            "max_provider_requests=0",
            "max_provider_retries=-1",
            "max_provider_retries=11",
            "max_total_tokens=0",
            "provider_timeout_seconds=0",
            "tool_timeout_seconds=0",
            "max_tool_input_bytes=1",
            "max_tool_output_bytes=2000000",
        ],
    )
    def test_new_limits_reject_out_of_range(self, field: str) -> None:
        name, value = field.split("=")
        with pytest.raises(ValidationError):
            ExecutionLimits.model_validate({name: float(value)})

    def _report(self, **overrides: object) -> ExecutionReport:
        fields: dict[str, object] = {
            "execution_id": "e1",
            "request_id": "r1",
            "status": ExecutionStatus.SUCCEEDED,
            "termination_reason": TerminationReason.FINAL_RESPONSE,
            "response": AgentResponse(
                request_id="r1", status=ExecutionStatus.SUCCEEDED, message=Message.assistant("ok")
            ),
            "stats": ExecutionStats(
                steps=1,
                provider_requests=1,
                provider_retries=0,
                tool_calls_attempted=0,
                tool_calls_succeeded=0,
                tool_calls_failed=0,
                tool_calls_denied=0,
                elapsed_seconds=0.1,
            ),
            "usage": TokenUsage(),
            "transcript": (Message.user("hi"),),
        }
        return ExecutionReport.model_validate({**fields, **overrides})

    def test_consistent_report_is_accepted(self) -> None:
        assert self._report().status is ExecutionStatus.SUCCEEDED

    def test_report_rejects_non_terminal_status(self) -> None:
        with pytest.raises(ValidationError, match="terminal"):
            self._report(status=ExecutionStatus.RUNNING)

    def test_report_rejects_reason_status_mismatch(self) -> None:
        with pytest.raises(ValidationError, match="does not match status"):
            self._report(termination_reason=TerminationReason.STEP_LIMIT)

    def test_report_rejects_response_status_mismatch(self) -> None:
        mismatch = AgentResponse(
            request_id="r1",
            status=ExecutionStatus.FAILED,
            error=ErrorInfo(code=ErrorCode.PROVIDER, message="x"),
        )
        with pytest.raises(ValidationError, match="response status"):
            self._report(response=mismatch)
