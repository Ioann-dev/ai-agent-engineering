"""Complete agent loops through the real SDKs over a mocked HTTP transport.

These verify wire formats and the runtime/adapter contract. They are NOT real
provider interoperability tests: no request ever leaves the process.
"""

from typing import Any

import pytest

pytest.importorskip("openai")
pytest.importorskip("anthropic")

import httpx2
from anthropic import AsyncAnthropic
from openai import AsyncOpenAI
from pydantic import SecretStr

from ai_agent_engineering.domain import ErrorCode, ExecutionStatus, TerminationReason
from ai_agent_engineering.infrastructure.anthropic_provider import AnthropicProvider
from ai_agent_engineering.infrastructure.openai_provider import OpenAIProvider
from ai_agent_engineering.llm import AnthropicConfig, OpenAIConfig
from ai_agent_engineering.runtime import AgentRuntime
from ai_agent_engineering.tools import ToolRegistry
from ai_agent_engineering.tools.builtin import register_builtin_tools
from tests.provider_support import (
    OPENAI_REASONING,
    Recorder,
    anthropic_error,
    anthropic_message,
    http_client,
    json_response,
    openai_call,
    openai_error,
    openai_message,
    openai_response,
)
from tests.support import RecordingSleep, make_request


def _sequence(*responses: httpx2.Response) -> Recorder:
    queue = list(responses)
    return Recorder(lambda request: queue.pop(0))


def _registry() -> ToolRegistry:
    registry = ToolRegistry()
    register_builtin_tools(registry)
    return registry


def _openai(recorder: Recorder) -> OpenAIProvider:
    client = AsyncOpenAI(api_key="sk-test", max_retries=0, http_client=http_client(recorder))
    return OpenAIProvider(OpenAIConfig(api_key=SecretStr("sk-test"), model="m"), client=client)


def _anthropic(recorder: Recorder) -> AnthropicProvider:
    client = AsyncAnthropic(api_key="sk-test", max_retries=0, http_client=http_client(recorder))
    return AnthropicProvider(
        AnthropicConfig(api_key=SecretStr("sk-test"), model="m"), client=client
    )


ADD_ARGS = '{"operation":"add","left":"2","right":"3"}'


async def test_openai_tool_loop_with_stateless_reasoning_replay() -> None:
    recorder = _sequence(
        json_response(
            openai_response([OPENAI_REASONING, openai_call("call_1", "calculator", ADD_ARGS)])
        ),
        json_response(openai_response([openai_message("The sum is 5.")])),
    )
    runtime = AgentRuntime(_openai(recorder), _registry())
    report = await runtime.execute(make_request("2+3?"))

    assert report.status is ExecutionStatus.SUCCEEDED
    assert report.response.message is not None
    assert report.response.message.content == "The sum is 5."
    first, second = recorder.body(0), recorder.body(1)
    assert [t["name"] for t in first["tools"]] == [
        "calculator",
        "reference_lookup",
        "text_stats",
        "unit_converter",
    ]
    assert first["max_output_tokens"] <= 4096
    assert second["input"][1] == OPENAI_REASONING
    assert second["input"][2]["type"] == "function_call"
    assert second["input"][3] == {
        "type": "function_call_output",
        "call_id": "call_1",
        "output": '{"output":{"result":"5"}}',
    }
    assert report.usage.total_tokens == 30  # 2 responses x (10 + 5) reported tokens


async def test_anthropic_tool_loop() -> None:
    recorder = _sequence(
        json_response(
            anthropic_message(
                [
                    {"type": "text", "text": "Computing."},
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "calculator",
                        "input": {"operation": "add", "left": "2", "right": "3"},
                    },
                ],
                stop_reason="tool_use",
            )
        ),
        json_response(anthropic_message([{"type": "text", "text": "The sum is 5."}])),
    )
    report = await AgentRuntime(_anthropic(recorder), _registry()).execute(make_request("2+3?"))
    assert report.status is ExecutionStatus.SUCCEEDED
    second = recorder.body(1)
    assert second["messages"][1]["content"][0] == {"type": "text", "text": "Computing."}
    assert second["messages"][2] == {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "toolu_1",
                "content": '{"output":{"result":"5"}}',
            }
        ],
    }
    assert recorder.body(0)["max_tokens"] <= 4096


@pytest.mark.parametrize("provider_kind", ["openai", "anthropic"])
async def test_runtime_owns_retries_exactly_once(provider_kind: str) -> None:
    if provider_kind == "openai":
        make: Any = _openai
        failure = json_response(openai_error("rate_limit_exceeded"), 429)
        success = json_response(openai_response([openai_message("ok")]))
    else:
        make = _anthropic
        failure = json_response(anthropic_error("rate_limit_error"), 429)
        success = json_response(anthropic_message([{"type": "text", "text": "ok"}]))
    recorder = _sequence(failure, success)
    sleep = RecordingSleep()
    report = await AgentRuntime(make(recorder), _registry(), sleep=sleep).execute(make_request())
    assert report.status is ExecutionStatus.SUCCEEDED
    assert len(recorder.requests) == 2  # one failure + one runtime retry; the SDK added none
    assert report.stats.provider_retries == 1
    assert len(sleep.delays) == 1


@pytest.mark.parametrize("provider_kind", ["openai", "anthropic"])
async def test_permanent_errors_are_not_retried(provider_kind: str) -> None:
    if provider_kind == "openai":
        make: Any = _openai
        failure = json_response(openai_error("invalid_api_key", "bad key SECRET"), 401)
    else:
        make = _anthropic
        failure = json_response(anthropic_error("authentication_error", "bad key SECRET"), 401)
    recorder = _sequence(failure, failure)
    report = await AgentRuntime(make(recorder), _registry(), sleep=RecordingSleep()).execute(
        make_request()
    )
    assert report.termination_reason is TerminationReason.PROVIDER_FAILURE
    assert report.response.error is not None
    assert report.response.error.code is ErrorCode.PROVIDER_AUTHENTICATION
    assert len(recorder.requests) == 1
    assert "SECRET" not in report.model_dump_json(exclude={"transcript"})


async def test_response_over_budget_runs_no_tools_and_keeps_actual_usage() -> None:
    heavy = openai_response(
        [openai_call("call_1", "calculator", ADD_ARGS)],
        usage={
            "input_tokens": 9000,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens": 500,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 9500,
        },
    )
    recorder = _sequence(json_response(heavy), json_response(heavy))
    report = await AgentRuntime(_openai(recorder), _registry()).execute(
        make_request(max_total_tokens=9000)
    )
    assert report.status is ExecutionStatus.LIMIT_EXCEEDED
    assert report.termination_reason is TerminationReason.TOKEN_LIMIT
    assert report.usage.total_tokens == 9500
    assert report.stats.tool_calls_attempted == 0
    assert len(recorder.requests) == 1


async def test_truncated_output_ends_as_a_limit_through_the_real_sdk() -> None:
    recorder = _sequence(
        json_response(
            openai_response(
                [openai_message("par")], status="incomplete", incomplete_reason="max_output_tokens"
            )
        )
    )
    report = await AgentRuntime(_openai(recorder), _registry()).execute(make_request())
    assert report.termination_reason is TerminationReason.TOKEN_LIMIT
    assert report.response.message is None


async def test_malformed_tool_call_terminates_without_inventing_arguments() -> None:
    recorder = _sequence(
        json_response(openai_response([openai_call("call_1", "calculator", "{oops")]))
    )
    report = await AgentRuntime(_openai(recorder), _registry()).execute(make_request())
    assert report.status is ExecutionStatus.FAILED
    assert report.response.error is not None
    assert report.response.error.code is ErrorCode.PROVIDER_MALFORMED_RESPONSE
    assert report.stats.tool_calls_attempted == 0
    assert report.usage.total_tokens == 15  # usage of the bad response is still accounted
