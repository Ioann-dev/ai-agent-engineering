"""Fixtures for provider adapter tests: real SDK clients over a mocked HTTP transport.

The SDKs serialize requests and parse responses exactly as in production; only
the network is replaced. Handlers record each request so tests can assert the
wire format. Fixture payloads follow the documented response shapes.
"""

import json
from collections.abc import Callable
from typing import Any

import httpx2

Handler = Callable[[httpx2.Request], httpx2.Response]


class Recorder:
    def __init__(self, response: Handler | httpx2.Response) -> None:
        self._response = response
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        if callable(self._response):
            return self._response(request)
        return self._response

    def body(self, index: int = -1) -> dict[str, Any]:
        return json.loads(self.requests[index].content)  # type: ignore[no-any-return]


def http_client(recorder: Recorder) -> httpx2.AsyncClient:
    return httpx2.AsyncClient(transport=httpx2.MockTransport(recorder))


def json_response(payload: dict[str, Any], status: int = 200) -> httpx2.Response:
    return httpx2.Response(status, json=payload)


# ---- OpenAI Responses API fixtures -------------------------------------------------


def openai_response(
    output: list[dict[str, Any]],
    *,
    status: str = "completed",
    usage: dict[str, Any] | None = None,
    incomplete_reason: str | None = None,
    error: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": "resp_test",
        "object": "response",
        "created_at": 1700000000,
        "status": status,
        "model": "test-model",
        "output": output,
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "error": error,
        "incomplete_details": {"reason": incomplete_reason} if incomplete_reason else None,
    }
    if usage is not False:  # type: ignore[comparison-overlap]
        payload["usage"] = usage or openai_usage(10, 5)
    return payload


def openai_usage(prompt: int, completion: int) -> dict[str, Any]:
    return {
        "input_tokens": prompt,
        "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
        "output_tokens": completion,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": prompt + completion,
    }


def openai_message(text: str) -> dict[str, Any]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def openai_call(call_id: str, name: str, arguments: str) -> dict[str, Any]:
    return {
        "id": f"fc_{call_id}",
        "type": "function_call",
        "call_id": call_id,
        "name": name,
        "arguments": arguments,
        "status": "completed",
    }


OPENAI_REASONING = {
    "id": "rs_1",
    "type": "reasoning",
    "summary": [],
    "encrypted_content": "ENCRYPTED-REASONING",
}


def openai_error(code: str | None, message: str = "provider detail SECRET-BODY") -> dict[str, Any]:
    return {"error": {"message": message, "type": "api_error", "param": None, "code": code}}


# ---- Anthropic Messages API fixtures -----------------------------------------------


def anthropic_message(
    content: list[dict[str, Any]],
    *,
    stop_reason: str | None = "end_turn",
    usage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": "test-model",
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
    }
    if usage is not False:  # type: ignore[comparison-overlap]
        payload["usage"] = usage or {"input_tokens": 10, "output_tokens": 5}
    return payload


def anthropic_error(
    error_type: str, message: str = "provider detail SECRET-BODY"
) -> dict[str, Any]:
    return {"type": "error", "error": {"type": error_type, "message": message}}
