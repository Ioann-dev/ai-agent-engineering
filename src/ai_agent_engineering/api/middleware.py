"""Pure-ASGI middleware: request correlation, structured request logging, body-size limit.

Pure ASGI (not ``BaseHTTPMiddleware``) so request bodies are never buffered by
the framework before the size limit applies, and so an unhandled error cannot
escape as a traceback.
"""

import json
import re
import time
from contextlib import suppress
from typing import Any
from uuid import uuid4

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ai_agent_engineering.tracing import StructuredLogger

REQUEST_ID_HEADER = b"x-request-id"
_VALID_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{8,64}$")


def _json_response(status: int, code: str, message: str, request_id: str) -> list[Message]:
    body = json.dumps(
        {"error": {"code": code, "message": message, "request_id": request_id}}
    ).encode()
    headers = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode()),
        (REQUEST_ID_HEADER, request_id.encode()),
    ]
    return [
        {"type": "http.response.start", "status": status, "headers": headers},
        {"type": "http.response.body", "body": body},
    ]


class RequestContextMiddleware:
    """Assigns a request id, logs one structured line per request, contains failures.

    Logged: request id, method, matched route *template*, status, duration. Never
    headers (so never the Authorization header), query strings, paths with
    identifiers, or bodies.
    """

    def __init__(self, app: ASGIApp, logger: StructuredLogger) -> None:
        self._app = app
        self._logger = logger

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        supplied = dict(scope["headers"]).get(REQUEST_ID_HEADER, b"").decode("latin-1")
        request_id = supplied if _VALID_REQUEST_ID.fullmatch(supplied) else uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        started = time.monotonic()
        status = 500
        response_started = False

        async def send_with_id(message: Message) -> None:
            nonlocal status, response_started
            if message["type"] == "http.response.start":
                response_started = True
                status = message["status"]
                headers = [(k, v) for k, v in message.get("headers", []) if k != REQUEST_ID_HEADER]
                headers.append((REQUEST_ID_HEADER, request_id.encode()))
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self._app(scope, receive, send_with_id)
        except Exception:
            self._log_error(request_id)
            if not response_started:
                status = 500
                for message in _json_response(
                    500, "internal_error", "The server could not process the request.", request_id
                ):
                    await send(message)
        finally:
            route = scope.get("route")
            self._logger.log(
                "http_request",
                request_id=request_id,
                method=scope.get("method", ""),
                route=getattr(route, "path", "unmatched"),
                status_code=status,
                duration_ms=int((time.monotonic() - started) * 1000),
            )

    def _log_error(self, request_id: str) -> None:
        with suppress(Exception):
            self._logger.warning(
                "http_unhandled_error", request_id=request_id, error_category="internal_error"
            )


class BodyLimitMiddleware:
    """Rejects bodies over ``max_bytes`` with 413 without trusting ``Content-Length``.

    The body is read in full, up to the limit plus one chunk, before the
    application runs: chunked requests and a lying or missing Content-Length are
    all counted on the bytes actually received. A body that fits is replayed to
    the application unchanged.
    """

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self._app = app
        self._max = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        request_id = scope.get("state", {}).get("request_id", uuid4().hex)
        declared = dict(scope["headers"]).get(b"content-length")
        if declared is not None and declared.isdigit() and int(declared) > self._max:
            await self._reject(send, request_id)
            return
        chunks: list[bytes] = []
        received = 0
        more = True
        while more:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            body = message.get("body", b"")
            received += len(body)
            if received > self._max:
                await self._reject(send, request_id)
                return
            chunks.append(body)
            more = message.get("more_body", False)
        replay: dict[str, Any] = {
            "type": "http.request",
            "body": b"".join(chunks),
            "more_body": False,
        }
        delivered = False

        async def replay_receive() -> Message:
            nonlocal delivered
            if not delivered:
                delivered = True
                return dict(replay)
            return await receive()

        await self._app(scope, replay_receive, send)

    @staticmethod
    async def _reject(send: Send, request_id: str) -> None:
        for message in _json_response(
            413, "request_too_large", "The request body is too large.", request_id
        ):
            await send(message)
