"""Pure-ASGI middleware: request correlation, structured request logging, body-size limit.

Pure ASGI (not ``BaseHTTPMiddleware``) so request bodies are never buffered by
the framework before the size limit applies, and so an unhandled error cannot
escape as a traceback.
"""

import json
import math
import re
import time
from contextlib import suppress
from typing import Any
from uuid import uuid4

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ai_agent_engineering.api.guards import InFlightCounter, TokenBucketLimiter
from ai_agent_engineering.metrics import NULL_METRICS, Metrics, SafeMetrics
from ai_agent_engineering.tracing import StructuredLogger

REQUEST_ID_HEADER = b"x-request-id"
_DOC_PATHS = ("/docs", "/redoc", "/openapi.json")
# Every response may contain model-generated content, so none may be cached or sniffed.
_SECURITY_HEADERS = [
    (b"cache-control", b"no-store"),
    (b"pragma", b"no-cache"),
    (b"x-content-type-options", b"nosniff"),
    (b"referrer-policy", b"no-referrer"),
]
# A strict CSP suits JSON responses; the optional interactive docs need inline scripts and CDNs.
_API_ONLY_HEADERS = [
    (b"content-security-policy", b"default-src 'none'; frame-ancestors 'none'"),
    (b"x-frame-options", b"DENY"),
]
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

    def __init__(
        self, app: ASGIApp, logger: StructuredLogger, metrics: Metrics | None = None
    ) -> None:
        self._app = app
        self._logger = logger
        self._metrics: Metrics = SafeMetrics(metrics) if metrics is not None else NULL_METRICS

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
                present = {k for k, _ in message.get("headers", [])}
                headers = [(k, v) for k, v in message.get("headers", []) if k != REQUEST_ID_HEADER]
                headers.append((REQUEST_ID_HEADER, request_id.encode()))
                headers.extend(h for h in _SECURITY_HEADERS if h[0] not in present)
                if not scope.get("path", "").startswith(_DOC_PATHS):
                    headers.extend(h for h in _API_ONLY_HEADERS if h[0] not in present)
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
            duration = time.monotonic() - started
            method = scope.get("method", "")
            self._metrics.inc(
                "http_requests_total", method=method, status_class=f"{status // 100}xx"
            )
            self._metrics.observe("http_request_duration_seconds", duration)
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


_EXEMPT = frozenset({"/health", "/ready"})


class AdmissionMiddleware:
    """Bounded admission control and rate limiting, keyed by the transport peer address.

    Liveness and readiness probes are exempt so orchestrators can always reach them; they are
    cheap and return nothing private. Everything else must fit the in-flight limit and the
    per-peer token bucket, otherwise it is refused with a small JSON body and ``Retry-After``.
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        in_flight: InFlightCounter,
        limiter: TokenBucketLimiter | None,
        metrics: Metrics | None = None,
    ) -> None:
        self._app = app
        self._in_flight = in_flight
        self._limiter = limiter
        self._metrics: Metrics = SafeMetrics(metrics) if metrics is not None else NULL_METRICS

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("path") in _EXEMPT:
            await self._app(scope, receive, send)
            return
        request_id = scope.get("state", {}).get("request_id", uuid4().hex)
        peer = peer_address(scope)
        if self._limiter is not None:
            wait = self._limiter.acquire(peer)
            if wait > 0:
                await self._refuse(
                    send, request_id, 429, "rate_limited", "Too many requests.", wait, "rate_limit"
                )
                return
        if not self._in_flight.try_enter():
            await self._refuse(
                send,
                request_id,
                503,
                "overloaded",
                "The server is busy; retry shortly.",
                1.0,
                "overload",
            )
            return
        self._metrics.set_gauge("http_in_flight_requests", self._in_flight.current)
        try:
            await self._app(scope, receive, send)
        finally:
            self._in_flight.leave()
            self._metrics.set_gauge("http_in_flight_requests", self._in_flight.current)

    async def _refuse(
        self,
        send: Send,
        request_id: str,
        status: int,
        code: str,
        message: str,
        wait: float,
        reason: str,
    ) -> None:
        self._metrics.inc("rejected_requests_total", reason=reason)
        messages = _json_response(status, code, message, request_id)
        retry = str(max(1, math.ceil(wait))).encode()
        messages[0]["headers"] = [*messages[0]["headers"], (b"retry-after", retry)]
        for message_ in messages:
            await send(message_)


def peer_address(scope: Scope) -> str:
    """The transport peer. Forwarded-for style headers are deliberately ignored."""
    client = scope.get("client")
    return str(client[0]) if client else "unknown"
