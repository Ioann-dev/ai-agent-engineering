"""Bearer-token authentication for the single-tenant, trusted-operator API."""

import hashlib
import hmac
import math
from collections.abc import Awaitable, Callable
from typing import Annotated

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import SecretStr

from ai_agent_engineering.api.errors import ApiError
from ai_agent_engineering.api.guards import AuthFailureTracker
from ai_agent_engineering.metrics import Metrics

bearer_scheme = HTTPBearer(auto_error=False, description="Server-configured API token.")


def _digest(value: str) -> bytes:
    return hashlib.sha256(value.encode("utf-8")).digest()


def make_authenticator(
    token: SecretStr,
    tracker: AuthFailureTracker | None = None,
    metrics: Metrics | None = None,
) -> Callable[..., Awaitable[None]]:
    """Build a dependency that accepts only the configured token.

    Both sides are hashed to a fixed length first, so ``hmac.compare_digest`` runs
    in constant time regardless of the supplied token's length or content.
    """
    expected = _digest(token.get_secret_value())

    async def authenticate(
        request: Request,
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
    ) -> None:
        peer = request.client.host if request.client else "unknown"
        if tracker is not None:
            wait = tracker.blocked_for(peer)
            if wait > 0:
                if metrics is not None:
                    metrics.inc("rejected_requests_total", reason="auth_lockout")
                raise ApiError(
                    429,
                    "too_many_failed_attempts",
                    "Too many failed authentication attempts.",
                    headers={"Retry-After": str(max(1, math.ceil(wait)))},
                )
        supplied = credentials.credentials if credentials is not None else ""
        if credentials is None or not hmac.compare_digest(_digest(supplied), expected):
            if tracker is not None:
                tracker.record_failure(peer)
            raise ApiError(
                401,
                "unauthorized",
                "Missing or invalid credentials.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        if tracker is not None:
            tracker.record_success(peer)

    return authenticate
