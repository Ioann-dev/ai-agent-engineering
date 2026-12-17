"""Bearer-token authentication for the single-tenant, trusted-operator API."""

import hashlib
import hmac
from collections.abc import Awaitable, Callable
from typing import Annotated

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import SecretStr

from ai_agent_engineering.api.errors import ApiError

bearer_scheme = HTTPBearer(auto_error=False, description="Server-configured API token.")


def _digest(value: str) -> bytes:
    return hashlib.sha256(value.encode("utf-8")).digest()


def make_authenticator(token: SecretStr) -> Callable[..., Awaitable[None]]:
    """Build a dependency that accepts only the configured token.

    Both sides are hashed to a fixed length first, so ``hmac.compare_digest`` runs
    in constant time regardless of the supplied token's length or content.
    """
    expected = _digest(token.get_secret_value())

    async def authenticate(
        request: Request,
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
    ) -> None:
        supplied = credentials.credentials if credentials is not None else ""
        if credentials is None or not hmac.compare_digest(_digest(supplied), expected):
            raise ApiError(
                401,
                "unauthorized",
                "Missing or invalid credentials.",
                headers={"WWW-Authenticate": "Bearer"},
            )

    return authenticate
