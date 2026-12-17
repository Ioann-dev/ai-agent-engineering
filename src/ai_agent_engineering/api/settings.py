"""API server configuration. The access token has no default and is never printed."""

import ipaddress
from pathlib import Path

from pydantic import Field, SecretStr, ValidationError, ValidationInfo, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from ai_agent_engineering.exceptions import ConfigurationError


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class ApiSettings(BaseSettings):
    """``AGENT_API_*`` variables. Single-tenant, trusted-operator API: see the README."""

    model_config = SettingsConfigDict(
        env_prefix="AGENT_API_", env_file=".env", extra="ignore", frozen=True
    )

    token: SecretStr = Field(min_length=16, max_length=256)
    """Shared secret clients send as ``Authorization: Bearer <token>``. Required; no default."""
    allow_remote_bind: bool = False
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    max_body_bytes: int = Field(default=16_384, ge=256, le=1_048_576)
    docs_enabled: bool = False
    """Serve /docs, /redoc and /openapi.json (unauthenticated; they contain no secrets)."""
    max_active_tasks: int = Field(default=4, ge=1, le=64)
    max_queued_tasks: int = Field(default=16, ge=0, le=1000)
    max_stored_results: int = Field(default=200, ge=1, le=10_000)
    result_ttl_seconds: float = Field(default=900.0, gt=0, le=86_400)
    shutdown_grace_seconds: float = Field(default=5.0, gt=0, le=60)
    rate_limit_per_minute: float = Field(default=600.0, ge=0, le=1_000_000)
    """Sustained requests per minute per peer address; 0 disables rate limiting."""
    rate_limit_burst: int = Field(default=100, ge=1, le=100_000)
    max_in_flight_requests: int = Field(default=64, ge=1, le=10_000)
    max_tracked_clients: int = Field(default=1024, ge=1, le=100_000)
    auth_failure_limit: int = Field(default=10, ge=0, le=1000)
    """Failed authentications per window before a peer is locked out; 0 disables lockout."""
    auth_failure_window_seconds: float = Field(default=60.0, gt=0, le=3600)

    @field_validator("host")
    @classmethod
    def _loopback_unless_allowed(cls, host: str, info: ValidationInfo) -> str:
        if not _is_loopback(host) and not info.data.get("allow_remote_bind", False):
            raise ValueError("a non-loopback host requires allow_remote_bind")
        return host


def load_api_settings(env_file: str | Path | None = ".env") -> ApiSettings:
    """Load API settings; errors name the variables and never echo their values."""
    try:
        return ApiSettings(_env_file=env_file)
    except ValidationError as exc:
        names = sorted(
            f"AGENT_API_{'.'.join(str(part) for part in err['loc'])}".upper()
            for err in exc.errors()
        )
        raise ConfigurationError(
            "Invalid API configuration for: " + ", ".join(names),
            details={"invalid": ",".join(names)},
        ) from None
