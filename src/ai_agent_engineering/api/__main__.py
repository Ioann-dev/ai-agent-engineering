"""``python -m ai_agent_engineering.api``: serve on the configured (localhost) address."""

import sys

from ai_agent_engineering.api.settings import load_api_settings
from ai_agent_engineering.exceptions import ConfigurationError
from ai_agent_engineering.tracing import configure_json_logging


def main() -> int:
    try:
        settings = load_api_settings()
    except ConfigurationError as exc:
        print(f"configuration error: {exc.message}", file=sys.stderr)
        return 2
    try:
        import uvicorn

        from ai_agent_engineering.api.app import create_app
    except ImportError:
        print(
            "The API extra is not installed: pip install 'ai-agent-engineering[api]' "
            "(or: uv sync --extra api).",
            file=sys.stderr,
        )
        return 2
    configure_json_logging()
    uvicorn.run(
        create_app(settings),
        host=settings.host,
        port=settings.port,
        access_log=False,
        log_config=None,
        server_header=False,
        # Never rewrite the client address from X-Forwarded-For / X-Real-IP: rate limiting and
        # lockout are keyed by the transport peer, and a caller must not choose its own identity.
        proxy_headers=False,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
