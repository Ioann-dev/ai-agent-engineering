import pytest
from pydantic import SecretStr

from ai_agent_engineering.api.settings import ApiSettings, load_api_settings
from ai_agent_engineering.exceptions import ConfigurationError

TOKEN = "synthetic-token-0123456789abcdef"  # noqa: S105 - synthetic test credential


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "TOKEN",
        "HOST",
        "PORT",
        "ALLOW_REMOTE_BIND",
        "MAX_BODY_BYTES",
        "DOCS_ENABLED",
        "MAX_ACTIVE_TASKS",
        "MAX_QUEUED_TASKS",
        "MAX_STORED_RESULTS",
        "RESULT_TTL_SECONDS",
    ):
        monkeypatch.delenv(f"AGENT_API_{name}", raising=False)


def test_the_token_has_no_default() -> None:
    with pytest.raises(ConfigurationError) as info:
        load_api_settings(env_file=None)
    assert "AGENT_API_TOKEN" in str(info.value)


@pytest.mark.parametrize("token", ["short", "x" * 15, "x" * 257])
def test_weak_or_oversized_tokens_are_rejected_without_echoing_them(
    monkeypatch: pytest.MonkeyPatch, token: str
) -> None:
    monkeypatch.setenv("AGENT_API_TOKEN", token)
    with pytest.raises(ConfigurationError) as info:
        load_api_settings(env_file=None)
    assert token not in str(info.value) or token == ""


def test_defaults_are_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_API_TOKEN", TOKEN)
    settings = load_api_settings(env_file=None)
    assert settings.host == "127.0.0.1"
    assert settings.allow_remote_bind is False
    assert settings.docs_enabled is False
    assert settings.max_body_bytes == 16_384
    for text in (repr(settings), str(settings), settings.model_dump_json()):
        assert TOKEN not in text


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1", "127.0.0.5"])
def test_loopback_hosts_are_always_allowed(host: str) -> None:
    assert ApiSettings(_env_file=None, token=SecretStr(TOKEN), host=host).host == host


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.10", "example.com", "::"])  # noqa: S104
def test_non_loopback_hosts_need_an_explicit_opt_in(
    monkeypatch: pytest.MonkeyPatch, host: str
) -> None:
    monkeypatch.setenv("AGENT_API_TOKEN", TOKEN)
    monkeypatch.setenv("AGENT_API_HOST", host)
    with pytest.raises(ConfigurationError) as info:
        load_api_settings(env_file=None)
    assert "AGENT_API_HOST" in str(info.value)
    monkeypatch.setenv("AGENT_API_ALLOW_REMOTE_BIND", "true")
    assert load_api_settings(env_file=None).host == host


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("PORT", "0"),
        ("PORT", "70000"),
        ("MAX_BODY_BYTES", "10"),
        ("MAX_BODY_BYTES", "99999999"),
        ("MAX_ACTIVE_TASKS", "0"),
        ("MAX_STORED_RESULTS", "0"),
        ("RESULT_TTL_SECONDS", "0"),
    ],
)
def test_bounds_are_validated(monkeypatch: pytest.MonkeyPatch, name: str, value: str) -> None:
    monkeypatch.setenv("AGENT_API_TOKEN", TOKEN)
    monkeypatch.setenv(f"AGENT_API_{name}", value)
    with pytest.raises(ConfigurationError, match=f"AGENT_API_{name}"):
        load_api_settings(env_file=None)
