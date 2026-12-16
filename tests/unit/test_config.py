from pathlib import Path

import pytest

from ai_agent_engineering.config import Settings, load_settings
from ai_agent_engineering.exceptions import ConfigurationError


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "AGENT_ENVIRONMENT",
        "AGENT_LOG_LEVEL",
        "AGENT_LLM_PROVIDER",
        "AGENT_MAX_STEPS",
        "AGENT_MAX_TOOL_CALLS",
        "AGENT_REQUEST_TIMEOUT_SECONDS",
        "AGENT_MAX_PROVIDER_REQUESTS",
        "AGENT_MAX_PROVIDER_RETRIES",
        "AGENT_MAX_TOTAL_TOKENS",
        "AGENT_PROVIDER_TIMEOUT_SECONDS",
        "AGENT_TOOL_TIMEOUT_SECONDS",
        "AGENT_OPENAI_API_KEY",
        "AGENT_OPENAI_MODEL",
        "AGENT_ANTHROPIC_API_KEY",
        "AGENT_ANTHROPIC_MODEL",
        "AGENT_MAX_OUTPUT_TOKENS",
        "AGENT_MAX_CONTEXT_MESSAGES",
        "AGENT_MAX_CONTEXT_TOKENS",
        "AGENT_SESSION_MAX_SESSIONS",
        "AGENT_SESSION_MAX_MESSAGES",
        "AGENT_SESSION_TTL_SECONDS",
    ):
        monkeypatch.delenv(name, raising=False)


def test_safe_defaults() -> None:
    settings = load_settings(env_file=None)
    assert settings.environment == "development"
    assert settings.llm_provider == "fake"
    limits = settings.execution_limits()
    assert (limits.max_steps, limits.max_tool_calls, limits.timeout_seconds) == (10, 20, 30.0)


def test_reads_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_MAX_STEPS", "5")
    monkeypatch.setenv("AGENT_MAX_TOOL_CALLS", "0")
    monkeypatch.setenv("AGENT_REQUEST_TIMEOUT_SECONDS", "2.5")
    limits = load_settings(env_file=None).execution_limits()
    assert (limits.max_steps, limits.max_tool_calls, limits.timeout_seconds) == (5, 0, 2.5)


def test_reads_env_file(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("AGENT_LOG_LEVEL=DEBUG\nUNRELATED=ignored\n")
    assert load_settings(env_file=env_file).log_level == "DEBUG"


def test_env_example_is_valid() -> None:
    example = Path(__file__).parents[2] / ".env.example"
    assert load_settings(env_file=example).llm_provider == "fake"


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("AGENT_MAX_STEPS", "0"),
        ("AGENT_MAX_STEPS", "not-a-number"),
        ("AGENT_MAX_TOOL_CALLS", "-1"),
        ("AGENT_REQUEST_TIMEOUT_SECONDS", "0"),
        ("AGENT_MAX_PROVIDER_REQUESTS", "0"),
        ("AGENT_MAX_PROVIDER_RETRIES", "11"),
        ("AGENT_MAX_TOTAL_TOKENS", "0"),
        ("AGENT_PROVIDER_TIMEOUT_SECONDS", "-1"),
        ("AGENT_TOOL_TIMEOUT_SECONDS", "0"),
        ("AGENT_ENVIRONMENT", "staging"),
        ("AGENT_LLM_PROVIDER", "gemini"),
        ("AGENT_OPENAI_MODEL", "bad model!"),
        ("AGENT_ANTHROPIC_MODEL", ""),
        ("AGENT_OPENAI_API_KEY", ""),
        ("AGENT_MAX_OUTPUT_TOKENS", "0"),
        ("AGENT_MAX_CONTEXT_MESSAGES", "0"),
        ("AGENT_SESSION_TTL_SECONDS", "0"),
    ],
)
def test_invalid_values_raise_configuration_error(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ConfigurationError) as info:
        load_settings(env_file=None)
    assert name in str(info.value)


def test_error_never_echoes_values(monkeypatch: pytest.MonkeyPatch) -> None:
    sentinel = "synthetic-secret-value-123"
    monkeypatch.setenv("AGENT_MAX_STEPS", sentinel)
    with pytest.raises(ConfigurationError) as info:
        load_settings(env_file=None)
    error = info.value
    assert sentinel not in str(error)
    assert sentinel not in repr(error.details)
    assert sentinel not in error.to_error_info().model_dump_json()
    assert error.__cause__ is None
    assert error.__suppress_context__


def test_settings_are_frozen() -> None:
    settings = Settings(_env_file=None)
    with pytest.raises(Exception, match="frozen"):
        settings.max_steps = 1  # type: ignore[misc]


def test_runtime_limits_are_configurable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_MAX_PROVIDER_REQUESTS", "7")
    monkeypatch.setenv("AGENT_MAX_PROVIDER_RETRIES", "1")
    monkeypatch.setenv("AGENT_MAX_TOTAL_TOKENS", "500")
    monkeypatch.setenv("AGENT_PROVIDER_TIMEOUT_SECONDS", "4")
    monkeypatch.setenv("AGENT_TOOL_TIMEOUT_SECONDS", "2")
    limits = load_settings(env_file=None).execution_limits()
    assert (limits.max_provider_requests, limits.max_provider_retries) == (7, 1)
    assert (limits.max_total_tokens, limits.provider_timeout_seconds) == (500, 4.0)
    assert limits.tool_timeout_seconds == 2.0


def test_provider_defaults_to_fake_with_no_credentials() -> None:
    settings = load_settings(env_file=None)
    assert settings.llm_provider == "fake"
    assert settings.openai_api_key is None
    assert settings.anthropic_api_key is None


def test_api_keys_are_secret_strings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_LLM_PROVIDER", "openai")
    monkeypatch.setenv("AGENT_OPENAI_API_KEY", "sk-synthetic-NEVER-PRINT")
    monkeypatch.setenv("AGENT_OPENAI_MODEL", "some-model")
    settings = load_settings(env_file=None)
    assert settings.openai_api_key is not None
    assert settings.openai_api_key.get_secret_value() == "sk-synthetic-NEVER-PRINT"
    for text in (repr(settings), str(settings), settings.model_dump_json()):
        assert "NEVER-PRINT" not in text


def test_invalid_model_id_error_does_not_echo_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_OPENAI_MODEL", "bad model SENTINEL-VALUE!")
    with pytest.raises(ConfigurationError) as info:
        load_settings(env_file=None)
    assert "AGENT_OPENAI_MODEL" in str(info.value)
    assert "SENTINEL-VALUE" not in str(info.value)


def test_model_ids_are_configuration_not_code(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_ANTHROPIC_MODEL", "vendor/model-name:2026.1@v2")
    assert load_settings(env_file=None).anthropic_model == "vendor/model-name:2026.1@v2"


def test_context_and_session_helpers_use_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_MAX_CONTEXT_MESSAGES", "7")
    monkeypatch.setenv("AGENT_SESSION_MAX_SESSIONS", "3")
    monkeypatch.setenv("AGENT_SESSION_TTL_SECONDS", "12.5")
    settings = load_settings(env_file=None)
    assert settings.context_manager()._max_messages == 7
    assert settings.session_store()._max_sessions == 3
    assert settings.session_store()._ttl == 12.5
    assert settings.execution_limits().max_output_tokens == 4096
