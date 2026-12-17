import sys
from pathlib import Path

import pytest

from ai_agent_engineering.config import Settings, load_settings
from ai_agent_engineering.domain import Message
from ai_agent_engineering.exceptions import ConfigurationError
from ai_agent_engineering.infrastructure import (
    EchoLLMProvider,
    FakeLLMProvider,
    close_provider,
    create_provider,
    text_response,
)
from ai_agent_engineering.llm import LLMProvider, LLMRequest

KEY = "sk-synthetic-FACTORY-SECRET"


def _settings(monkeypatch: pytest.MonkeyPatch, **env: str) -> Settings:
    for name, value in env.items():
        monkeypatch.setenv(f"AGENT_{name}", value)
    return load_settings(env_file=None)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "LLM_PROVIDER",
        "OPENAI_API_KEY",
        "OPENAI_MODEL",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_MODEL",
    ):
        monkeypatch.delenv(f"AGENT_{name}", raising=False)


def test_default_is_the_offline_fake(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = create_provider(_settings(monkeypatch))
    assert isinstance(provider, EchoLLMProvider)
    assert isinstance(provider, LLMProvider)


def test_fake_with_a_script(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = create_provider(_settings(monkeypatch), fake_script=[text_response("x")])
    assert isinstance(provider, FakeLLMProvider)
    assert provider.remaining == 1


@pytest.mark.parametrize("name", ["OPENAI", "ANTHROPIC"])
def test_selected_provider_requires_explicit_key_and_model(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    settings = _settings(monkeypatch, LLM_PROVIDER=name.lower())
    with pytest.raises(ConfigurationError) as info:
        create_provider(settings)
    assert f"AGENT_{name}_API_KEY" in str(info.value)
    assert f"AGENT_{name}_MODEL" in str(info.value)
    assert "fake" not in info.value.details.get("missing", "")  # no silent fallback


@pytest.mark.parametrize("name", ["OPENAI", "ANTHROPIC"])
def test_missing_only_the_model_is_reported_precisely(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    settings = _settings(monkeypatch, LLM_PROVIDER=name.lower(), **{f"{name}_API_KEY": KEY})
    with pytest.raises(ConfigurationError) as info:
        create_provider(settings)
    assert info.value.details == {"missing": f"AGENT_{name}_MODEL"}
    assert KEY not in str(info.value)


def test_credentials_for_another_provider_are_not_used(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings(
        monkeypatch, LLM_PROVIDER="anthropic", OPENAI_API_KEY=KEY, OPENAI_MODEL="m"
    )
    with pytest.raises(ConfigurationError, match="ANTHROPIC"):
        create_provider(settings)


@pytest.mark.parametrize(
    ("name", "class_name"), [("openai", "OpenAIProvider"), ("anthropic", "AnthropicProvider")]
)
async def test_configured_provider_is_built_without_network_access(
    monkeypatch: pytest.MonkeyPatch, name: str, class_name: str
) -> None:
    pytest.importorskip(name)
    import httpx2

    async def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("network access during construction")

    monkeypatch.setattr(httpx2.AsyncClient, "send", forbidden)
    settings = _settings(
        monkeypatch,
        LLM_PROVIDER=name,
        **{f"{name.upper()}_API_KEY": KEY, f"{name.upper()}_MODEL": "any-model"},
    )
    provider = create_provider(settings)
    assert type(provider).__name__ == class_name
    assert KEY not in repr(provider)
    assert "any-model" in repr(provider)
    await close_provider(provider)


@pytest.mark.parametrize("name", ["openai", "anthropic"])
def test_missing_optional_extra_gives_an_actionable_error(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.setitem(sys.modules, name, None)  # simulates "not installed"
    monkeypatch.delitem(
        sys.modules, f"ai_agent_engineering.infrastructure.{name}_provider", raising=False
    )
    settings = _settings(
        monkeypatch,
        LLM_PROVIDER=name,
        **{f"{name.upper()}_API_KEY": KEY, f"{name.upper()}_MODEL": "m"},
    )
    with pytest.raises(ConfigurationError) as info:
        create_provider(settings)
    message = str(info.value)
    assert f"ai-agent-engineering[{name}]" in message
    assert f"uv sync --extra {name}" in message
    assert KEY not in message


async def test_close_provider_is_a_no_op_without_resources() -> None:
    await close_provider(EchoLLMProvider())
    await close_provider(FakeLLMProvider([]))


async def test_close_provider_calls_aclose() -> None:
    class Closable:
        closed = False

        async def complete(self, request: LLMRequest) -> object:
            raise NotImplementedError

        async def aclose(self) -> None:
            self.closed = True

    provider = Closable()
    await close_provider(provider)  # type: ignore[arg-type]
    assert provider.closed


async def test_fake_scripts_are_isolated_per_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    script = [text_response("a")]
    first = create_provider(_settings(monkeypatch), fake_script=script)
    second = create_provider(_settings(monkeypatch), fake_script=script)
    request = LLMRequest(messages=(Message.user("x"),))
    await first.complete(request)
    assert second.remaining == 1  # type: ignore[attr-defined]
    script.append(text_response("mutated"))
    assert second.remaining == 1  # type: ignore[attr-defined]


def test_env_example_documents_provider_variables_without_real_values() -> None:
    text = (Path(__file__).parents[2] / ".env.example").read_text()
    assert "AGENT_OPENAI_API_KEY" in text
    assert "AGENT_ANTHROPIC_API_KEY" in text
    for line in text.splitlines():
        if "API_KEY" in line:
            assert line.startswith("#") or line.endswith("="), line


async def test_reasoning_state_setting_reaches_the_openai_adapter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("openai")
    settings = _settings(
        monkeypatch,
        LLM_PROVIDER="openai",
        OPENAI_API_KEY=KEY,
        OPENAI_MODEL="m",
        OPENAI_REASONING_STATE="none",
    )
    provider = create_provider(settings)
    assert provider._reasoning_state == "none"  # type: ignore[attr-defined]
    await close_provider(provider)
    monkeypatch.delenv("AGENT_OPENAI_REASONING_STATE")
    assert _settings(monkeypatch).openai_reasoning_state == "encrypted"  # the documented default
