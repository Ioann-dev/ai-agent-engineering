"""Provider factory with explicit selection.

* ``fake`` (the default) never touches the network.
* ``openai`` / ``anthropic`` are used only when explicitly selected *and*
  fully configured; there is no fallback from one provider to another.
* Construction makes no network request. SDK modules are imported lazily, so
  the base installation works without the optional extras.
* Errors name the missing setting or extra, never a value.
"""

import importlib
from collections.abc import Sequence
from typing import Any

from ai_agent_engineering.config import Settings
from ai_agent_engineering.exceptions import ConfigurationError
from ai_agent_engineering.infrastructure.fake_provider import (
    EchoLLMProvider,
    FakeLLMProvider,
    FakeStep,
)
from ai_agent_engineering.llm import AnthropicConfig, LLMProvider, OpenAIConfig


def create_provider(
    settings: Settings, *, fake_script: Sequence[FakeStep] | None = None
) -> LLMProvider:
    """Build the provider selected by ``settings.llm_provider``.

    ``fake_script`` applies only to the fake provider: a script gives a
    ``FakeLLMProvider``; without one you get the stateless ``EchoLLMProvider``.
    """
    if settings.llm_provider == "fake":
        return FakeLLMProvider(fake_script) if fake_script is not None else EchoLLMProvider()
    if settings.llm_provider == "openai":
        _require(settings.openai_api_key, settings.openai_model, "OPENAI", "OpenAI")
        module = _load_adapter("openai_provider", "openai")
        config = OpenAIConfig.model_validate(
            {
                "api_key": settings.openai_api_key,
                "model": settings.openai_model,
                "reasoning_state": settings.openai_reasoning_state,
            }
        )
        provider: LLMProvider = module.OpenAIProvider(config)
        return provider
    _require(settings.anthropic_api_key, settings.anthropic_model, "ANTHROPIC", "Anthropic")
    module = _load_adapter("anthropic_provider", "anthropic")
    anthropic_config = AnthropicConfig.model_validate(
        {"api_key": settings.anthropic_api_key, "model": settings.anthropic_model}
    )
    provider = module.AnthropicProvider(anthropic_config)
    return provider


async def close_provider(provider: LLMProvider) -> None:
    """Release provider resources (HTTP connections) if the provider holds any."""
    aclose = getattr(provider, "aclose", None)
    if aclose is not None:
        await aclose()


def _require(key: object, model: object, prefix: str, label: str) -> None:
    missing = [
        name
        for name, value in ((f"AGENT_{prefix}_API_KEY", key), (f"AGENT_{prefix}_MODEL", model))
        if value is None
    ]
    if missing:
        raise ConfigurationError(
            f"{label} provider selected but {' and '.join(missing)} not set. "
            "Providers other than 'fake' must be configured explicitly.",
            details={"missing": ",".join(missing)},
        )


def _load_adapter(module_name: str, extra: str) -> Any:
    try:
        return importlib.import_module(f"ai_agent_engineering.infrastructure.{module_name}")
    except ImportError:
        raise ConfigurationError(
            f"The '{extra}' package is not installed. Install the optional extra: "
            f"pip install 'ai-agent-engineering[{extra}]' (or: uv sync --extra {extra}).",
            details={"extra": extra},
        ) from None
