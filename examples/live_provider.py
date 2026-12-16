"""OPTIONAL live example: one real request to OpenAI or Anthropic. Not run by tests or CI.

This makes a real, billable API call. It refuses to run unless you pass
``--live`` AND have configured the provider explicitly, for example:

    uv sync --extra openai
    export AGENT_LLM_PROVIDER=openai
    export AGENT_OPENAI_API_KEY=...        # your own key
    export AGENT_OPENAI_MODEL=...          # a model id you have access to
    uv run python examples/live_provider.py --live "What is 12.5 times 4?"

(Anthropic: --extra anthropic, AGENT_LLM_PROVIDER=anthropic, AGENT_ANTHROPIC_API_KEY,
AGENT_ANTHROPIC_MODEL.) Keys are read from the environment or .env, never printed.
Nothing in this repository has been run against the live services.
"""

import argparse
import asyncio
import sys

from ai_agent_engineering.config import load_settings
from ai_agent_engineering.domain import AgentRequest, ExecutionContext, ExecutionLimits, Message
from ai_agent_engineering.exceptions import AgentEngineeringError
from ai_agent_engineering.infrastructure import close_provider, create_provider
from ai_agent_engineering.runtime import AgentRuntime
from ai_agent_engineering.tools import ToolRegistry
from ai_agent_engineering.tools.builtin import register_builtin_tools


async def run(prompt: str) -> int:
    settings = load_settings()
    if settings.llm_provider == "fake":
        print("AGENT_LLM_PROVIDER is 'fake'; set it to 'openai' or 'anthropic' explicitly.")
        return 2
    provider = create_provider(settings)
    try:
        registry = ToolRegistry()
        register_builtin_tools(registry)
        limits = ExecutionLimits(max_steps=4, max_total_tokens=4000, max_output_tokens=500)
        request = AgentRequest(
            messages=(Message.user(prompt),), context=ExecutionContext(limits=limits)
        )
        report = await AgentRuntime(provider, registry).execute(request)
    finally:
        await close_provider(provider)
    print(f"provider={settings.llm_provider} status={report.status.value}")
    if report.response.message is not None:
        print(report.response.message.content)
    if report.response.error is not None:
        print(f"error: {report.response.error.code.value}: {report.response.error.message}")
    print(f"usage: {report.usage.model_dump()}  tool calls: {report.stats.tool_calls_attempted}")
    return 0 if report.response.error is None else 1


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Optional live provider example (billable).")
    parser.add_argument("prompt", nargs="?", default="What is 12.5 times 4? Use the calculator.")
    parser.add_argument("--live", action="store_true", help="confirm a real, billable request")
    args = parser.parse_args(argv)
    if not args.live:
        print(
            "Refusing to run: this example sends a real, billable request. Pass --live to confirm."
        )
        return 2
    try:
        return asyncio.run(run(args.prompt))
    except AgentEngineeringError as exc:
        print(f"configuration error: {exc.message}")
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
