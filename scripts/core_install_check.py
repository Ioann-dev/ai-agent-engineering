"""Run inside a virtual environment that has ONLY the built wheel (no extras, no dev tools).

Proves the core package works without optional dependencies: imports, an offline multi-agent
workflow, the evaluation suite, and clear failures for optional features.
"""

import asyncio
import importlib.util
import sys

OPTIONAL = ("fastapi", "uvicorn", "openai", "anthropic", "httpx2", "pytest")


def main() -> int:
    present = [name for name in OPTIONAL if importlib.util.find_spec(name) is not None]
    if present:
        print(f"environment is not a core-only install; found: {present}")
        return 2
    from ai_agent_engineering.config import Settings
    from ai_agent_engineering.demo import SEQUENTIAL, build_demo_environment
    from ai_agent_engineering.evaluation import EvaluationRunner, default_dataset
    from ai_agent_engineering.exceptions import ConfigurationError
    from ai_agent_engineering.infrastructure import create_provider
    from ai_agent_engineering.workflow import WorkflowInput

    async def run() -> tuple[str, bool, int]:
        environment = build_demo_environment()
        result = await environment.engine.run(
            SEQUENTIAL, WorkflowInput(input="core install check " * 8)
        )
        report = await EvaluationRunner().run(default_dataset())
        return result.status.value, report.accepted, report.cases_total

    status, accepted, cases = asyncio.run(run())
    print(f"core workflow: {status}; offline evaluation: accepted={accepted} ({cases} cases)")
    messages = []
    for provider in ("openai", "anthropic"):
        settings = Settings(_env_file=None, llm_provider=provider)
        try:
            create_provider(settings)
        except ConfigurationError as error:
            messages.append(error.message)
    print("optional providers fail with actionable errors:", len(messages) == 2)
    try:
        import ai_agent_engineering.api.app  # noqa: F401
    except ImportError:
        print("api app needs the optional extra: confirmed")
    else:
        return 3
    return 0 if status == "succeeded" and accepted and len(messages) == 2 else 1


if __name__ == "__main__":
    sys.exit(main())
