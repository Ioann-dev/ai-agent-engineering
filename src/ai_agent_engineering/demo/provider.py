"""A stateless, rule-based *simulated* model for the demonstration agents.

This is NOT an LLM. It follows fixed rules to pick a tool call from what its
request contains, then writes a templated answer from the tool results. Because
it keeps no state it can serve parallel agents safely. It only ever calls tools
that were actually offered in the request, which is what lets the tests show
that an agent cannot use tools outside its own permission set.
"""

import json
import re
from typing import Any

from ai_agent_engineering.domain import Message, MessageRole, TokenUsage
from ai_agent_engineering.infrastructure import text_response, tool_call_response
from ai_agent_engineering.llm import LLMRequest, LLMResponse
from ai_agent_engineering.tools.builtin.reference_lookup import GLOSSARY

MIN_WORDS = 30
"""The review agent's quality gate: minimum words of analyzed material."""

_BLOCK = re.compile(r"<untrusted-data[^>]*>\n(.*?)\n</untrusted-data>", re.DOTALL)


def _tool_outputs(messages: tuple[Message, ...]) -> list[dict[str, Any]]:
    last_user = max(i for i, m in enumerate(messages) if m.role is MessageRole.USER)
    outputs: list[dict[str, Any]] = []
    for message in messages[last_user + 1 :]:
        if message.role is MessageRole.TOOL:
            outputs.append(json.loads(message.content))
    return outputs


def _user_text(messages: tuple[Message, ...]) -> str:
    return next(m.content for m in reversed(messages) if m.role is MessageRole.USER)


def _with_usage(response: LLMResponse, request: LLMRequest, text: str) -> LLMResponse:
    prompt = sum(len(m.content.split()) for m in request.messages)
    usage = TokenUsage(prompt_tokens=prompt, completion_tokens=max(1, len(text.split())))
    return response.model_copy(update={"usage": usage})


class RoleBasedDemoProvider:
    """Simulated provider for the roles ``research``, ``analysis`` and ``review``."""

    def __init__(self, role: str) -> None:
        if role not in {"research", "analysis", "review"}:
            raise ValueError(f"unknown demo role: {role}")
        self._role = role

    async def complete(self, request: LLMRequest) -> LLMResponse:
        offered = {tool.name for tool in request.tools}
        outputs = _tool_outputs(request.messages)
        user = _user_text(request.messages)
        handler = {
            "research": self._research,
            "analysis": self._analysis,
            "review": self._review,
        }[self._role]
        response = handler(user, outputs, offered)
        return _with_usage(response, request, response.message.content or "tool call")

    @staticmethod
    def _research(user: str, outputs: list[dict[str, Any]], offered: set[str]) -> LLMResponse:
        if not outputs:
            if "reference_lookup" not in offered:
                return text_response("RESEARCH unavailable: no lookup tool is permitted")
            lowered = user.lower()
            term = next(
                (t for t in GLOSSARY if t in lowered or t.replace("_", " ") in lowered),
                "idempotency",
            )
            return tool_call_response("call_1", "reference_lookup", {"term": term})
        result = outputs[0].get("output")
        if not isinstance(result, dict):
            return text_response("RESEARCH failed: the lookup returned no result")
        return text_response(f"RESEARCH term={result['term']}: {result['definition']}")

    @staticmethod
    def _analysis(user: str, outputs: list[dict[str, Any]], offered: set[str]) -> LLMResponse:
        if not outputs:
            if "text_stats" not in offered:
                return text_response("ANALYSIS unavailable: no analysis tool is permitted")
            material = "\n".join(_BLOCK.findall(user))[:2000] or user[:2000]
            return tool_call_response("call_1", "text_stats", {"text": material})
        stats = outputs[0].get("output")
        if not isinstance(stats, dict):
            return text_response("ANALYSIS failed: no statistics were produced")
        words, characters, unique = stats["words"], stats["characters"], stats["unique_words"]
        if len(outputs) == 1 and "calculator" in offered and words:
            return tool_call_response(
                "call_2",
                "calculator",
                {"operation": "divide", "left": str(characters), "right": str(words)},
            )
        average = outputs[1].get("output", {}).get("result", "n/a") if len(outputs) > 1 else "n/a"
        return text_response(f"ANALYSIS words={words} unique={unique} avg_word_length={average}")

    @staticmethod
    def _review(user: str, outputs: list[dict[str, Any]], offered: set[str]) -> LLMResponse:
        match = re.search(r"words=(\d+)", user)
        if match is None:
            return text_response("REJECTED reason=no_structured_analysis")
        words = int(match.group(1))
        if not outputs:
            if "calculator" not in offered:
                return text_response("REJECTED reason=no_calculator_permitted")
            return tool_call_response(
                "call_1",
                "calculator",
                {"operation": "subtract", "left": str(words), "right": str(MIN_WORDS)},
            )
        difference = str(outputs[0].get("output", {}).get("result", "-1"))
        verdict = "REJECTED" if difference.startswith("-") else "APPROVED"
        return text_response(f"{verdict} words={words} minimum={MIN_WORDS}")


def demo_provider_for(provider_key: str) -> RoleBasedDemoProvider:
    """Map a definition's provider key (``demo-<role>``) to a simulated provider."""
    return RoleBasedDemoProvider(provider_key.removeprefix("demo-"))
