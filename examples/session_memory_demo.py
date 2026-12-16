"""Offline demonstration of sessions, context trimming, provider selection and token budgets.

IMPORTANT: all model answers are SIMULATED by deterministic fake providers. No
language model, network access or API key is involved. Run with:

    uv run python examples/session_memory_demo.py
"""

import asyncio

from ai_agent_engineering.config import Settings
from ai_agent_engineering.context import ContextManager
from ai_agent_engineering.domain import (
    AgentRequest,
    ExecutionContext,
    ExecutionLimits,
    Message,
    TokenUsage,
)
from ai_agent_engineering.infrastructure import (
    FakeLLMProvider,
    create_provider,
    text_response,
    tool_call_response,
)
from ai_agent_engineering.memory import ConversationRunner, ConversationTurn, InMemorySessionStore
from ai_agent_engineering.runtime import AgentRuntime
from ai_agent_engineering.tools import ToolRegistry
from ai_agent_engineering.tools.builtin import register_builtin_tools

SYSTEM_PROMPT = "You are a demo assistant."  # trusted text; never mixed with user data


def _registry() -> ToolRegistry:
    registry = ToolRegistry()
    register_builtin_tools(registry)
    return registry


def _roles(messages: tuple[Message, ...]) -> str:
    return " ".join(m.role.value[0].upper() for m in messages)


def _answer(turn: ConversationTurn) -> str:
    message = turn.report.response.message
    return message.content if message is not None else f"<no answer: {turn.report.status.value}>"


async def provider_selection() -> None:
    print("1. Provider selection")
    settings = Settings(_env_file=None)  # defaults: provider='fake', no credentials needed
    provider = create_provider(settings)
    print(f"  AGENT_LLM_PROVIDER={settings.llm_provider!r} -> {type(provider).__name__}")
    print("  (openai/anthropic must be selected explicitly and configured; there is no fallback)")


async def multi_turn_and_isolation() -> None:
    print("2. Multi-turn conversation and session isolation")
    store = InMemorySessionStore(max_sessions=10, ttl_seconds=600)
    runner = ConversationRunner(
        AgentRuntime(create_provider(Settings(_env_file=None)), _registry()),
        store,
        system_prompt=SYSTEM_PROMPT,
    )
    alice = (await store.create("alice")).session_id
    bob = (await store.create("bob")).session_id
    for text in ("My favourite number is 7.", "Do you remember me?"):
        turn = await runner.send(alice, text)
        print(f"  alice> {text}")
        print(f"  agent> {_answer(turn)}  (session v{turn.session.version})")
    turn = await runner.send(bob, "Hello, I am Bob.")
    print(f"  bob  > Hello, I am Bob.\n  agent> {_answer(turn)}")
    alice_state, bob_state = await store.get(alice), await store.get(bob)
    print(f"  stored messages: alice={len(alice_state.messages)} bob={len(bob_state.messages)}")
    await store.delete(bob)
    print(f"  after deleting bob: sessions in store = {await store.count()}")


async def context_trimming() -> None:
    print("3. Context trimming keeps tool-call/result groups intact")
    provider = FakeLLMProvider(
        [
            tool_call_response("c1", "calculator", {"operation": "add", "left": "2", "right": "3"}),
            text_response("2 + 3 = 5"),
            text_response("second answer"),
            text_response("third answer"),
        ]
    )
    store = InMemorySessionStore()
    runtime = AgentRuntime(provider, _registry(), context_manager=ContextManager(max_messages=7))
    runner = ConversationRunner(runtime, store, system_prompt=SYSTEM_PROMPT)
    await store.create("s")
    print("  roles: S=system U=user A=assistant T=tool result; limit = 7 messages per request")
    for text in ("what is 2+3?", "second question", "third question"):
        await runner.send("s", text)
        sent = provider.requests[-1].messages
        print(f"  after {text!r:18}: last request had {len(sent)} messages [{_roles(sent)}]")
    stored = await store.get("s")
    print(f"  stored in the session: {len(stored.messages)} messages [{_roles(stored.messages)}]")
    print(
        "  the first turn (U A T A) was dropped as one unit; a call is never split from its result"
    )


async def token_budget() -> None:
    print("4. Token budget exhaustion")
    expensive = text_response("an answer").model_copy(
        update={"usage": TokenUsage(prompt_tokens=300, completion_tokens=1500)}
    )
    runtime = AgentRuntime(FakeLLMProvider([expensive]), ToolRegistry())
    request = AgentRequest(
        messages=(Message.user("Summarize everything."),),
        context=ExecutionContext(limits=ExecutionLimits(max_total_tokens=1000)),
    )
    report = await runtime.execute(request)
    print(f"  budget=1000 tokens; the (simulated) provider reported {report.usage.total_tokens}")
    print(f"  status: {report.status.value} ({report.termination_reason.value})")
    print(f"  answer returned to caller: {report.response.message is not None}")
    print(f"  tools invoked from that response: {report.stats.tool_calls_attempted}")
    refused = await AgentRuntime(FakeLLMProvider([expensive]), _registry()).execute(
        request.model_copy(update={"messages": (Message.user("Summarize everything."),)})
    )
    print(
        "  with 4 tools registered their definitions alone are estimated above the budget, so the"
        "\n  request is refused before any provider call: "
        f"provider_requests={refused.stats.provider_requests}"
    )


async def main() -> None:
    print("SIMULATED responses: deterministic fake providers, not real LLM inference.\n")
    for section in (provider_selection, multi_turn_and_isolation, context_trimming, token_budget):
        await section()
        print()


if __name__ == "__main__":
    asyncio.run(main())
