"""Offline demonstration environment: three agents, three workflows, a simulated model."""

from dataclasses import dataclass

from ai_agent_engineering.agents import AgentExecutor, AgentRegistry
from ai_agent_engineering.demo.agents import ANALYSIS, DEMO_AGENTS, RESEARCH, REVIEW
from ai_agent_engineering.demo.provider import MIN_WORDS, RoleBasedDemoProvider, demo_provider_for
from ai_agent_engineering.demo.workflows import DEMO_WORKFLOWS, PARALLEL, ROUTED, SEQUENTIAL
from ai_agent_engineering.tools import ToolRegistry
from ai_agent_engineering.tools.builtin import register_builtin_tools
from ai_agent_engineering.workflow import WorkflowEngine, WorkflowRegistry


@dataclass(frozen=True, slots=True)
class DemoEnvironment:
    tools: ToolRegistry
    agents: AgentRegistry
    workflows: WorkflowRegistry
    executor: AgentExecutor
    engine: WorkflowEngine


def build_demo_environment() -> DemoEnvironment:
    """Registries and executor wired to the simulated provider. No network, no credentials."""
    tools = ToolRegistry()
    register_builtin_tools(tools)
    agents = AgentRegistry(tools)
    for definition in DEMO_AGENTS:
        agents.register(definition)
    agents.freeze()
    workflows = WorkflowRegistry(agents)
    for workflow in DEMO_WORKFLOWS:
        workflows.register(workflow)
    workflows.freeze()
    executor = AgentExecutor(agents, lambda definition: demo_provider_for(definition.provider))
    return DemoEnvironment(tools, agents, workflows, executor, WorkflowEngine(executor))


__all__ = [
    "ANALYSIS",
    "DEMO_AGENTS",
    "DEMO_WORKFLOWS",
    "MIN_WORDS",
    "PARALLEL",
    "RESEARCH",
    "REVIEW",
    "ROUTED",
    "SEQUENTIAL",
    "DemoEnvironment",
    "RoleBasedDemoProvider",
    "build_demo_environment",
    "demo_provider_for",
]
