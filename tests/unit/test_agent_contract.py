from ai_agent_engineering.agents import Agent
from ai_agent_engineering.domain import AgentRequest, AgentResponse, ExecutionStatus, Message


class EchoAgent:
    async def run(self, request: AgentRequest) -> AgentResponse:
        return AgentResponse(
            request_id=request.context.request_id,
            status=ExecutionStatus.SUCCEEDED,
            message=Message.assistant(request.messages[-1].content),
        )


class NotAnAgent:
    pass


async def test_conforming_object_satisfies_contract() -> None:
    agent = EchoAgent()
    assert isinstance(agent, Agent)
    request = AgentRequest(messages=(Message.user("hi"),))
    response = await agent.run(request)
    assert response.request_id == request.context.request_id
    assert response.message is not None
    assert response.message.content == "hi"


def test_non_conforming_object_is_rejected() -> None:
    assert not isinstance(NotAnAgent(), Agent)
