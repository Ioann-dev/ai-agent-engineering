"""Starts the real API on 127.0.0.1 and talks to it over HTTP, fully offline.

Uses the simulated demo agents (no LLM, no credentials). The bearer token is
generated for this run only and never printed. Needs the API extra:

    uv sync --extra api
    uv run python examples/api_demo.py

To serve it yourself instead (token from your environment):

    AGENT_API_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')" \\
        uv run python -m ai_agent_engineering.api
"""

import asyncio
import secrets

import httpx2
import uvicorn
from pydantic import SecretStr

from ai_agent_engineering.api.app import create_app
from ai_agent_engineering.api.settings import ApiSettings


async def wait_for(
    client: httpx2.AsyncClient, task_id: str, headers: dict[str, str]
) -> dict[str, object]:
    async with asyncio.timeout(10):
        while True:
            body: dict[str, object] = (
                await client.get(f"/api/v1/tasks/{task_id}", headers=headers)
            ).json()
            if body["status"] in {"succeeded", "failed", "cancelled"}:
                return body
            await asyncio.sleep(0.02)


async def main() -> None:
    token = secrets.token_urlsafe(32)
    settings = ApiSettings(_env_file=None, token=SecretStr(token), docs_enabled=True)
    server = uvicorn.Server(
        uvicorn.Config(
            create_app(settings), host=settings.host, port=0, log_config=None, access_log=False
        )
    )
    serving = asyncio.create_task(server.serve())
    while not server.started:  # noqa: ASYNC110 - uvicorn only exposes a polled flag
        await asyncio.sleep(0.02)
    port = server.servers[0].sockets[0].getsockname()[1]
    print(
        f"Serving on http://127.0.0.1:{port} (localhost only; simulated agents; token not shown)\n"
    )
    headers = {"Authorization": f"Bearer {token}"}
    try:
        async with httpx2.AsyncClient(base_url=f"http://127.0.0.1:{port}") as client:
            print("health:", (await client.get("/health")).json())
            denied = await client.get("/api/v1/agents")
            print(f"no token  -> {denied.status_code} {denied.json()['error']['code']}")
            agents = (await client.get("/api/v1/agents", headers=headers)).json()["agents"]
            print("agents:", [a["id"] for a in agents])

            session = (await client.post("/api/v1/sessions", headers=headers)).json()
            print(
                "created session:", session["session_id"][:8] + "...", "version", session["version"]
            )
            accepted = await client.post(
                "/api/v1/agents/research/run",
                headers=headers,
                json={"input": "What is idempotency?", "session_id": session["session_id"]},
            )
            print("submit ->", accepted.status_code, accepted.headers["location"][:24] + "...")
            task = await wait_for(client, accepted.json()["task_id"], headers)
            result = task["result"]
            print("task:", task["status"], "|", result["output"])  # type: ignore[index]
            info = (
                await client.get(f"/api/v1/sessions/{session['session_id']}", headers=headers)
            ).json()
            print(
                "session now has",
                info["message_count"],
                "messages (history itself is never returned)",
            )

            run = await client.post(
                "/api/v1/workflows/parallel-survey/run",
                headers=headers,
                json={"input": "retry design notes"},
            )
            workflow_task = await wait_for(client, run.json()["task_id"], headers)
            outcome = workflow_task["result"]
            print("workflow:", workflow_task["status"], "|", outcome["output"])  # type: ignore[index]
            print("  peak parallelism:", outcome["stats"]["peak_parallelism"])  # type: ignore[index]

            schema = (await client.get("/openapi.json")).json()
            print(
                f"OpenAPI: {len(schema['paths'])} paths at /openapi.json, interactive docs at /docs"
            )
            await client.delete(f"/api/v1/sessions/{session['session_id']}", headers=headers)
    finally:
        server.should_exit = True
        await serving
    print("\nserver stopped cleanly")


if __name__ == "__main__":
    asyncio.run(main())
