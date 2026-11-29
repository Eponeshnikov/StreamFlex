"""The browser listener never serves Agent API routes."""

import asyncio

import pytest
from starlette.responses import PlainTextResponse
from starlette.types import Message, Receive, Scope, Send

from streamflex_server import LOOPBACK, restrict_agent_api


@pytest.mark.parametrize(
    "base_url, path, address, status",
    [
        ("", "/_stcore/agent/openapi.json", LOOPBACK, 200),
        ("", "/_stcore/agent/mcp", "192.168.11.167", 403),
        ("", "/_stcore/agent/interact", None, 403),
        ("/lab/", "/lab/_stcore/agent/interact", "192.168.11.167", 403),
        ("/lab/", "/lab/_stcore/health", "192.168.11.167", 200),
        ("", "/cir_comparison", "192.168.11.167", 200),
    ],
)
def test_agent_routes_follow_the_listener(base_url, path, address, status):
    async def app(scope: Scope, receive: Receive, send: Send):
        await PlainTextResponse("ok")(scope, receive, send)

    async def receive() -> Message:
        return {"type": "http.request"}

    messages: list[Message] = []

    async def send(message: Message) -> None:
        messages.append(message)

    scope: Scope = {
        "type": "http",
        "path": path,
        "server": (address, 8501) if address is not None else None,
        "headers": [(b"host", b"127.0.0.1:8501")],
    }
    async def invoke():
        await restrict_agent_api(app, base_url)(scope, receive, send)

    asyncio.run(invoke())
    assert messages[0]["status"] == status
