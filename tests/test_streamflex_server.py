"""The browser listener never serves Agent API routes."""

import asyncio
import socket
from ipaddress import IPv4Address
from unittest.mock import Mock

import pytest
import uvicorn
from click.testing import CliRunner
from starlette.responses import PlainTextResponse
from starlette.types import Message, Receive, Scope, Send

import streamflex_server
from streamflex_server import LOOPBACK, _StreamFlexServer, restrict_agent_api


@pytest.mark.parametrize("configured", [None, "127.0.0.2"])
def test_launcher_keeps_streamlit_environment_options(tmp_path, monkeypatch, configured):
    load_options = Mock()
    serve = Mock()
    monkeypatch.setattr(streamflex_server, "load_config_options", load_options)
    monkeypatch.setattr(streamflex_server, "serve", serve)
    monkeypatch.setattr(streamflex_server, "APP_LOCAL_DIR", tmp_path)
    monkeypatch.setattr(streamflex_server.st, "get_option", lambda name: configured)
    result = CliRunner().invoke(
        streamflex_server.main,
        env={"STREAMLIT_SERVER_PORT": "18401", "STREAMLIT_SERVER_BASE_URL_PATH": "lab"},
    )
    assert result.exit_code == 0, result.output
    assert load_options.call_args.args[0]["server_port"] == 18401
    assert load_options.call_args.args[0]["server_baseUrlPath"] == "lab"
    serve.assert_called_once_with(IPv4Address(configured or LOOPBACK))


@pytest.mark.parametrize(
    "started, certfile, base_url, suffix",
    [
        (True, None, "", ""),
        (True, "cert.pem", "/lab/", "/lab"),
        (False, None, "", ""),
    ],
)
def test_startup_reports_bound_urls(
    monkeypatch, capsys, started, certfile, base_url, suffix
):
    async def startup(server, sockets=None):
        assert capsys.readouterr().out == ""
        server.started = started

    monkeypatch.setattr(uvicorn.Server, "startup", startup)
    local = Mock(spec=socket.socket)
    local.getsockname.return_value = (LOOPBACK, 18401)
    network = Mock(spec=socket.socket)
    network.getsockname.return_value = ("192.168.11.167", 18401)

    config = uvicorn.Config(PlainTextResponse("ok"), ssl_certfile=certfile)
    server = _StreamFlexServer(config, base_url)
    asyncio.run(server.startup([local, network]))

    scheme = "https" if certfile else "http"
    assert capsys.readouterr().out.splitlines() == (
        [
            f"  Local URL: {scheme}://127.0.0.1:18401{suffix}",
            f"  Network URL: {scheme}://192.168.11.167:18401{suffix}",
        ]
        if started
        else []
    )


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
