"""Serve one Streamlit runtime on loopback and the selected LAN address."""

import argparse
import re
import socket
from contextlib import ExitStack
from ipaddress import IPv4Address
from pathlib import Path

import streamlit as st
import uvicorn
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from project_paths import data_path_candidates

LOOPBACK = "127.0.0.1"


def restrict_agent_api(app: ASGIApp, base_url: str) -> ASGIApp:
    prefix = "/" + "/".join(
        part for part in (base_url.strip("/"), "_stcore/agent") if part
    )

    async def routed(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            path = scope["path"]
            if path == prefix or path.startswith(prefix + "/"):
                bound = scope.get("server")
                if bound is None or bound[0] != LOOPBACK:
                    await PlainTextResponse(
                        "Agent API is available on loopback.", status_code=403
                    )(scope, receive, send)
                    return
        await app(scope, receive, send)

    return routed


def serve(lan_address: IPv4Address) -> None:
    from utils.workers import sweep_orphaned_process_dirs

    sweep_orphaned_process_dirs(
        data_path_candidates("output_data/first_component"),
        re.compile(r".+\.pkl\.store\.tmp(?P<pid>[1-9][0-9]*)"),
    )
    port = int(st.get_option("server.port"))
    script = Path(__file__).resolve().with_name("app.py")
    app = restrict_agent_api(st.App(script), st.get_option("server.baseUrlPath"))
    config = uvicorn.Config(
        app,
        proxy_headers=False,
        ssl_certfile=st.get_option("server.sslCertFile"),
        ssl_keyfile=st.get_option("server.sslKeyFile"),
    )
    with ExitStack() as stack:
        listeners = []
        for address in dict.fromkeys((LOOPBACK, str(lan_address))):
            listener = stack.enter_context(socket.socket())
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind((address, port))
            listeners.append(listener)
        uvicorn.Server(config).run(sockets=listeners)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lan_address", type=IPv4Address)
    args = parser.parse_args()
    if args.lan_address.is_unspecified:
        parser.error("Select a single LAN address")
    serve(args.lan_address)
