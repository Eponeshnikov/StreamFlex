"""Serve one Streamlit runtime on loopback and the selected LAN address."""

import logging
import re
import socket
from contextlib import ExitStack
from ipaddress import IPv4Address
from pathlib import Path

import click
import streamlit as st
import uvicorn
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send
from streamlit.runtime.pages_manager import PagesManager
from streamlit.web.bootstrap import load_config_options
from streamlit.web.cli import configurator_options

from project_paths import APP_LOCAL_DIR, data_path_candidates

LOOPBACK = "127.0.0.1"


def _raise_file_descriptor_limit() -> None:
    """Leave room for mapped trajectory arrays, sockets and solver pipes."""
    try:
        import resource
    except ImportError:  # Unix resource limits are absent on Windows.
        return

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = 16_384 if hard == resource.RLIM_INFINITY else min(16_384, hard)
    if soft != resource.RLIM_INFINITY and soft < target:
        resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))


class _StreamFlexServer(uvicorn.Server):
    def __init__(self, config: uvicorn.Config, base_url: str) -> None:
        super().__init__(config)
        self.base_url = base_url.strip("/")

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        await super().startup(sockets=sockets)
        if not self.started or not sockets:
            return

        scheme = "https" if self.config.is_ssl else "http"
        suffix = f"/{self.base_url}" if self.base_url else ""
        for listener in sockets:
            address, port = listener.getsockname()
            label = "Local URL" if address == LOOPBACK else "Network URL"
            print(f"  {label}: {scheme}://{address}:{port}{suffix}", flush=True)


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

    # Watchdog logs each overflow both globally and for every recursive watch.
    for name in ("watchdog.observers.inotify", "watchdog.observers.inotify_c"):
        logging.getLogger(name).addFilter(
            lambda record: not (
                record.levelno == logging.WARNING
                and record.getMessage().startswith("Inotify queue overflowed; ")
            )
        )

    sweep_orphaned_process_dirs(
        data_path_candidates("output_data/first_component"),
        re.compile(r".+\.pkl\.store\.tmp(?P<pid>[1-9][0-9]*)"),
    )
    port = int(st.get_option("server.port"))
    base_url = st.get_option("server.baseUrlPath")
    script = Path(__file__).resolve().with_name("app.py")
    # A cold deep link must run app.py before any page in the registry.
    PagesManager.uses_pages_directory = False
    app = restrict_agent_api(st.App(script), base_url)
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
        _StreamFlexServer(config, base_url).run(sockets=listeners)


@click.command(help=__doc__)
@click.argument("lan_address", type=IPv4Address, required=False)
@configurator_options
def main(lan_address: IPv4Address | None, **flag_options: object) -> None:
    load_config_options(flag_options)
    if lan_address is None:
        configured = st.get_option("server.address")
        host_address = APP_LOCAL_DIR / "host/lan_address"
        if not configured and host_address.is_file():
            configured = host_address.read_text(encoding="utf-8").strip()
        try:
            lan_address = IPv4Address(configured or LOOPBACK)
        except ValueError as error:
            raise click.BadParameter(
                "Select a single LAN IPv4 address", param_hint="server.address"
            ) from error
    if lan_address.is_unspecified:
        raise click.BadParameter("Select a single LAN address", param_hint="lan_address")
    _raise_file_descriptor_limit()
    serve(lan_address)


if __name__ == "__main__":
    main()
