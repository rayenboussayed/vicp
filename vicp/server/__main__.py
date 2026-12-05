"""Command line: ``vicp serve`` (dashboard + MCP over HTTP), ``vicp stdio`` (MCP over stdio), ``vicp token``."""

from __future__ import annotations

import argparse
import asyncio
import os
import secrets
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from ..core.config import Settings

if TYPE_CHECKING:
    from ..core.service import Service


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="vicp", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve", help="dashboard and MCP over streamable HTTP")
    serve.add_argument("--host")
    serve.add_argument("--port", type=int)
    sub.add_parser("stdio", help="MCP over stdio, for clients that launch the server themselves")
    sub.add_parser("token", help="print a random token to use as VICP_TOKEN")
    args = parser.parse_args(argv)

    if args.command == "token":
        print(secrets.token_urlsafe(32))
        return
    overrides = {k: v for k, v in (("host", getattr(args, "host", None)), ("port", getattr(args, "port", None))) if v}
    settings = Settings(**overrides)

    log_file_raw = os.environ.get("VICP_LOG_FILE", "").strip()
    if log_file_raw:  # opt-in file logging; lazily imported so `--token` stays light
        from ..core.log import default_level, setup_logging

        lvl = default_level()
        setup_logging(Path(log_file_raw).expanduser(), lvl, lvl)

    from ..core.service import Service  # heavy imports only for commands that need them

    svc = Service(settings)
    if args.command == "serve":
        import uvicorn

        from .web.app import create_app

        if settings.token is None and settings.host not in ("127.0.0.1", "localhost", "::1"):
            print("refusing to listen on a public address without VICP_TOKEN", file=sys.stderr)
            raise SystemExit(2)
        uvicorn.run(create_app(svc), host=settings.host, port=settings.port, log_level="info")
        return
    asyncio.run(_stdio(svc))


async def _stdio(svc: Service) -> None:
    from .mcp_server import build_server

    await svc.start()
    try:
        await build_server(svc).run_stdio_async()
    finally:
        await svc.stop()


if __name__ == "__main__":
    main()
