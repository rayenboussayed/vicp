"""Command line: ``vidmcp serve`` (dashboard + MCP over HTTP), ``vidmcp stdio`` (MCP over stdio), ``vidmcp token``."""

from __future__ import annotations

import argparse
import asyncio
import secrets
import sys
from typing import TYPE_CHECKING

from .config import Settings

if TYPE_CHECKING:
    from .service import Service


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="vidmcp", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve", help="dashboard and MCP over streamable HTTP")
    serve.add_argument("--host")
    serve.add_argument("--port", type=int)
    sub.add_parser("stdio", help="MCP over stdio, for clients that launch the server themselves")
    sub.add_parser("token", help="print a random token to use as VIDMCP_TOKEN")
    args = parser.parse_args(argv)

    if args.command == "token":
        print(secrets.token_urlsafe(32))
        return
    overrides = {k: v for k, v in (("host", getattr(args, "host", None)), ("port", getattr(args, "port", None))) if v}
    settings = Settings(**overrides)

    from .service import Service  # heavy imports only for commands that need them

    svc = Service(settings)
    if args.command == "serve":
        import uvicorn

        from .web.app import create_app

        if settings.token is None and settings.host not in ("127.0.0.1", "localhost", "::1"):
            print("refusing to listen on a public address without VIDMCP_TOKEN", file=sys.stderr)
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
