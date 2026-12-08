"""Command line: ``vicp serve`` (dashboard + MCP over HTTP), ``vicp stdio`` (MCP over stdio).

Also ``vicp token`` to print a random token, ``vicp new`` to scaffold a project,
``vicp projects`` to list them and ``vicp inspect`` for fframes-style frame
inspection (``strip``, ``frame``, ``onion``, ``audio``, ``svg``, ``info``).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import secrets
import sys
import tempfile
from dataclasses import asdict
from datetime import UTC, datetime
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
    new = sub.add_parser("new", help="scaffold a ready-to-run video project")
    new.add_argument("directory", help="project directory to create")
    new.add_argument(
        "--pipeline", default="talking_head", help="pipeline manifest to start from (default: talking_head)"
    )
    new.add_argument("--force", action="store_true", help="write into a non-empty directory")
    projects = sub.add_parser("projects", help="list projects under a root (default: current directory)")
    projects.add_argument("root", nargs="?", default=".", help="directory to scan (default: current directory)")
    inspect = sub.add_parser("inspect", help="inspect frames of a video: strip, frame, onion, audio, svg, info")
    inspect_sub = inspect.add_subparsers(dest="inspect_command", required=True)
    strip = inspect_sub.add_parser("strip", help="contact sheet of evenly spaced frames")
    strip.add_argument("source", metavar="video", help="video file")
    strip.add_argument("--out", required=True, metavar="png", help="contact sheet to write")
    strip.add_argument("-n", type=int, default=12, help="number of frames (default 12)")
    strip.add_argument("--cols", type=int, default=4, help="grid columns (default 4)")
    frame = inspect_sub.add_parser("frame", help="extract the single frame at a time")
    frame.add_argument("source", metavar="video", help="video file")
    frame.add_argument("at_s", type=float, metavar="at_s", help="time in seconds")
    frame.add_argument("--out", required=True, metavar="png", help="frame to write")
    onion = inspect_sub.add_parser("onion", help="blend the frames around a time into an onion skin")
    onion.add_argument("source", metavar="video", help="video file")
    onion.add_argument("center_s", type=float, metavar="center_s", help="centre time in seconds")
    onion.add_argument("--out", required=True, metavar="png", help="onion skin to write")
    onion.add_argument("-n", type=int, default=5, help="number of frames (default 5)")
    audio = inspect_sub.add_parser("audio", help="print integrated LUFS, true peak and LRA as JSON")
    audio.add_argument("source", metavar="video", help="video file")
    svg = inspect_sub.add_parser("svg", help="embed an image in a self-contained SVG")
    svg.add_argument("source", metavar="image", help="image file")
    svg.add_argument("--out", required=True, metavar="svg", help="SVG to write")
    info = inspect_sub.add_parser("info", help="print probed geometry and timing as JSON")
    info.add_argument("source", metavar="video", help="video file")
    args = parser.parse_args(argv)

    if args.command == "token":
        print(secrets.token_urlsafe(32))
        return
    if args.command in ("new", "projects"):
        code = _new(args) if args.command == "new" else _projects(args)
        if code:
            raise SystemExit(code)
        return
    if args.command == "inspect":
        code = _inspect(args)
        if code:
            raise SystemExit(code)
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


def _new(args: argparse.Namespace) -> int:
    """Scaffold a project, print its files, and return 0 (2 with a one-line error on stderr)."""
    from ..core.project_scaffold import ScaffoldError, create_project

    try:
        project = create_project(args.directory, pipeline=args.pipeline, force=args.force)
    except ScaffoldError as exc:
        print(f"vicp new: {exc}", file=sys.stderr)
        return 2
    print(f"created {project.name} in {project.path} (pipeline {project.pipeline}, {project.width}x{project.height})")
    for path in project.files:
        print(f"  {path.relative_to(project.path)}")
    return 0


def _projects(args: argparse.Namespace) -> int:
    """Print projects under a root with status and updated time, and return 0 (2 on a bad root)."""
    from ..core.project_scaffold import list_projects

    root = Path(args.root).expanduser()
    if not root.is_dir():
        print(f"vicp projects: not a directory: {root}", file=sys.stderr)
        return 2
    rows = list_projects(root)
    if not rows:
        print(f"no projects under {root}")
        return 0
    print(f"{'NAME':<32} {'STATUS':<12} {'UPDATED':<19} FILES")
    for row in rows:
        updated = datetime.fromtimestamp(float(row["updated_at"]), tz=UTC).strftime("%Y-%m-%d %H:%M:%S")
        print(f"{row['project']!s:<32} {row['status']!s:<12} {updated:<19} {row['files']}")
    return 0


def _inspect(args: argparse.Namespace) -> int:
    """Run one ``vicp inspect`` subcommand, print its result and return the exit code.

    ``strip``, ``frame`` and ``onion`` print the file they wrote; ``audio`` and
    ``info`` print JSON. Exit code 2 (a one-line error on stderr, never a
    traceback) when the input file is missing or ffmpeg/ffprobe cannot read it.
    """
    from ..core import frame_inspect

    source = Path(args.source)
    if not source.is_file():
        print(f"vicp inspect: file not found: {args.source}", file=sys.stderr)
        return 2
    try:
        if args.inspect_command == "strip":
            frame_inspect.contact_sheet(str(source), args.out, n=args.n, cols=args.cols)
        elif args.inspect_command == "frame":
            frame_inspect.extract_frame(str(source), args.at_s, args.out)
        elif args.inspect_command == "onion":
            _onion(str(source), args.center_s, args.out, args.n)
        elif args.inspect_command == "audio":
            print(json.dumps(frame_inspect.audio_analyze(str(source)), indent=2))
            return 0
        elif args.inspect_command == "svg":
            _svg_embed(str(source), args.out)
            return 0
        else:  # info; the subparser guarantees one of the six commands
            print(json.dumps(asdict(frame_inspect.probe(str(source))), indent=2))
            return 0
    except (RuntimeError, ValueError, OSError) as exc:  # ffmpeg/ffprobe missing or unreadable input
        print(f"vicp inspect: {exc}", file=sys.stderr)
        return 2
    print(args.out)
    return 0


def _onion(video: str, center_s: float, out: str, n: int) -> None:
    """Write the blended onion skin of ``n`` frames around ``center_s`` of ``video`` to ``out``."""
    from ..core import frame_inspect

    times = frame_inspect.onion_times(center_s, frame_inspect.probe(video).duration_s, n)
    if not times:
        raise RuntimeError(f"nothing to sample in {video!r}: duration is zero")
    with tempfile.TemporaryDirectory(prefix="vicp-onion-") as tmp:
        frames = [
            frame_inspect.extract_frame(video, at_s, str(Path(tmp) / f"frame_{i:03d}.png"))
            for i, at_s in enumerate(times)
        ]
        blended = frame_inspect.onion_blend(frames)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    blended.save(out)


def _svg_embed(image_path: str, out: str) -> None:
    """Write ``image_path`` as a self-contained SVG (the image embedded as a data URI) to ``out``."""
    from PIL import Image

    from ..core import frame_inspect, svg_scene

    with Image.open(image_path) as image:
        markup = svg_scene.render(frame_inspect.frame_to_svg(image))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(markup, encoding="utf-8")


async def _stdio(svc: Service) -> None:
    from .mcp_server import build_server

    await svc.start()
    try:
        await build_server(svc).run_stdio_async()
    finally:
        await svc.stop()


if __name__ == "__main__":
    main()
