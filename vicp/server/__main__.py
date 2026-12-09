"""Command line: ``vicp serve`` (dashboard + MCP over HTTP), ``vicp stdio`` (MCP over stdio).

Also ``vicp token`` to print a random token, ``vicp new`` to scaffold a project,
``vicp projects`` to list them, ``vicp timeline`` to summarise a saved timeline
and ``vicp inspect`` for fframes-style frame inspection (``strip``, ``frame``,
``onion``, ``audio``, ``svg``, ``info``, ``pops``).

Exit codes: ``0`` on success; ``2`` for a missing file, a missing tool (ffmpeg /
ffprobe), unreadable input or invalid arguments, with one line on stderr instead
of a traceback.

Progress: with ``--json-events`` the long-running commands emit one JSON object
per line on stderr (``start``, ``progress``, ``done`` or ``error``) while their
machine output (``--json``) stays alone on stdout.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import secrets
import sys
import tempfile
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..core.config import Settings, YamlConfig, apply_yaml_config, load_yaml_config

if TYPE_CHECKING:
    from ..core.service import Service


def emit_event(
    event: str,
    command: str,
    progress: float = 0.0,
    message: str = "",
    data: dict[str, Any] | None = None,
) -> None:
    """Write one JSON progress event line to stderr.

    The line is a single object with ``event`` (``start``, ``progress``, ``done`` or
    ``error``), ``command``, ``progress`` clamped to [0, 1], ``message`` and ``data``.
    Sorted keys keep the output deterministic, and stdout is never touched so a
    ``--json`` document stays parseable on its own.
    """
    record: dict[str, Any] = {
        "event": event,
        "command": command,
        "progress": min(max(progress, 0.0), 1.0),
        "message": message,
        "data": data if data is not None else {},
    }
    print(json.dumps(record, sort_keys=True), file=sys.stderr, flush=True)


def _events_option() -> argparse.ArgumentParser:
    """A parent parser adding ``--json-events`` to the CLI and every eventful subcommand.

    The ``SUPPRESS`` default matters: a subparser re-parsing the same namespace must not
    overwrite a flag already given before the subcommand, so the flag works on either side.
    """
    parent = argparse.ArgumentParser(add_help=False)
    parent.add_argument(
        "--json-events",
        action="store_true",
        default=argparse.SUPPRESS,
        help="emit one JSON progress event per line on stderr (stdout keeps its machine output)",
    )
    return parent


def _command_name(args: argparse.Namespace) -> str:
    """The command path for events, e.g. ``serve`` or ``inspect strip``."""
    command = str(getattr(args, "command", ""))
    sub = getattr(args, "inspect_command", None)
    return f"{command} {sub}" if isinstance(sub, str) and sub else command


def _event(
    args: argparse.Namespace,
    event: str,
    progress: float = 0.0,
    message: str = "",
    data: dict[str, Any] | None = None,
) -> None:
    """Emit one event for ``args``' command when ``--json-events`` was given; else do nothing."""
    if bool(getattr(args, "json_events", False)):
        emit_event(event, _command_name(args), progress, message, data)


def _fail(args: argparse.Namespace, message: str) -> None:
    """Report a command error: one JSON error event with ``--json-events``, else one human line."""
    if bool(getattr(args, "json_events", False)):
        _event(args, "error", message=message, data={"exit_code": 2})
    else:
        print(message, file=sys.stderr)


def main(argv: list[str] | None = None) -> None:
    events = _events_option()
    parser = argparse.ArgumentParser(prog="vicp", description=__doc__, parents=[events])
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve", help="dashboard and MCP over streamable HTTP", parents=[events])
    serve.add_argument("--host")
    serve.add_argument("--port", type=_port)
    serve.add_argument(
        "--scale",
        type=_scale,
        metavar="FLOAT",
        help="preview scale in (0, 1]: frames render at this fraction of their width when no width is asked "
        "for (default 1, or VICP_PREVIEW_SCALE)",
    )
    serve.add_argument(
        "--renderer",
        choices=("auto", "skia", "pillow"),
        default="auto",
        help="2D graphics backend for this process (auto keeps VICP_GRAPHICS_BACKEND, Pillow by default)",
    )
    serve.add_argument(
        "--config",
        metavar="PATH",
        help="YAML config file with server, paths, models, llm, budget or checkpoint sections; its values "
        "override the environment defaults and explicit flags override both",
    )
    serve.add_argument("--json", action="store_true", help="print the startup info as one JSON document")
    sub.add_parser("stdio", help="MCP over stdio, for clients that launch the server themselves")
    sub.add_parser("token", help="print a random token to use as VICP_TOKEN")
    new = sub.add_parser("new", help="scaffold a ready-to-run video project", parents=[events])
    new.add_argument("directory", help="project directory to create")
    new.add_argument(
        "--pipeline", default="talking_head", help="pipeline manifest to start from (default: talking_head)"
    )
    new.add_argument("--force", action="store_true", help="write into a non-empty directory")
    projects = sub.add_parser(
        "projects", help="list projects under a root (default: current directory)", parents=[events]
    )
    projects.add_argument("root", nargs="?", default=".", help="directory to scan (default: current directory)")
    timeline = sub.add_parser(
        "timeline", help="summarise a saved timeline JSON: fps, size, duration, scenes", parents=[events]
    )
    timeline.add_argument("timeline", metavar="timeline.json", help="timeline file")
    timeline.add_argument("--json", action="store_true", help="print the summary as JSON")
    inspect = sub.add_parser(
        "inspect",
        help="inspect frames of a video: strip, frame, onion, audio, svg, info, pops",
        epilog="Exit codes: 0 on success; 2 when the file is missing, ffmpeg/ffprobe cannot read it "
        "or an argument is invalid.",
        parents=[events],
    )
    inspect_sub = inspect.add_subparsers(dest="inspect_command", required=True)
    strip = inspect_sub.add_parser("strip", help="contact sheet of evenly spaced frames", parents=[events])
    strip.add_argument("source", metavar="video", help="video file")
    strip.add_argument("--out", required=True, metavar="png", help="contact sheet to write")
    strip.add_argument("-n", type=int, default=12, help="number of frames (default 12)")
    strip.add_argument("--cols", type=int, default=4, help="grid columns (default 4)")
    strip.add_argument(
        "--every",
        type=_every,
        metavar="SECONDS",
        help="one frame every SECONDS from 0 instead of n even frames (still at most n)",
    )
    strip.add_argument("--json", action="store_true", help="print the result as JSON")
    frame = inspect_sub.add_parser("frame", help="extract the single frame at time", parents=[events])
    frame.add_argument("source", metavar="video", help="video file")
    frame.add_argument("at_s", type=float, metavar="at_s", help="time in seconds")
    frame.add_argument("--out", required=True, metavar="png", help="frame to write")
    frame.add_argument(
        "--crop", type=_crop, metavar="X,Y,W,H", help="inspect this rectangle of the frame (pixels, clamped)"
    )
    frame.add_argument("--zoom", type=_zoom, default=1.0, metavar="F", help="centre zoom factor >= 1 after crop")
    frame.add_argument("--ids", action="store_true", help="outline the picture's distinct regions and name them")
    frame.add_argument("--json", action="store_true", help="print the result as JSON")
    onion = inspect_sub.add_parser("onion", help="blend the frames around a time into an onion skin", parents=[events])
    onion.add_argument("source", metavar="video", help="video file")
    onion.add_argument("center_s", type=float, metavar="center_s", help="centre time in seconds")
    onion.add_argument("--out", required=True, metavar="png", help="onion skin to write")
    onion.add_argument("-n", type=int, default=5, help="number of frames (default 5)")
    onion.add_argument("--json", action="store_true", help="print the result as JSON")
    audio = inspect_sub.add_parser("audio", help="print integrated LUFS, true peak and LRA as JSON", parents=[events])
    audio.add_argument("source", metavar="video", help="video file")
    audio.add_argument("--json", action="store_true", help="print JSON (audio is always JSON)")
    svg = inspect_sub.add_parser("svg", help="embed an image in a self-contained SVG", parents=[events])
    svg.add_argument("source", metavar="image", help="image file")
    svg.add_argument("--out", required=True, metavar="svg", help="SVG to write")
    svg.add_argument(
        "--crop", type=_crop, metavar="X,Y,W,H", help="inspect this rectangle of the image (pixels, clamped)"
    )
    svg.add_argument("--zoom", type=_zoom, default=1.0, metavar="F", help="centre zoom factor >= 1 after crop")
    svg.add_argument("--ids", action="store_true", help="outline the picture's distinct regions and name them")
    svg.add_argument("--json", action="store_true", help="print the result as JSON")
    info = inspect_sub.add_parser("info", help="print probed geometry and timing as JSON", parents=[events])
    info.add_argument("source", metavar="video", help="video file")
    info.add_argument(
        "--every",
        type=_every,
        metavar="SECONDS",
        help="also list the frames sampled every SECONDS (at most 1000 entries)",
    )
    info.add_argument("--json", action="store_true", help="print JSON (info is always JSON)")
    pops = inspect_sub.add_parser(
        "pops", help="detect one-frame pops by comparing neighbouring frames (JSON)", parents=[events]
    )
    pops.add_argument("source", metavar="video", help="video file")
    pops.add_argument("--threshold", type=float, default=12.0, help="minimum frame difference of a pop (default 12)")
    pops.add_argument("--width", type=int, default=64, help="analysis width in pixels (default 64)")
    pops.add_argument("--json", action="store_true", help="print JSON (pops is always JSON)")
    args = parser.parse_args(argv)

    if args.command == "token":
        print(secrets.token_urlsafe(32))
        return
    if args.command in ("new", "projects", "timeline"):
        runners = {"new": _new, "projects": _projects, "timeline": _timeline}
        code = runners[args.command](args)
        if code:
            raise SystemExit(code)
        return
    if args.command == "inspect":
        code = _inspect(args)
        if code:
            raise SystemExit(code)
        return
    if args.command == "serve" and args.renderer != "auto":
        os.environ["VICP_GRAPHICS_BACKEND"] = args.renderer
    _event(args, "start", message=f"starting {_command_name(args)}")
    settings = Settings()
    if getattr(args, "config", None):
        try:
            yaml_cfg = YamlConfig.model_validate(load_yaml_config(args.config))
        except (OSError, ValueError) as exc:
            _fail(args, f"vicp serve: {exc}")
            raise SystemExit(2) from exc
        settings = apply_yaml_config(settings, yaml_cfg)
    overrides = {
        key: value
        for key, value in (
            ("host", getattr(args, "host", None)),
            ("port", getattr(args, "port", None)),
            ("preview_scale", getattr(args, "scale", None)),
        )
        if value
    }
    if overrides:  # explicit flags win over the YAML file, which won over the environment
        settings = settings.model_copy(update=overrides)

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
            _fail(args, "refusing to listen on a public address without VICP_TOKEN")
            raise SystemExit(2)
        _print_startup(settings, args)
        _event(
            args,
            "progress",
            progress=0.5,
            message=f"listening on {settings.host}:{settings.port}",
            data={"host": settings.host, "port": settings.port},
        )
        uvicorn.run(create_app(svc), host=settings.host, port=settings.port, log_level="info")
        _event(args, "done", progress=1.0, message="server stopped")
        return
    asyncio.run(_stdio(svc))


def _number_arg(name: str, value: str) -> float:
    """Parse an argparse numeric option, rejecting non-numbers and non-finite values."""
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{name} must be a number, got {value!r}") from exc
    if not math.isfinite(number):
        raise argparse.ArgumentTypeError(f"{name} must be finite, got {value!r}")
    return number


def _scale(value: str) -> float:
    """argparse type for --scale: a preview scale in (0, 1]."""
    scale = _number_arg("scale", value)
    if not 0 < scale <= 1:
        raise argparse.ArgumentTypeError(f"scale must be within (0, 1], got {value!r}")
    return scale


def _port(value: str) -> int:
    """argparse type for --port: an integer in 1..65535."""
    try:
        port = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"port must be an integer, got {value!r}") from exc
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError(f"port must be within 1..65535, got {value!r}")
    return port


def _zoom(value: str) -> float:
    """argparse type for --zoom: a centre zoom factor >= 1."""
    zoom = _number_arg("zoom", value)
    if zoom < 1:
        raise argparse.ArgumentTypeError(f"zoom must be a factor >= 1, got {value!r}")
    return zoom


def _every(value: str) -> float:
    """argparse type for --every: positive seconds, with an optional ``s`` suffix."""
    every = _number_arg("every", value.removesuffix("s"))
    if every <= 0:
        raise argparse.ArgumentTypeError(f"every must be a positive number of seconds, got {value!r}")
    return every


def _crop(value: str) -> tuple[int, int, int, int]:
    """argparse type for --crop: four integers X,Y,W,H with a positive size."""
    parts = value.split(",")
    if len(parts) != 4:
        raise argparse.ArgumentTypeError(f"crop must be X,Y,W,H, got {value!r}")
    try:
        x, y, w, h = (int(part) for part in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"crop must be four integers X,Y,W,H, got {value!r}") from exc
    if w <= 0 or h <= 0:
        raise argparse.ArgumentTypeError(f"crop width and height must be positive, got {value!r}")
    return x, y, w, h


def _print_startup(settings: Settings, args: argparse.Namespace) -> None:
    """Print where the server listens, the effective renderer and the preview scale (JSON with --json)."""
    base = f"http://{settings.host}:{settings.port}"
    info = {
        "host": settings.host,
        "port": settings.port,
        "dashboard_url": f"{base}/",
        "mcp_url": f"{base}/mcp",
        "renderer": args.renderer,
        "graphics_backend": settings.graphics_backend,
        "preview_scale": settings.preview_scale,
        "auth": "token" if settings.token else "none",
    }
    if args.json:
        print(json.dumps(info, indent=2))
    else:
        print(
            f"vicp serve: dashboard {info['dashboard_url']} · MCP {info['mcp_url']} · "
            f"renderer {info['graphics_backend']} · preview scale {settings.preview_scale:g}"
        )


def _new(args: argparse.Namespace) -> int:
    """Scaffold a project, print its files, and return 0 (2 with a one-line error on stderr)."""
    from ..core.project_scaffold import ScaffoldError, create_project

    _event(args, "start", message=f"creating project in {args.directory}")
    try:
        project = create_project(args.directory, pipeline=args.pipeline, force=args.force)
    except ScaffoldError as exc:
        _fail(args, f"vicp new: {exc}")
        return 2
    print(f"created {project.name} in {project.path} (pipeline {project.pipeline}, {project.width}x{project.height})")
    for path in project.files:
        print(f"  {path.relative_to(project.path)}")
    _event(
        args,
        "done",
        progress=1.0,
        message=f"created {project.name}",
        data={"path": str(project.path), "pipeline": project.pipeline, "files": len(project.files)},
    )
    return 0


def _projects(args: argparse.Namespace) -> int:
    """Print projects under a root with status and updated time, and return 0 (2 on a bad root)."""
    from ..core.project_scaffold import list_projects

    root = Path(args.root).expanduser()
    _event(args, "start", message=f"listing projects under {root}")
    if not root.is_dir():
        _fail(args, f"vicp projects: not a directory: {root}")
        return 2
    rows = list_projects(root)
    _event(args, "progress", progress=0.5, message=f"found {len(rows)} project(s)")
    if not rows:
        print(f"no projects under {root}")
        _event(args, "done", progress=1.0, data={"root": str(root), "count": 0})
        return 0
    print(f"{'NAME':<32} {'STATUS':<12} {'UPDATED':<19} FILES")
    for row in rows:
        updated = datetime.fromtimestamp(float(row["updated_at"]), tz=UTC).strftime("%Y-%m-%d %H:%M:%S")
        print(f"{row['project']!s:<32} {row['status']!s:<12} {updated:<19} {row['files']}")
    _event(args, "done", progress=1.0, data={"root": str(root), "count": len(rows)})
    return 0


def _timeline(args: argparse.Namespace) -> int:
    """Print a saved timeline's summary as text (or JSON with --json); 2 when it cannot be read."""
    from ..core.schemas import Timeline
    from ..core.timeline_edit import summary

    path = Path(args.timeline).expanduser()
    _event(args, "start", message=f"reading {path.name}")
    if not path.is_file():
        _fail(args, f"vicp timeline: file not found: {args.timeline}")
        return 2
    try:
        timeline = Timeline.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except ValueError as exc:  # JSONDecodeError and pydantic's ValidationError are ValueErrors
        _fail(args, f"vicp timeline: {exc}")
        return 2
    data = summary(timeline)
    _event(args, "progress", progress=0.5, message=f"{data['scene_count']} scene(s)")
    if args.json:
        print(json.dumps(data, indent=2))
    else:
        width, height = data["size"]
        scenes = data["scene_count"]
        print(
            f"{path.name}: {width}x{height} @ {data['fps']} fps, {data['duration_f']} frames "
            f"({data['duration_s']:g} s), {scenes} scene{'' if scenes == 1 else 's'}"
        )
        print(f"layers ({len(data['layers'])}):")
        for layer in data["layers"]:
            print(f"  {layer['id']}  [{layer['start_f']}, {layer['end_f']})  z={layer['z']}  {layer['kind']}")
        print(f"audio ({len(data['audio'])}):")
        for track in data["audio"]:
            print(f"  {track['asset']}  start={track['start_f']}  {track['role']}  {track['volume_db']:g} dB")
    _event(
        args,
        "done",
        progress=1.0,
        data={"scene_count": data["scene_count"], "duration_f": data["duration_f"]},
    )
    return 0


def _inspect(args: argparse.Namespace) -> int:
    """Run one ``vicp inspect`` subcommand, print its result and return the exit code.

    ``strip``, ``frame``, ``onion`` and ``svg`` print the file they wrote; ``audio``,
    ``info`` and ``pops`` print JSON. Exit code 2 (a one-line error on stderr, never
    a traceback) when the input file is missing or ffmpeg/ffprobe cannot read it.
    """
    from ..core import frame_inspect

    source = Path(args.source)
    _event(args, "start", message=f"inspecting {source.name}", data={"source": str(source)})
    if not source.is_file():
        _fail(args, f"vicp inspect: file not found: {args.source}")
        return 2
    _event(args, "progress", progress=0.5, message=f"running {args.inspect_command}")
    try:
        if args.inspect_command == "strip":
            if args.every is None:
                frame_inspect.contact_sheet(str(source), args.out, n=args.n, cols=args.cols)
            else:
                frame_inspect.contact_sheet(str(source), args.out, n=args.n, cols=args.cols, every=args.every)
            payload = {
                "command": "strip",
                "source": str(source),
                "out": args.out,
                "n": args.n,
                "cols": args.cols,
                "every_s": args.every,
            }
            _emit(args, payload, args.out)
        elif args.inspect_command == "frame":
            frame_inspect.extract_frame(str(source), args.at_s, args.out)
            regions = _apply_view(args)
            payload = {
                "command": "frame",
                "source": str(source),
                "at_s": args.at_s,
                "out": args.out,
                "crop": list(args.crop) if args.crop else None,
                "zoom": args.zoom,
                "ids": args.ids,
                "regions": _regions_json(regions),
            }
            _emit(args, payload, args.out)
        elif args.inspect_command == "onion":
            _onion(str(source), args.center_s, args.out, args.n)
            payload = {
                "command": "onion",
                "source": str(source),
                "center_s": args.center_s,
                "out": args.out,
                "n": args.n,
            }
            _emit(args, payload, args.out)
        elif args.inspect_command == "audio":
            print(json.dumps(frame_inspect.audio_analyze(str(source)), indent=2))
        elif args.inspect_command == "svg":
            regions = _svg_embed(str(source), args.out, args)
            payload = {
                "command": "svg",
                "source": str(source),
                "out": args.out,
                "crop": list(args.crop) if args.crop else None,
                "zoom": args.zoom,
                "ids": args.ids,
                "regions": _regions_json(regions),
            }
            _emit(args, payload, None)  # svg stays quiet without --json, like before
        elif args.inspect_command == "pops":
            result = frame_inspect.detect_pops(str(source), width=args.width, threshold=args.threshold)
            print(json.dumps(result, indent=2))
        else:  # info; the subparser guarantees one of the seven commands
            spec = frame_inspect.probe(str(source))
            info: dict[str, Any] = asdict(spec)
            if args.every is not None:
                times = frame_inspect.every_times(spec.duration_s, args.every, limit=1000)
                info["every_s"] = args.every
                info["samples"] = [{"frame": round(t * spec.fps), "t_s": t} for t in times]
                info["truncated"] = len(times) == 1000 and 1000 * args.every < spec.duration_s
            print(json.dumps(info, indent=2))
    except (RuntimeError, ValueError, OSError) as exc:  # ffmpeg/ffprobe missing or unreadable input
        _fail(args, f"vicp inspect: {exc}")
        return 2
    _event(args, "done", progress=1.0, message=f"{args.inspect_command} finished")
    return 0


def _emit(args: argparse.Namespace, payload: dict[str, Any], text: str | None) -> None:
    """Print the JSON payload for ``--json``, else the short text line (``None`` prints nothing)."""
    if args.json:
        print(json.dumps(payload, indent=2))
    elif text is not None:
        print(text)


def _regions_json(regions: list[tuple[str, tuple[int, int, int, int]]]) -> list[dict[str, Any]]:
    """Id boxes as JSON-friendly records."""
    return [{"id": name, "box": list(box)} for name, box in regions]


def _apply_view(args: argparse.Namespace) -> list[tuple[str, tuple[int, int, int, int]]]:
    """Apply ``--crop``/``--zoom``/``--ids`` to the PNG at ``args.out`` in place; returns the id boxes."""
    if args.crop is None and args.zoom == 1.0 and not args.ids:
        return []
    from PIL import Image

    from ..core import frame_inspect

    with Image.open(args.out) as opened:
        img = opened.convert("RGBA")
    img, origin = frame_inspect.crop_zoom(img, args.crop, args.zoom)
    regions: list[tuple[str, tuple[int, int, int, int]]] = []
    if args.ids:
        regions = frame_inspect.region_boxes(img)
        img = frame_inspect.label_boxes(img, regions, origin)
    img.save(args.out)
    return regions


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


def _svg_embed(image_path: str, out: str, args: argparse.Namespace) -> list[tuple[str, tuple[int, int, int, int]]]:
    """Write ``image_path`` as a self-contained SVG to ``out``, after ``--crop``/``--zoom``/``--ids``.

    Returns the id boxes drawn (empty without ``--ids``).
    """
    from PIL import Image

    from ..core import frame_inspect, svg_scene

    with Image.open(image_path) as opened:
        img = opened.convert("RGBA")
    img, origin = frame_inspect.crop_zoom(img, args.crop, args.zoom)
    regions: list[tuple[str, tuple[int, int, int, int]]] = []
    if args.ids:
        regions = frame_inspect.region_boxes(img)
        img = frame_inspect.label_boxes(img, regions, origin)
    markup = svg_scene.render(frame_inspect.frame_to_svg(img))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(markup, encoding="utf-8")
    return regions


async def _stdio(svc: Service) -> None:
    from .mcp_server import build_server

    await svc.start()
    try:
        await build_server(svc).run_stdio_async()
    finally:
        await svc.stop()


if __name__ == "__main__":
    main()
