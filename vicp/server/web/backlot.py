"""Backlot living storyboard: a board derived from project files (OpenMontage-style).

Minimal, dependency-light: scans a project directory for film.html / storyboard
artifacts and returns a structured board the dashboard can render live. The
board is served both by polling (``/state``) and as server-sent events
(``/events``), so the page can push updates instead of asking every two seconds.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from ...core.backlot_board import derive_state, to_dict
from ...core.decision_log import DecisionLog
from ...core.events import EventLog
from ...core.library_view import is_safe_name
from ...core.project_scaffold import ScaffoldError, available_pipelines, create_project
from ...core.replay_run import build_replay, frames_at

router = APIRouter(prefix="/api/backlot", tags=["backlot"])

BOARD_FILE = "board.json"
EVENTS_FILE = "events.json"
EVENTS_LIMIT = 200
DECISIONS_FILE = "decisions.json"
DECISIONS_LIMIT = 100
STREAM_POLL_S = 0.5
STREAM_HEARTBEAT_S = 15.0
STREAM_MAX_S = 120.0


class ProjectBody(BaseModel):
    root: str


def _board_payload(path: Path) -> dict[str, Any]:
    """Board JSON for a project folder, tolerant of a missing or malformed board.json."""
    stages: list[dict[str, Any]] = []
    board = path / BOARD_FILE
    if board.is_file():
        try:
            raw = json.loads(board.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            raw = []
        if isinstance(raw, dict):
            raw = raw.get("stages", [])
        if isinstance(raw, list):
            stages = [item for item in raw if isinstance(item, dict)]
    return to_dict(derive_state(path.name, stages))


def _board_signature(path: Path) -> tuple[int, int, int]:
    """(board mtime_ns, board bytes, event-log bytes): a change means new data to push."""
    board = path / BOARD_FILE
    try:
        stat = board.stat()
        signature = (stat.st_mtime_ns, stat.st_size)
    except OSError:
        signature = (0, 0)
    try:
        events_size = (path / EVENTS_FILE).stat().st_size
    except OSError:
        events_size = 0
    return (*signature, events_size)


def _sse_event(name: str, payload: dict[str, Any]) -> str:
    return f"event: {name}\ndata: {json.dumps(payload)}\n\n"


class NewProjectBody(BaseModel):
    root: str
    name: str
    pipeline: str = "talking_head"
    force: bool = False


@router.post("/projects", status_code=201)
def create_project_endpoint(body: NewProjectBody) -> dict[str, Any]:
    """Scaffold a new vicp project at ``<root>/<name>`` and return its files.

    ``name`` must be one plain path segment and the target must stay inside
    ``root``; an existing project is refused unless ``force`` is set; an
    unknown pipeline is a 422. The project itself is written by
    :func:`~vicp.core.project_scaffold.create_project` (``project.json``,
    ``film.html``, ``README.md``, ``media/``).
    """
    if not body.root.strip():
        raise HTTPException(status_code=400, detail="project root is required")
    root = Path(body.root.strip()).expanduser().resolve()
    if not root.is_dir():
        raise HTTPException(status_code=400, detail="project root not found")
    if not is_safe_name(body.name):
        raise HTTPException(status_code=400, detail=f"invalid project name: {body.name!r}")
    target = (root / body.name).resolve()
    if target == root or not target.is_relative_to(root):
        raise HTTPException(status_code=400, detail="project is outside the root")
    if body.pipeline not in available_pipelines():
        raise HTTPException(status_code=422, detail=f"unknown pipeline {body.pipeline!r}")
    if (target.exists() or target.is_symlink()) and not body.force:
        raise HTTPException(status_code=400, detail=f"project already exists: {target} (use force)")
    try:
        project = create_project(target, pipeline=body.pipeline, force=body.force)
    except ScaffoldError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "ok": True,
        "root": str(root),
        "name": project.name,
        "pipeline": project.pipeline,
        "path": str(project.path),
        "width": project.width,
        "height": project.height,
        "files": [str(path) for path in project.files],
    }


@router.post("/board")
def board_endpoint(body: ProjectBody) -> dict[str, Any]:
    root = Path(body.root)
    if not root.is_dir():
        raise HTTPException(status_code=404, detail="project root not found")
    files = sorted(p.name for p in root.iterdir() if p.is_file())
    film = root / "film.html"
    storyboard = root / "storyboard.json"
    return {
        "root": str(root),
        "files": files,
        "has_film": film.is_file(),
        "has_storyboard": storyboard.is_file(),
        "film_bytes": film.stat().st_size if film.is_file() else 0,
    }


@router.get("/state")
def state_endpoint(root: str) -> dict[str, Any]:
    """Board state of a project folder, read from its ``board.json`` stage list.

    ``board.json`` is either a list of stage dicts (``name``, ``status``,
    ``cost_usd``, ``duration_s``, ``updated_at``) or an object with a ``stages``
    list. Missing or malformed files yield an empty board instead of an error.
    """
    path = Path(root)
    if not root.strip() or not path.is_dir():
        raise HTTPException(status_code=404, detail="project root not found")
    return _board_payload(path)


def _entry_time(entry: dict[str, Any]) -> float:
    """Sort key of a log entry: its timestamp, or 0 when missing or not a number."""
    try:
        return float(entry.get("timestamp") or 0)
    except (TypeError, ValueError):
        return 0.0


@router.get("/log")
def log_endpoint(root: str, since: float = 0.0) -> list[dict[str, Any]]:
    """Event log of a project folder, newest first and capped at ``EVENTS_LIMIT``.

    Reads ``<root>/events.json`` through :class:`EventLog`; ``since`` keeps only
    entries at or after that epoch timestamp. A missing log file yields an empty
    list instead of an error (and is never created by a read).
    """
    path = Path(root)
    if not root.strip() or not path.is_dir():
        raise HTTPException(status_code=404, detail="project root not found")
    events = path / EVENTS_FILE
    if not events.is_file():
        return []
    log = EventLog(events)
    entries = log.since(since) if since > 0 else log.read()
    items = [entry for entry in entries if isinstance(entry, dict)]
    items.sort(key=_entry_time, reverse=True)
    return items[:EVENTS_LIMIT]


@router.get("/decisions")
def decisions_endpoint(root: str, limit: int = DECISIONS_LIMIT) -> list[dict[str, Any]]:
    """Decision audit trail of a project folder, newest first and capped at ``limit``.

    Reads ``<root>/decisions.json`` through
    :class:`~vicp.core.decision_log.DecisionLog`; a missing or malformed file
    yields an empty list instead of an error (and is never created by a read).
    """
    path = Path(root)
    if not root.strip() or not path.is_dir():
        raise HTTPException(status_code=404, detail="project root not found")
    decisions = path / DECISIONS_FILE
    if not decisions.is_file():
        return []
    items = [entry for entry in DecisionLog(decisions).read() if isinstance(entry, dict)]
    items.sort(key=_entry_time, reverse=True)
    return items[: max(0, limit)]


@router.get("/replay")
def replay_endpoint(root: str, at: float | None = None) -> dict[str, Any]:
    """Scrubbable replay of a project's event log (OpenMontage audit row #42).

    Reads ``<root>/events.json`` through :class:`EventLog` and folds it with
    :func:`~vicp.core.replay_run.build_replay` into time-sorted frames, returned
    as ``{project, frames, duration_s}``: ``duration_s`` is the span from the
    first to the last frame (0 when the log is empty). ``at`` keeps only the
    frames at or before that timestamp, exactly like ``frames_at``. A missing
    log file yields no frames instead of an error (and is never created by a
    read); a missing project root is a 404.
    """
    path = Path(root)
    if not root.strip() or not path.is_dir():
        raise HTTPException(status_code=404, detail="project root not found")
    events = path / EVENTS_FILE
    entries: list[dict[str, Any]] = []
    if events.is_file():
        entries = [entry for entry in EventLog(events).read() if isinstance(entry, dict)]
    run = build_replay(path.name, entries)
    frames = run.frames if at is None else frames_at(run, at)
    duration_s = run.frames[-1].timestamp_s - run.frames[0].timestamp_s if run.frames else 0.0
    return {
        "project": run.project,
        "frames": [
            {"timestamp_s": f.timestamp_s, "stage": f.stage, "event": f.event, "payload": dict(f.payload)}
            for f in frames
        ],
        "duration_s": duration_s,
    }


@router.get("/events")
async def events_endpoint(request: Request, root: str) -> StreamingResponse:
    """Server-sent events for one project board: an initial ``state`` event with the
    board JSON, then a ``board`` event whenever ``board.json`` (mtime) or the
    ``events.json`` event log (length) changes, with a ``: ping`` heartbeat every
    ~15 s. The stream stops after ~2 minutes or when the client disconnects, and
    the browser reconnects on its own. A missing project root is a 404.
    """
    path = Path(root)
    if not root.strip() or not path.is_dir():
        raise HTTPException(status_code=404, detail="project root not found")

    async def stream() -> AsyncIterator[str]:
        deadline = time.monotonic() + STREAM_MAX_S
        signature = _board_signature(path)
        yield _sse_event("state", _board_payload(path))
        last_beat = time.monotonic()
        while time.monotonic() < deadline:
            if await request.is_disconnected():
                return
            await asyncio.sleep(STREAM_POLL_S)
            current = _board_signature(path)
            if current != signature:
                signature = current
                yield _sse_event("board", _board_payload(path))
                last_beat = time.monotonic()
            elif time.monotonic() - last_beat >= STREAM_HEARTBEAT_S:
                yield ": ping\n\n"
                last_beat = time.monotonic()

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache"},
    )
