"""Backlot living storyboard: a board derived from project files (OpenMontage-style).

``derive_board`` is the pure, core-free read model: it scans a library root
(or a single project root) and reduces whatever is on disk to plain dicts the
dashboard can render. Layouts are discovered from the writers, not guessed:

- ``CheckpointStore`` (vicp/core/pipelines/checkpoint.py) writes
  ``<project>/<stage>.json`` directly in the project dir (superseded copies go
  to ``<project>/archive/``), so checkpoints are direct ``*.json`` objects
  carrying a ``stage`` field; a ``checkpoints/`` subdir and
  ``*.checkpoint.json`` names are also accepted tolerantly.
- ``DecisionLog`` / ``EventLog`` / ``CostTracker.persist`` write JSON lists
  (or ``{"decisions"|"events"|"entries": [...]}`` wrappers) under a few
  conventional filenames; the first existing candidate wins.

Derivation never raises on malformed project contents: every section is
parsed tolerantly and problems accumulate in the per-project ``errors`` list
so one bad project cannot blank the whole board. Reads are byte-capped so a
huge or hostile file cannot blow up a 5-second dashboard poll.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from ...core.film.parser import parse_film
from ...core.pipelines.checkpoint import CheckpointStore
from . import confine

router = APIRouter(prefix="/api/backlot", tags=["backlot"])

_SSE_INTERVAL_S = 2.0  # between board polls
_SSE_HEARTBEAT_S = 15.0  # keepalive comment when the board is unchanged
_MIN_INTERVAL_S = 0.05
_MAX_POLLS = 10_000

_MAX_JSON_BYTES = 1 << 20  # 1 MiB: checkpoints / storyboard / peek scans
_MAX_LIST_BYTES = 4 << 20  # decision/cost/event logs may legitimately grow larger
_MAX_DATA_KEYS = 50  # stage data keys are listed, their values never dumped
_MAX_TITLES = 100
_MAX_FILES = 200
_MAX_RECENT = 10
_MAX_TIMELINE = 1000
_TEXT_CAP = 160

_DECISION_FILES = ("decision_log.json", "decisions.json", "decision-log.json", "decisions_log.json")
_COST_FILES = ("cost_log.json", "costs.json", "cost-log.json", "costs_log.json", "cost.json")
_EVENT_FILES = ("events.json", "event_log.json", "board_events.json")
_KNOWN_NON_CHECKPOINT_FILES = frozenset(
    {
        "storyboard.json",
        "versions.json",
        "manifest.json",
        *_DECISION_FILES,
        *_COST_FILES,
        *_EVENT_FILES,
    }
)
# Directories inside a project (or library) that are never projects themselves:
# checkpoint archives and checkpoint stores belong to their parent project.
_NON_PROJECT_DIRS = frozenset({"archive", "checkpoints", "versions", "__pycache__", ".git", "node_modules"})


def _as_float(value: object) -> float | None:
    # bool is an int subclass; True is not a timestamp/cost, reject it.
    if isinstance(value, bool):
        return None
    return float(value) if isinstance(value, (int, float)) else None


def _as_str(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _trunc(text: str, cap: int = _TEXT_CAP) -> str:
    return text if len(text) <= cap else text[: cap - 1] + "…"


def _load_json(path: Path, cap: int) -> tuple[Any, str | None]:
    """Parse JSON under a byte cap; return ``(value, None)`` or ``(None, error)``. Never raises."""
    try:
        with path.open("rb") as fh:
            raw = fh.read(cap + 1)
    except OSError as exc:
        return None, f"unreadable ({exc})"
    if len(raw) > cap:
        return None, f"exceeds {cap}-byte cap"
    try:
        return json.loads(raw.decode("utf-8")), None
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, f"invalid JSON ({exc})"


def _first_existing(directory: Path, names: tuple[str, ...]) -> Path | None:
    for name in names:
        candidate = directory / name
        if candidate.is_file():
            return candidate
    return None


def _json_list(value: Any, key: str) -> list[Any] | None:
    """Accept a bare JSON list or a ``{key: [...]}`` wrapper (artifact schema shape)."""
    if isinstance(value, list):
        return value
    if isinstance(value, dict):
        inner = value.get(key)
        if isinstance(inner, list):
            return inner
    return None


def _mtime(path: Path) -> float | None:
    try:
        return path.stat().st_mtime
    except OSError:
        return None


def _looks_like_project(directory: Path) -> bool:
    """Cheap marker check: film/storyboard/checkpoint-store/log files, or a checkpoint-shaped JSON."""
    if (directory / "film.html").is_file() or (directory / "storyboard.json").is_file():
        return True
    if (directory / "checkpoints").is_dir():
        return True
    if _first_existing(directory, _DECISION_FILES + _COST_FILES + _EVENT_FILES) is not None:
        return True
    try:
        candidates = sorted(directory.glob("*.json"))
    except OSError:
        return False
    for path in candidates:
        if path.name in _KNOWN_NON_CHECKPOINT_FILES:
            continue
        if path.name.endswith(".checkpoint.json"):
            return True
        value, error = _load_json(path, _MAX_JSON_BYTES)
        # A corrupt unknown *.json is most likely a broken checkpoint: surface
        # the directory as a project so the board shows the error, not silence.
        if error is not None:
            return True
        if isinstance(value, dict) and "stage" in value:
            return True
    return False


def _collect_stages(
    directory: Path, errors: list[str]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse checkpoint JSONs into stage entries + timeline events + embedded decisions."""
    stages: list[dict[str, Any]] = []
    timeline: list[dict[str, Any]] = []
    embedded_decisions: list[dict[str, Any]] = []
    seen: set[str] = set()
    paths = sorted(directory.glob("*.json"))
    checkpoints_dir = directory / "checkpoints"
    if checkpoints_dir.is_dir():
        paths.extend(sorted(checkpoints_dir.glob("*.json")))
    for path in paths:
        is_checkpoint_name = path.name.endswith(".checkpoint.json")
        in_checkpoints_dir = path.parent == checkpoints_dir
        if path.parent == directory and path.name in _KNOWN_NON_CHECKPOINT_FILES:
            continue
        value, error = _load_json(path, _MAX_JSON_BYTES)
        if error is not None:
            errors.append(f"checkpoint {path.name}: {error}")
            continue
        if not isinstance(value, dict):
            if in_checkpoints_dir or is_checkpoint_name:
                errors.append(f"checkpoint {path.name}: must be a JSON object")
            continue
        if "stage" not in value and not in_checkpoints_dir and not is_checkpoint_name:
            continue  # some other JSON artifact in the project dir, not a checkpoint
        stem = path.name[: -len(".checkpoint.json")] if is_checkpoint_name else path.stem
        stage_name = _as_str(value.get("stage")) or stem
        if stage_name in seen:
            continue
        seen.add(stage_name)
        data = value.get("data")
        data_keys = sorted(data.keys())[:_MAX_DATA_KEYS] if isinstance(data, dict) else []
        status = _as_str(value.get("status")) or "pending"
        approved_at = _as_float(value.get("approved_at"))
        updated_ts = _mtime(path)
        embedded = value.get("decision_log")
        embedded_items = embedded if isinstance(embedded, list) else []
        for item in embedded_items:
            if isinstance(item, dict):
                embedded_decisions.append(
                    {
                        "stage": stage_name,
                        "choice": _trunc(_as_str(item.get("choice")) or ""),
                        "confidence": _as_float(item.get("confidence")),
                        "timestamp": _as_float(item.get("timestamp")),
                    }
                )
        if updated_ts is not None:
            # Derived timeline: checkpoint mtime marks when this stage last changed.
            timeline.append({"ts": updated_ts, "stage": stage_name, "kind": status})
        if approved_at is not None:
            timeline.append({"ts": approved_at, "stage": stage_name, "kind": "approved"})
        stages.append(
            {
                "stage": stage_name,
                "status": status,
                "approved": value.get("approved") is True,
                "approved_by": _as_str(value.get("approved_by")),
                "approved_at": approved_at,
                "human_gate": value.get("human_gate") is True,
                "cost_usd": _as_float(value.get("cost_usd")) or 0.0,
                "data_keys": data_keys,
                "data_key_count": len(data) if isinstance(data, dict) else 0,
                "decision_count": len(embedded_items),
                "updated_ts": updated_ts,
                "timestamp": _as_float(value.get("timestamp")),
            }
        )
    stages.sort(key=lambda entry: str(entry["stage"]))
    return stages, timeline, embedded_decisions


def _decisions_section(directory: Path, embedded: list[dict[str, Any]], errors: list[str]) -> dict[str, Any]:
    file_count = 0
    file_recent: list[dict[str, Any]] = []
    path = _first_existing(directory, _DECISION_FILES)
    if path is not None:
        value, error = _load_json(path, _MAX_LIST_BYTES)
        items = _json_list(value, "decisions")
        if error is not None:
            errors.append(f"decisions {path.name}: {error}")
        elif items is None:
            errors.append(f"decisions {path.name}: expected a JSON list")
        else:
            file_count = len(items)
            for item in items:
                if isinstance(item, dict):
                    file_recent.append(
                        {
                            "stage": _as_str(item.get("stage")) or "",
                            "choice": _trunc(_as_str(item.get("choice")) or ""),
                            "confidence": _as_float(item.get("confidence")),
                            "timestamp": _as_float(item.get("timestamp")),
                        }
                    )
    combined = file_recent + embedded
    combined.sort(key=lambda entry: entry["timestamp"] if isinstance(entry["timestamp"], float) else 0.0)
    timestamps = [entry["timestamp"] for entry in combined if isinstance(entry["timestamp"], float)]
    return {
        # External DecisionLog entries and checkpoint-embedded entries are
        # distinct systems; the board reports their sum with a breakdown.
        "count": file_count + len(embedded),
        "file_count": file_count,
        "checkpoint_count": len(embedded),
        "latest_ts": max(timestamps) if timestamps else None,
        "recent": combined[-_MAX_RECENT:],
        "source": path.name if path is not None else None,
    }


def _costs_section(directory: Path, checkpoint_cost: float, errors: list[str]) -> dict[str, Any]:
    spent = reserved = estimated = 0.0
    entries = 0
    path = _first_existing(directory, _COST_FILES)
    if path is not None:
        value, error = _load_json(path, _MAX_LIST_BYTES)
        items = _json_list(value, "entries")
        if error is not None:
            errors.append(f"costs {path.name}: {error}")
        elif items is not None:
            entries = len(items)
            for item in items:
                if isinstance(item, dict):
                    estimated += _as_float(item.get("estimated")) or 0.0
                    reserved += _as_float(item.get("reserved")) or 0.0
                    spent += _as_float(item.get("actual")) or 0.0
        elif isinstance(value, dict):
            # Summary-shaped cost file: trust its spent/reserved figures directly.
            estimated = _as_float(value.get("estimated_usd")) or _as_float(value.get("estimated")) or 0.0
            reserved = _as_float(value.get("reserved_usd")) or _as_float(value.get("reserved")) or 0.0
            spent = _as_float(value.get("spent_usd")) or _as_float(value.get("actual")) or 0.0
        else:
            errors.append(f"costs {path.name}: expected a JSON list")
    if path is None:
        # No cost log: checkpoint cost_usd is the only spending evidence on disk.
        spent = checkpoint_cost
    return {
        "spent_usd": round(spent, 6),
        "reserved_usd": round(reserved, 6),
        "estimated_usd": round(estimated, 6),
        "entries": entries,
        "checkpoint_cost_usd": round(checkpoint_cost, 6),
        "source": path.name if path is not None else None,
    }


def _events_section(directory: Path, errors: list[str]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    summary: dict[str, Any] = {"count": 0, "latest_ts": None, "latest_kind": None, "source": None}
    timeline: list[dict[str, Any]] = []
    path = _first_existing(directory, _EVENT_FILES)
    if path is None:
        return summary, timeline
    summary["source"] = path.name
    value, error = _load_json(path, _MAX_LIST_BYTES)
    items = _json_list(value, "events")
    if error is not None:
        errors.append(f"events {path.name}: {error}")
        return summary, timeline
    if items is None:
        errors.append(f"events {path.name}: expected a JSON list")
        return summary, timeline
    summary["count"] = len(items)
    for item in items:
        if not isinstance(item, dict):
            continue
        ts = _as_float(item.get("timestamp"))
        if ts is None:
            continue
        kind = _as_str(item.get("kind")) or "event"
        payload = item.get("payload")
        stage = (_as_str(payload.get("stage")) or "") if isinstance(payload, dict) else ""
        timeline.append({"ts": ts, "stage": stage, "kind": kind})
        if summary["latest_ts"] is None or ts >= summary["latest_ts"]:
            summary["latest_ts"] = ts
            summary["latest_kind"] = kind
    return summary, timeline


def _scene_label(scene: Any, index: int) -> str:
    if isinstance(scene, str) and scene.strip():
        return _trunc(scene.strip())
    if isinstance(scene, dict):
        for key in ("title", "name", "id"):
            label = _as_str(scene.get(key))
            if label:
                return _trunc(label)
    return f"Scene {index + 1}"


def _storyboard_section(directory: Path, errors: list[str]) -> dict[str, Any]:
    path = directory / "storyboard.json"
    section: dict[str, Any] = {"present": path.is_file(), "scene_count": 0, "titles": [], "title": None}
    if not section["present"]:
        return section
    value, error = _load_json(path, _MAX_JSON_BYTES)
    if error is not None:
        errors.append(f"storyboard.json: {error}")
        return section
    scenes: list[Any] | None = None
    if isinstance(value, list):
        scenes = value
    elif isinstance(value, dict):
        section["title"] = _trunc(_as_str(value.get("title")) or "", 200) or None
        for key in ("scenes", "shots", "items", "clips"):
            inner = value.get(key)
            if isinstance(inner, list):
                scenes = inner
                break
    if scenes is None:
        errors.append("storyboard.json: no scenes/shots list found")
        return section
    section["scene_count"] = len(scenes)
    section["titles"] = [_scene_label(scene, i) for i, scene in enumerate(scenes[:_MAX_TITLES])]
    return section


def _film_section(directory: Path, errors: list[str]) -> dict[str, Any]:
    path = directory / "film.html"
    section: dict[str, Any] = {
        "present": path.is_file(),
        "bytes": 0,
        "clip_count": None,
        "track_count": None,
        "truncated": False,
        "error": None,
    }
    if not section["present"]:
        return section
    with contextlib.suppress(OSError):
        section["bytes"] = path.stat().st_size
    try:
        with path.open("rb") as fh:
            raw = fh.read(_MAX_JSON_BYTES + 1)
    except OSError as exc:
        section["error"] = f"unreadable ({exc})"
        errors.append(f"film.html: {section['error']}")
        return section
    section["truncated"] = len(raw) > _MAX_JSON_BYTES
    text = raw[:_MAX_JSON_BYTES].decode("utf-8", errors="replace")
    try:
        film = parse_film(text)
    except Exception as exc:  # parser is tolerant by design; a board must still never abort on one film
        section["error"] = _trunc(str(exc))
        errors.append(f"film.html: {section['error']}")
        return section
    section["clip_count"] = sum(len(track.clips) for track in film.tracks)
    section["track_count"] = len(film.tracks)
    return section


def _derive_project(directory: Path) -> dict[str, Any]:
    """Reduce one project directory to its board entry. Never raises."""
    errors: list[str] = []
    stages: list[dict[str, Any]] = []
    checkpoint_timeline: list[dict[str, Any]] = []
    embedded_decisions: list[dict[str, Any]] = []
    try:
        stages, checkpoint_timeline, embedded_decisions = _collect_stages(directory, errors)
    except Exception as exc:  # one bad section must not lose the rest of the project
        errors.append(f"checkpoints: {exc}")
    checkpoint_cost = sum(float(stage["cost_usd"]) for stage in stages)
    try:
        decisions = _decisions_section(directory, embedded_decisions, errors)
    except Exception as exc:
        errors.append(f"decisions: {exc}")
        decisions = {
            "count": 0,
            "file_count": 0,
            "checkpoint_count": 0,
            "latest_ts": None,
            "recent": [],
            "source": None,
        }
    try:
        costs = _costs_section(directory, checkpoint_cost, errors)
    except Exception as exc:
        errors.append(f"costs: {exc}")
        costs = {
            "spent_usd": round(checkpoint_cost, 6),
            "reserved_usd": 0.0,
            "estimated_usd": 0.0,
            "entries": 0,
            "checkpoint_cost_usd": round(checkpoint_cost, 6),
            "source": None,
        }
    try:
        events, event_timeline = _events_section(directory, errors)
    except Exception as exc:
        errors.append(f"events: {exc}")
        events = {"count": 0, "latest_ts": None, "latest_kind": None, "source": None}
        event_timeline = []
    try:
        storyboard = _storyboard_section(directory, errors)
    except Exception as exc:
        errors.append(f"storyboard: {exc}")
        storyboard = {"present": False, "scene_count": 0, "titles": [], "title": None}
    try:
        film = _film_section(directory, errors)
    except Exception as exc:
        errors.append(f"film: {exc}")
        film = {
            "present": False,
            "bytes": 0,
            "clip_count": None,
            "track_count": None,
            "truncated": False,
            "error": str(exc),
        }
    # Derived timeline for a future scrubbable replay UI: checkpoint mtimes
    # (plus approval stamps) merged with EventLog timestamps, sorted by ts.
    timeline = sorted(
        checkpoint_timeline + event_timeline,
        key=lambda entry: (float(entry["ts"]), str(entry["stage"]), str(entry["kind"])),
    )[-_MAX_TIMELINE:]
    try:
        files = sorted(p.name for p in directory.iterdir() if p.is_file())[:_MAX_FILES]
    except OSError as exc:
        errors.append(f"files: {exc}")
        files = []
    return {
        "name": directory.name or str(directory),
        "path": str(directory),
        "stages": stages,
        "decisions": decisions,
        "costs": costs,
        "events": events,
        "storyboard": storyboard,
        "film": film,
        "has_film": bool(film["present"]),
        "has_storyboard": bool(storyboard["present"]),
        "files": files,
        "timeline_events": timeline,
        "errors": errors,
    }


def derive_board(root: Path) -> dict[str, Any]:
    """Derive the whole board under ``root``. Pure filesystem read; never raises.

    ``root`` may be a library directory containing one subdirectory per
    project, or a single project directory itself (recognised when root
    carries project markers, matching the legacy POST /board behaviour).
    A missing root yields ``{"projects": [], ..., "error": ...}`` instead of
    raising so library callers can handle it without HTTPException plumbing.
    Legacy top-level keys (``root``/``files``/``has_film``/``has_storyboard``/
    ``film_bytes``) describe files directly in ``root`` and are preserved.
    """
    root_path = Path(root)
    if not root_path.is_dir():
        return {
            "projects": [],
            "library_count": 0,
            "generated_from": str(root_path),
            "root": str(root_path),
            "files": [],
            "has_film": False,
            "has_storyboard": False,
            "film_bytes": 0,
            "errors": [],
            "error": f"project root not found: {root_path}",
        }
    projects: list[dict[str, Any]] = []
    errors: list[str] = []
    if _looks_like_project(root_path):
        projects.append(_derive_project(root_path))
    try:
        children = sorted(root_path.iterdir(), key=lambda p: p.name)
    except OSError as exc:
        children = []
        errors.append(f"root: {exc}")
    for child in children:
        if child.name in _NON_PROJECT_DIRS or child.name.startswith("."):
            continue
        try:
            is_dir = child.is_dir()
        except OSError:
            continue
        if is_dir and _looks_like_project(child):
            projects.append(_derive_project(child))
    projects.sort(key=lambda project: str(project["name"]))
    try:
        files = sorted(p.name for p in root_path.iterdir() if p.is_file())
    except OSError:
        files = []
    film = root_path / "film.html"
    try:
        film_bytes = film.stat().st_size if film.is_file() else 0
    except OSError:
        film_bytes = 0
    return {
        "projects": projects,
        "library_count": len(projects),
        "generated_from": str(root_path),
        "root": str(root_path),
        "files": files,
        "has_film": film.is_file(),
        "has_storyboard": (root_path / "storyboard.json").is_file(),
        "film_bytes": film_bytes,
        "errors": errors,
    }


class ProjectBody(BaseModel):
    root: str


class ApproveBody(BaseModel):
    root: str
    project: str
    stage: str
    by: str = "dashboard"


def _confine_root(root: Path) -> Path:
    """Confine a dashboard root to ``VICP_BACKLOT_ROOTS`` when configured.

    An unset allowlist falls back to the server's import roots (the same file
    boundary as every other path input); operators can widen it with a
    colon-separated VICP_BACKLOT_ROOTS. Paths outside are rejected before any
    filesystem scan.
    """
    resolved = root.resolve()
    raw = os.environ.get("VICP_BACKLOT_ROOTS", "")
    allowed = [Path(item).resolve() for item in raw.split(os.pathsep) if item.strip()]
    allowed = allowed or confine.roots()  # no explicit allowlist: the server's file boundary
    if not any(resolved == base or base in resolved.parents for base in allowed):
        raise HTTPException(status_code=403, detail="root is outside VICP_BACKLOT_ROOTS")
    return resolved


def _confined_project_dir(root: Path, project: str) -> Path:
    """Resolve ``project`` to a direct child of ``root`` (resolve + parent check).

    Also accepts the root-as-project shape the dashboard produces when the
    operator points the root field straight at a project directory: a bare
    project name matching root's own name, with no separators.
    """
    root_resolved = root.resolve()
    candidate = (root_resolved / project).resolve()
    if candidate == root_resolved and Path(project).name == root_resolved.name and root_resolved.name:
        return root_resolved
    if (
        not candidate.exists()
        and "/" not in project
        and "\\" not in project
        and Path(project).name == root_resolved.name
        and root_resolved.name
    ):
        return root_resolved
    if candidate.parent != root_resolved:
        raise HTTPException(status_code=400, detail="project must be a direct child of root")
    if not candidate.is_dir():
        raise HTTPException(status_code=404, detail="project not found")
    return candidate


@router.post("/board")
def board_endpoint(body: ProjectBody) -> dict[str, Any]:
    root = _confine_root(Path(body.root))
    if not root.is_dir():
        raise HTTPException(status_code=404, detail="project root not found")
    return derive_board(root)


@router.get("/board")
def board_get_endpoint(root: str = ".") -> dict[str, Any]:
    path = _confine_root(Path(root))
    if not path.is_dir():
        raise HTTPException(status_code=404, detail="project root not found")
    return derive_board(path)


def _board_signature(board: dict[str, Any]) -> str:
    """Stable digest of a board, so unchanged polls emit no SSE event."""
    return hashlib.sha256(json.dumps(board, sort_keys=True, default=str).encode()).hexdigest()


async def _board_events(path: Path, max_polls: int | None, interval_s: float) -> AsyncIterator[str]:
    """Yield one SSE ``board`` event per change, plus heartbeat comments.

    Filesystem scans run in a worker thread so a slow disk never blocks the
    event loop; ``max_polls`` (None = forever) bounds the stream for tests.
    """
    polls = 0
    last_signature: str | None = None
    last_heartbeat = time.monotonic()
    while max_polls is None or polls < max_polls:
        polls += 1
        board = await asyncio.to_thread(derive_board, path)
        signature = _board_signature(board)
        if signature != last_signature:
            last_signature = signature
            yield f"event: board\ndata: {json.dumps(board)}\n\n"
        elif time.monotonic() - last_heartbeat >= _SSE_HEARTBEAT_S:
            last_heartbeat = time.monotonic()
            yield ": heartbeat\n\n"
        await asyncio.sleep(interval_s)


@router.get("/stream")
async def stream_endpoint(
    root: str = ".", max_polls: int = 0, interval_s: float = _SSE_INTERVAL_S
) -> StreamingResponse:
    """Server-sent board updates for the live Backlot view (infinite by default)."""
    path = _confine_root(Path(root))
    if not path.is_dir():
        raise HTTPException(status_code=404, detail="project root not found")
    cap = None if max_polls <= 0 else min(max_polls, _MAX_POLLS)
    interval = min(max(interval_s, _MIN_INTERVAL_S), 60.0)
    return StreamingResponse(
        _board_events(path, cap, interval),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def replay_steps(project: dict[str, Any]) -> list[dict[str, Any]]:
    """Cumulative stage states at each derived timeline event (scrubber model)."""
    stages: dict[str, str] = {}
    steps: list[dict[str, Any]] = []
    for index, event in enumerate(project.get("timeline_events") or []):
        stage, kind = str(event.get("stage", "")), str(event.get("kind", ""))
        if stage:
            stages[stage] = kind
        steps.append({"index": index, "ts": event.get("ts"), "stage": stage, "kind": kind, "stages": dict(stages)})
    return steps


@router.get("/replay")
def replay_endpoint(root: str = ".") -> dict[str, Any]:
    """Per-project replay steps for the scrubber UI (board at each event)."""
    path = _confine_root(Path(root))
    if not path.is_dir():
        raise HTTPException(status_code=404, detail="project root not found")
    board = derive_board(path)
    return {
        "root": str(path),
        "projects": [
            {"name": project["name"], "path": project["path"], "steps": replay_steps(project)}
            for project in board["projects"]
        ],
    }


@router.post("/approve")
def approve_endpoint(body: ApproveBody) -> dict[str, Any]:
    root = _confine_root(Path(body.root))
    if not root.is_dir():
        raise HTTPException(status_code=404, detail="project root not found")
    project_dir = _confined_project_dir(root, body.project)
    store = CheckpointStore(project_dir)
    try:
        # approve() semantics: awaiting stages become pending (ready to run),
        # an already-completed checkpoint stays completed with approval noted.
        approved = store.approve(body.stage, by=body.by)
    except ValueError as exc:
        # Covers CheckpointStore's own stage-name validation, invalid stored
        # status, non-object and corrupt checkpoint JSON (JSONDecodeError).
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if approved is None:
        raise HTTPException(status_code=404, detail=f"checkpoint not found: {body.stage}")
    return {
        "root": str(root),
        "project": project_dir.name,
        "stage": approved.stage,
        "status": approved.status,
        "approved": approved.approved,
        "approved_by": approved.approved_by,
        "approved_at": approved.approved_at,
        "human_gate": approved.human_gate,
        "cost_usd": approved.cost_usd,
    }
