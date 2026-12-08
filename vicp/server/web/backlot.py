"""Backlot living storyboard: a board derived from project files (OpenMontage-style).

Minimal, dependency-light: scans a project directory for film.html / storyboard
artifacts and returns a structured board the dashboard can render live.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ...core.backlot_board import derive_state, to_dict

router = APIRouter(prefix="/api/backlot", tags=["backlot"])


class ProjectBody(BaseModel):
    root: str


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

    stages: list[dict[str, Any]] = []
    board = path / "board.json"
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
