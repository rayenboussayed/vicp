"""Backlot living storyboard: a board derived from project files (OpenMontage-style).

Minimal, dependency-light: scans a project directory for film.html / storyboard
artifacts and returns a structured board the dashboard can render live.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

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
