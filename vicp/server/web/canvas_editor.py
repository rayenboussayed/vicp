"""Canvas editor: planning board (notes/images/clips/voices) + generation.

Minimal JSON surface backed by core assets + film spec.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel

from ...core.film.parser import parse_film

router = APIRouter(prefix="/api/canvas", tags=["canvas"])


class BoardBody(BaseModel):
    items: list[dict[str, Any]] = []


@router.post("/board/validate")
def validate_board(body: BoardBody) -> dict[str, Any]:
    kinds = {str(i.get("kind", "note")) for i in body.items}
    return {"item_count": len(body.items), "kinds": sorted(kinds)}


class FilmBody(BaseModel):
    html: str


@router.post("/film/inspect")
def inspect_film(body: FilmBody) -> dict[str, Any]:
    film = parse_film(body.html)
    clips = sum(len(t.clips) for t in film.tracks)
    return {"width": film.width, "height": film.height, "duration": film.duration(), "clips": clips}
