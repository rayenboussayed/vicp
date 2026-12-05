"""Screening editor: watch a film full-size, point at a moment/region, agent-aware.

Minimal JSON surface backed by core film + media inspection. Heavy rendering
stays in the job queue.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ...core.film.parser import parse_film
from ...core.qc import inspect_media

router = APIRouter(prefix="/api/screening", tags=["screening"])


class FilmBody(BaseModel):
    html: str


@router.post("/film/inspect")
def inspect_film(body: FilmBody) -> dict[str, Any]:
    film = parse_film(body.html)
    return {
        "width": film.width,
        "height": film.height,
        "duration": film.duration(),
        "tracks": len(film.tracks),
        "clips": sum(len(t.clips) for t in film.tracks),
    }


class MediaBody(BaseModel):
    path: str


@router.post("/media/inspect")
def inspect_media_endpoint(body: MediaBody) -> dict[str, Any]:
    result = inspect_media(body.path)
    if not result:
        raise HTTPException(status_code=404, detail="media not found or unreadable")
    return result
