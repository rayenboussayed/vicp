"""Screening editor: watch a film full-size, point at a moment/region, agent-aware.

Minimal JSON surface backed by core film + media inspection. Heavy rendering
stays in the job queue.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel

from ...core.film.parser import parse_film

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


class PointBody(BaseModel):
    html: str
    x: float
    y: float


@router.post("/point")
def point_at_region(body: PointBody) -> dict[str, Any]:
    film = parse_film(body.html)
    for track in film.tracks:
        for clip in track.clips:
            left = clip.left if clip.left is not None else 0.0
            top = clip.top if clip.top is not None else 0.0
            width = clip.width if clip.width is not None else float(film.width)
            height = clip.height if clip.height is not None else float(film.height)
            if left <= body.x <= left + width and top <= body.y <= top + height:
                return {"clip_id": clip.clip_id, "tag": clip.tag, "at": clip.at}
    return {"clip_id": None, "tag": None, "at": None}


@router.post("/film/timeline")
def film_timeline(body: FilmBody) -> dict[str, Any]:
    """Return a flat timeline strip: every clip with its time range and box."""
    film = parse_film(body.html)
    clips: list[dict[str, Any]] = []
    for track_index, track in enumerate(film.tracks):
        for clip in track.clips:
            clips.append(
                {
                    "track": track_index,
                    "clip_id": clip.clip_id,
                    "tag": clip.tag,
                    "at": clip.at,
                    "left": clip.left,
                    "top": clip.top,
                    "width": clip.width,
                    "height": clip.height,
                }
            )
    return {"duration": film.duration(), "width": film.width, "height": film.height, "clips": clips}
