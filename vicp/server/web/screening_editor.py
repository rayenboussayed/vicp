"""Screening editor: watch a film full-size, point at a moment/region, agent-aware.

Minimal JSON surface backed by core film + media inspection. Heavy rendering
stays in the job queue.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastapi import APIRouter
from pydantic import BaseModel

from ...core.film.parser import parse_film

if TYPE_CHECKING:
    from ...core.service import Service


class FilmBody(BaseModel):
    html: str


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
    # Seconds on the film timeline; when given, clips live at that moment win.
    t: float | None = None


def point_at_region(body: PointBody) -> dict[str, Any]:
    film = parse_film(body.html)
    fallback: dict[str, Any] | None = None
    for track in film.tracks:
        for clip in track.clips:
            left = clip.left if clip.left is not None else 0.0
            top = clip.top if clip.top is not None else 0.0
            width = clip.width if clip.width is not None else float(film.width)
            height = clip.height if clip.height is not None else float(film.height)
            if left <= body.x <= left + width and top <= body.y <= top + height:
                hit = {"clip_id": clip.clip_id, "tag": clip.tag, "at": clip.at}
                if fallback is None:
                    fallback = hit
                if body.t is not None and clip.at <= body.t < clip.end_on_film():
                    return hit
    return fallback if fallback is not None else {"clip_id": None, "tag": None, "at": None}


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
                    "duration": clip.duration_on_film(),
                    "end": clip.end_on_film(),
                    "left": clip.left,
                    "top": clip.top,
                    "width": clip.width,
                    "height": clip.height,
                }
            )
    return {"duration": film.duration(), "width": film.width, "height": film.height, "clips": clips}


def make_router(svc: Service | None) -> APIRouter:
    """Build the screening router.

    Mirrors ``edit_editor.make_router``: the current endpoints are pure film
    parsing, so ``svc`` is accepted now for future session-backed lookups.
    """
    _ = svc
    router = APIRouter(prefix="/api/screening", tags=["screening"])
    router.post("/film/inspect")(inspect_film)
    router.post("/point")(point_at_region)
    router.post("/film/timeline")(film_timeline)
    return router


router = make_router(None)
