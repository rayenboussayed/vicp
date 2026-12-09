"""Screening editor: watch a film full-size, point at a moment/region, agent-aware.

Minimal JSON surface backed by core film + media inspection. Heavy rendering
stays in the job queue.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel, Field

from ...core.film.models import Clip, Film
from ...core.film.parser import parse_film

router = APIRouter(prefix="/api/screening", tags=["screening"])

# The editor pages call the /api/editors namespace (same handlers, one URL scheme).
editors_router = APIRouter(prefix="/api/editors/screening", tags=["screening"])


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
    x: float = Field(ge=0, allow_inf_nan=False, description="Horizontal position on the film, pixels")
    y: float = Field(ge=0, allow_inf_nan=False, description="Vertical position on the film, pixels")
    r: float | None = Field(
        None,
        gt=0,
        allow_inf_nan=False,
        description="Optional circle radius in pixels; omit to point at a single spot",
    )


def _clip_box(clip: Clip, film: Film) -> tuple[float, float, float, float]:
    """The clip's box on the film: left, top, width, height (defaults fill the stage)."""
    left = clip.left if clip.left is not None else 0.0
    top = clip.top if clip.top is not None else 0.0
    width = clip.width if clip.width is not None else float(film.width)
    height = clip.height if clip.height is not None else float(film.height)
    return left, top, width, height


def _contains(box: tuple[float, float, float, float], x: float, y: float) -> bool:
    left, top, width, height = box
    return left <= x <= left + width and top <= y <= top + height


def _touches_circle(box: tuple[float, float, float, float], x: float, y: float, r: float) -> bool:
    """True when the box comes within ``r`` of (x, y): the distance to its nearest point."""
    left, top, width, height = box
    dx = max(left - x, 0.0, x - (left + width))
    dy = max(top - y, 0.0, y - (top + height))
    return dx * dx + dy * dy <= r * r


def _clip_times(clip: Clip) -> tuple[float, float]:
    """(end, duration) on the film: a declared data-end wins over the media fragment."""
    end = clip.end if clip.end is not None else clip.end_on_film()
    return round(max(end, clip.at), 3), round(max(end - clip.at, 0.0), 3)


def _clip_facts(clip: Clip, film: Film) -> dict[str, Any]:
    left, top, width, height = _clip_box(clip, film)
    end, duration = _clip_times(clip)
    return {
        "clip_id": clip.clip_id,
        "tag": clip.tag,
        "src": clip.src,
        "at": clip.at,
        "end": end,
        "duration": duration,
        "box": {"left": left, "top": top, "width": width, "height": height},
    }


def point_at_region(body: PointBody) -> dict[str, Any]:
    """Clip facts at one spot (x, y) or inside a circle region (x, y, r) of the film."""
    film = parse_film(body.html)
    hits: list[dict[str, Any]] = []
    for track in film.tracks:
        for clip in track.clips:
            box = _clip_box(clip, film)
            touched = _contains(box, body.x, body.y) if body.r is None else _touches_circle(box, body.x, body.y, body.r)
            if touched:
                hits.append(_clip_facts(clip, film))
    first = hits[0] if hits else None
    return {
        "clip_id": first["clip_id"] if first else None,
        "tag": first["tag"] if first else None,
        "at": first["at"] if first else None,
        "facts": {
            "region": {"x": body.x, "y": body.y, "r": body.r},
            "hit": first,
            "overlapping": hits,
            "count": len(hits),
        },
    }


@router.post("/point")
def point_at_region_endpoint(body: PointBody) -> dict[str, Any]:
    return point_at_region(body)


@editors_router.post("/point")
def editors_point_at_region(body: PointBody) -> dict[str, Any]:
    return point_at_region(body)


@router.post("/film/timeline")
def film_timeline(body: FilmBody) -> dict[str, Any]:
    """Return a flat timeline strip: every clip with its time range and box, plus the working Timeline.

    ``timeline`` is the same film imported through :func:`film_to_timeline`, so the strip's
    stretch handles can post it straight to the timeline trim endpoint.
    """
    from ...core.film_html import film_to_timeline

    film = parse_film(body.html)
    clips: list[dict[str, Any]] = []
    for track_index, track in enumerate(film.tracks):
        for clip in track.clips:
            left, top, width, height = _clip_box(clip, film)
            end, duration = _clip_times(clip)
            clips.append(
                {
                    "track": track_index,
                    "clip_id": clip.clip_id,
                    "tag": clip.tag,
                    "src": clip.src,
                    "at": clip.at,
                    "end": end,
                    "duration": duration,
                    "left": left,
                    "top": top,
                    "width": width,
                    "height": height,
                }
            )
    return {
        "duration": film.duration(),
        "width": film.width,
        "height": film.height,
        "clips": clips,
        "timeline": film_to_timeline(body.html).model_dump(mode="json"),
    }
