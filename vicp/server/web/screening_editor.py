"""Screening editor: watch a film full-size, point at a moment/region, agent-aware.

Minimal JSON surface backed by core film + media inspection. Heavy rendering
stays in the job queue.
"""

from __future__ import annotations

import asyncio
import io
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any, Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from ...core.db import NotFoundError
from ...core.film.parser import parse_film

if TYPE_CHECKING:
    from ...core.schemas import Timeline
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
    # "circle" hits the ellipse inscribed in a clip's box (faces, radial callouts).
    shape: Literal["rect", "circle"] = "rect"


def _contains(left: float, top: float, width: float, height: float, x: float, y: float, shape: str) -> bool:
    if shape == "circle":
        if width <= 0 or height <= 0:
            return False
        cx, cy = left + width / 2, top + height / 2
        return ((x - cx) / (width / 2)) ** 2 + ((y - cy) / (height / 2)) ** 2 <= 1
    return left <= x <= left + width and top <= y <= top + height


def point_at_region(body: PointBody) -> dict[str, Any]:
    film = parse_film(body.html)
    fallback: dict[str, Any] | None = None
    for track in film.tracks:
        for clip in track.clips:
            left = clip.left if clip.left is not None else 0.0
            top = clip.top if clip.top is not None else 0.0
            width = clip.width if clip.width is not None else float(film.width)
            height = clip.height if clip.height is not None else float(film.height)
            if _contains(left, top, width, height, body.x, body.y, body.shape):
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


async def _mjpeg(
    svc: Service,
    session_id: str,
    timeline: str,
    tl: Timeline,
    start_f: int,
    end_f: int | None,
    width: int,
    fps: float,
    max_frames: int,
) -> AsyncIterator[bytes]:
    """Yield rendered frames as a multipart/x-mixed-replace stream (an ``<img>`` plays it)."""
    last = min(end_f if end_f is not None else tl.duration_f, start_f + max_frames, tl.duration_f)
    for frame in range(start_f, last):
        image = await asyncio.to_thread(svc.render_frame, session_id, timeline, frame)
        if width < image.width:
            image.thumbnail((width, width * image.height // image.width))
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, "JPEG", quality=80)
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.getvalue() + b"\r\n"
        await asyncio.sleep(1.0 / fps)
    yield b"--frame--\r\n"


def make_router(svc: Service | None) -> APIRouter:
    """Build the screening router; ``svc`` enables session-backed playback."""
    router = APIRouter(prefix="/api/screening", tags=["screening"])
    router.post("/film/inspect")(inspect_film)
    router.post("/point")(point_at_region)
    router.post("/film/timeline")(film_timeline)

    if svc is not None:
        service = svc

        @router.get("/play/{session_id}/{timeline}")
        async def play_timeline(
            session_id: str,
            timeline: str,
            width: int = 480,
            start_f: int = 0,
            end_f: int | None = None,
            fps: float = 12.0,
            max_frames: int = 120,
        ) -> StreamingResponse:
            """MJPEG playback of a stored timeline (bounded by max_frames, end_f and duration)."""
            try:
                tl = service.get_timeline(session_id, timeline)
            except NotFoundError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            width = min(max(width, 64), 1920)
            fps = min(max(fps, 1.0), 60.0)
            max_frames = min(max(max_frames, 1), 600)
            return StreamingResponse(
                _mjpeg(service, session_id, timeline, tl, max(start_f, 0), end_f, width, fps, max_frames),
                media_type="multipart/x-mixed-replace; boundary=frame",
            )

    return router


router = make_router(None)
