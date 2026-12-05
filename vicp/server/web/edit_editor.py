"""Full Edit editor: timeline, grade, subtitles, VO backed by core media.

Exposes JSON endpoints so the dashboard/agent can drive a non-linear edit
without touching the render queue directly. Heavy rendering is delegated to
the existing job queue via Service.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ...core.film.vtt import parse_vtt
from ...core.media.colors import rgba
from ...core.media.lut import load_cube

router = APIRouter(prefix="/api/edit", tags=["edit"])


class GradeBody(BaseModel):
    lut_path: str | None = None
    brightness: float = 1.0
    contrast: float = 1.0


@router.post("/grade/validate")
def validate_grade(body: GradeBody) -> dict[str, Any]:
    if body.lut_path:
        lut = load_cube(body.lut_path)
        if lut is None:
            raise HTTPException(status_code=404, detail="invalid lut")
        return {"lut_size": lut["size"], "brightness": body.brightness, "contrast": body.contrast}
    return {"lut_size": None, "brightness": body.brightness, "contrast": body.contrast}


class VTTBody(BaseModel):
    text: str


@router.post("/captions/parse")
def parse_captions(body: VTTBody) -> dict[str, Any]:
    vtt = parse_vtt(body.text)
    return {"cue_count": len(vtt.cues), "total_duration": round(vtt.cues[-1].end if vtt.cues else 0.0, 3)}


class ColorBody(BaseModel):
    hex_color: str


@router.post("/color/rgba")
def color_rgba(body: ColorBody) -> dict[str, Any]:
    r, g, b, a = rgba(body.hex_color)
    return {"r": r, "g": g, "b": b, "a": a}
