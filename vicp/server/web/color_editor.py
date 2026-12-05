"""Color editor: grade clips with scopes, wheels, curves and .cube/.clf/.ctf LUTs.

Backed by core/media/colors, core/media/lut and core/media/fx.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel

from ...core.media.colors import rgba
from ...core.media.lut import load_cube

router = APIRouter(prefix="/api/color", tags=["color"])


class LUTBody(BaseModel):
    path: str


@router.post("/lut/inspect")
def inspect_lut(body: LUTBody) -> dict[str, Any]:
    lut = load_cube(body.path)
    if lut is None:
        return {"valid": False, "size": 0}
    return {"valid": True, "size": lut["size"]}


class ColorBody(BaseModel):
    hex_color: str


@router.post("/color/rgba")
def color_rgba(body: ColorBody) -> dict[str, Any]:
    r, g, b, a = rgba(body.hex_color)
    return {"r": r, "g": g, "b": b, "a": a}
