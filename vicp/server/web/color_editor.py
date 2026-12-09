"""Color editor: grade clips with scopes, wheels, curves and .cube/.clf/.ctf LUTs.

Backed by core/media/colors, core/media/lut, core/media/fx and core/color_scopes.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Response
from PIL import Image
from pydantic import BaseModel, Field

from ...core.media.colors import rgba
from ...core.media.lut import load_cube

router = APIRouter(prefix="/api/color", tags=["color"])

# The dashboard's colour surface lives under the editors namespace, like the
# other editor routers; the wheels grade needs image bytes back, not JSON.
editors_router = APIRouter(prefix="/api/editors/color", tags=["color"])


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


class WheelBody(BaseModel):
    hue: float = Field(default=0.0, ge=0.0, le=360.0)
    saturation: float = Field(default=0.0, ge=0.0, le=1.0)
    lift: float = Field(default=0.0, ge=-1.0, le=1.0)


class WheelsBody(BaseModel):
    path: str
    lift: WheelBody = Field(default_factory=WheelBody)
    gamma: WheelBody = Field(default_factory=WheelBody)
    gain: WheelBody = Field(default_factory=WheelBody)


@editors_router.post("/wheels")
def wheels_endpoint(body: WheelsBody) -> Response:
    """Grade the image at ``path`` with the three wheels and return it as a PNG."""
    from ...core.color_scopes import ColorWheel, apply_wheels

    if not Path(body.path).is_file():
        raise HTTPException(status_code=404, detail=f"image not found: {body.path}")
    with Image.open(body.path) as image:
        graded = apply_wheels(
            image,
            ColorWheel(hue=body.lift.hue, saturation=body.lift.saturation, lift=body.lift.lift),
            ColorWheel(hue=body.gamma.hue, saturation=body.gamma.saturation, lift=body.gamma.lift),
            ColorWheel(hue=body.gain.hue, saturation=body.gain.saturation, lift=body.gain.lift),
        )
    buffer = io.BytesIO()
    graded.save(buffer, format="PNG")
    return Response(content=buffer.getvalue(), media_type="image/png")
