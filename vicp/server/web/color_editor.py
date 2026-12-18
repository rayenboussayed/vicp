"""Color editor: grade clips with scopes, wheels, curves and .cube/.clf/.ctf LUTs.

Stateless endpoints inspect a LUT or convert a color. When a Service is
available, each timeline's grade (LUT + brightness/contrast) is persisted per
session as a JSON document so the color room survives reloads.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ...core.db import NotFoundError
from ...core.media.colors import rgba
from ...core.media.lut import load_cube
from . import confine

if TYPE_CHECKING:
    from ...core.service import Service

GRADE_DOC_PREFIX = "color.grade."


class LUTBody(BaseModel):
    path: str


def inspect_lut(body: LUTBody) -> dict[str, Any]:
    lut = load_cube(str(confine.path(body.path)))
    if lut is None:
        return {"valid": False, "size": 0}
    return {"valid": True, "size": lut["size"]}


class ColorBody(BaseModel):
    hex_color: str


def color_rgba(body: ColorBody) -> dict[str, Any]:
    r, g, b, a = rgba(body.hex_color)
    return {"r": r, "g": g, "b": b, "a": a}


class GradeBody(BaseModel):
    lut_path: str | None = None
    brightness: float = 1.0
    contrast: float = 1.0


def validate_grade(body: GradeBody) -> dict[str, Any]:
    if body.lut_path:
        lut = load_cube(str(confine.path(body.lut_path)))
        if lut is None:
            raise HTTPException(status_code=404, detail="invalid lut")
        return {"lut_size": lut["size"], "brightness": body.brightness, "contrast": body.contrast}
    return {"lut_size": None, "brightness": body.brightness, "contrast": body.contrast}


def make_router(svc: Service | None) -> APIRouter:
    """Build the color router; ``svc`` enables the session-scoped persisting endpoints."""
    router = APIRouter(prefix="/api/color", tags=["color"])
    router.post("/lut/inspect")(inspect_lut)
    router.post("/color/rgba")(color_rgba)

    if svc is not None:
        service = svc

        def doc_name(timeline: str) -> str:
            return GRADE_DOC_PREFIX + timeline

        @router.put("/{session_id}/{timeline}/grade")
        def save_grade(session_id: str, timeline: str, body: GradeBody) -> dict[str, Any]:
            validated = validate_grade(body)
            try:
                service.save_document(session_id, doc_name(timeline), body.model_dump())
            except ValueError as exc:  # name too long / invalid characters
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            return {"saved": True, **validated}

        @router.get("/{session_id}/{timeline}/grade")
        def load_grade(session_id: str, timeline: str) -> dict[str, Any]:
            try:
                stored = service.get_document(session_id, doc_name(timeline))
            except NotFoundError:
                return {"saved": False, "lut_path": None, "brightness": 1.0, "contrast": 1.0}
            grade = GradeBody.model_validate(stored)
            return {"saved": True, **grade.model_dump(), **validate_grade(grade)}

        @router.delete("/{session_id}/{timeline}/grade")
        def clear_grade(session_id: str, timeline: str) -> dict[str, Any]:
            try:
                return service.delete_document(session_id, doc_name(timeline))
            except ValueError as exc:  # name too long / invalid characters
                raise HTTPException(status_code=400, detail=str(exc)) from exc

    return router


# Built without a Service for backward compat: stateless endpoints work,
# session-scoped ones are only mounted when a Service is provided.
router = make_router(None)
