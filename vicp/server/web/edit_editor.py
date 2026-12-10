"""Full Edit editor: timeline, grade, subtitles, VO backed by core media.

Exposes JSON endpoints so the dashboard/agent can drive a non-linear edit
without touching the render queue directly. Heavy rendering is delegated to
the existing job queue via Service. The stateless endpoints take a timeline
in the request body and return a summary; the session-scoped endpoints under
``/timeline/{session_id}/{name}/...`` load the stored timeline through the
Service, apply the same core edit, and save it back so edits persist.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ...core.db import NotFoundError
from ...core.film.vtt import parse_vtt
from ...core.media.colors import rgba
from ...core.media.lut import load_cube

if TYPE_CHECKING:
    from ...core.schemas import Timeline
    from ...core.service import Service


class GradeBody(BaseModel):
    lut_path: str | None = None
    brightness: float = 1.0
    contrast: float = 1.0


def validate_grade(body: GradeBody) -> dict[str, Any]:
    if body.lut_path:
        lut = load_cube(body.lut_path)
        if lut is None:
            raise HTTPException(status_code=404, detail="invalid lut")
        return {"lut_size": lut["size"], "brightness": body.brightness, "contrast": body.contrast}
    return {"lut_size": None, "brightness": body.brightness, "contrast": body.contrast}


class VTTBody(BaseModel):
    text: str


def parse_captions(body: VTTBody) -> dict[str, Any]:
    vtt = parse_vtt(body.text)
    return {"cue_count": len(vtt.cues), "total_duration": round(vtt.cues[-1].end if vtt.cues else 0.0, 3)}


class ColorBody(BaseModel):
    hex_color: str


def color_rgba(body: ColorBody) -> dict[str, Any]:
    r, g, b, a = rgba(body.hex_color)
    return {"r": r, "g": g, "b": b, "a": a}


class TimelineBody(BaseModel):
    timeline: dict[str, Any]


def timeline_summary(body: TimelineBody) -> dict[str, Any]:
    from ...core.schemas import Timeline
    from ...core.timeline_edit import summary

    return summary(Timeline.model_validate(body.timeline))


class TrimBody(BaseModel):
    timeline: dict[str, Any]
    layer_id: str
    start_f: int
    end_f: int


def timeline_trim(body: TrimBody) -> dict[str, Any]:
    from ...core.schemas import Timeline
    from ...core.timeline_edit import summary, trim

    return summary(trim(Timeline.model_validate(body.timeline), body.layer_id, body.start_f, body.end_f))


class SplitBody(BaseModel):
    timeline: dict[str, Any]
    layer_id: str
    at_f: int


def timeline_split(body: SplitBody) -> dict[str, Any]:
    from ...core.schemas import Timeline
    from ...core.timeline_edit import split, summary

    return summary(split(Timeline.model_validate(body.timeline), body.layer_id, body.at_f))


class ReorderBody(BaseModel):
    timeline: dict[str, Any]
    order: list[str]


def timeline_reorder(body: ReorderBody) -> dict[str, Any]:
    from ...core.schemas import Timeline
    from ...core.timeline_edit import reorder, summary

    return summary(reorder(Timeline.model_validate(body.timeline), body.order))


class GainBody(BaseModel):
    timeline: dict[str, Any]
    index: int
    volume_db: float


def timeline_gain(body: GainBody) -> dict[str, Any]:
    from ...core.schemas import Timeline
    from ...core.timeline_edit import set_audio_gain, summary

    return summary(set_audio_gain(Timeline.model_validate(body.timeline), body.index, body.volume_db))


# Session-scoped bodies mirror the stateless ones minus the timeline, which
# comes from the stored session timeline instead of the request.
class SessionTrimBody(BaseModel):
    layer_id: str
    start_f: int
    end_f: int


class SessionSplitBody(BaseModel):
    layer_id: str
    at_f: int


class SessionReorderBody(BaseModel):
    order: list[str]


class SessionGainBody(BaseModel):
    index: int
    volume_db: float


class SessionSetEnabledBody(BaseModel):
    layer_id: str
    enabled: bool


def _persist_op(svc: Service, session_id: str, name: str, transform: Callable[[Timeline], Timeline]) -> dict[str, Any]:
    """Apply ``transform`` to the stored timeline, save it back, return timeline + summary."""
    from ...core.timeline_edit import summary

    try:
        edited = transform(svc.get_timeline(session_id, name))
        svc.save_timeline(session_id, name, edited)
    except NotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"timeline": edited.model_dump(mode="json"), "summary": summary(edited)}


def make_router(svc: Service | None) -> APIRouter:
    """Build the edit router; ``svc`` enables the session-scoped persisting endpoints.

    Routes carry full paths on a prefix-less router so the session routes can
    mount under both ``/api/editors`` and this editor's ``/api/edit`` prefix.
    """
    from ...core.timeline_edit import reorder, set_audio_gain, set_enabled, split, trim

    router = APIRouter(tags=["edit"])
    router.post("/api/edit/grade/validate")(validate_grade)
    router.post("/api/edit/captions/parse")(parse_captions)
    router.post("/api/edit/color/rgba")(color_rgba)
    router.post("/api/edit/timeline/summary")(timeline_summary)
    router.post("/api/edit/timeline/trim")(timeline_trim)
    router.post("/api/edit/timeline/split")(timeline_split)
    router.post("/api/edit/timeline/reorder")(timeline_reorder)
    router.post("/api/edit/timeline/audio-gain")(timeline_gain)

    if svc is not None:
        service = svc

        def session_trim(session_id: str, name: str, body: SessionTrimBody) -> dict[str, Any]:
            return _persist_op(service, session_id, name, lambda tl: trim(tl, body.layer_id, body.start_f, body.end_f))

        def session_split(session_id: str, name: str, body: SessionSplitBody) -> dict[str, Any]:
            return _persist_op(service, session_id, name, lambda tl: split(tl, body.layer_id, body.at_f))

        def session_reorder(session_id: str, name: str, body: SessionReorderBody) -> dict[str, Any]:
            return _persist_op(service, session_id, name, lambda tl: reorder(tl, body.order))

        def session_gain(session_id: str, name: str, body: SessionGainBody) -> dict[str, Any]:
            return _persist_op(service, session_id, name, lambda tl: set_audio_gain(tl, body.index, body.volume_db))

        def session_set_enabled(session_id: str, name: str, body: SessionSetEnabledBody) -> dict[str, Any]:
            return _persist_op(service, session_id, name, lambda tl: set_enabled(tl, body.layer_id, body.enabled))

        for prefix in ("/api/editors", "/api/edit"):
            router.post(prefix + "/timeline/{session_id}/{name}/trim")(session_trim)
            router.post(prefix + "/timeline/{session_id}/{name}/split")(session_split)
            router.post(prefix + "/timeline/{session_id}/{name}/reorder")(session_reorder)
            router.post(prefix + "/timeline/{session_id}/{name}/audio-gain")(session_gain)
            router.post(prefix + "/timeline/{session_id}/{name}/set-enabled")(session_set_enabled)

    return router


# Built without a Service for backward compat: stateless endpoints work,
# session-scoped ones are only mounted when a Service is provided.
router = make_router(None)
