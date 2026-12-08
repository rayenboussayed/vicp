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


class TimelineBody(BaseModel):
    timeline: dict[str, Any]


def _edit_result(timeline: Any) -> dict[str, Any]:
    """Summary keys at the top level plus the full timeline, so the editor keeps editing the result.

    The summary drives the strip labels; the timeline is fed back into the next action and shown
    in the page's details panel.
    """
    from ...core.timeline_edit import summary

    return {**summary(timeline), "timeline": timeline.model_dump(mode="json")}


@router.post("/timeline/summary")
def timeline_summary(body: TimelineBody) -> dict[str, Any]:
    from ...core.schemas import Timeline

    return _edit_result(Timeline.model_validate(body.timeline))


class TrimBody(BaseModel):
    timeline: dict[str, Any]
    layer_id: str
    start_f: int
    end_f: int


@router.post("/timeline/trim")
def timeline_trim(body: TrimBody) -> dict[str, Any]:
    from ...core.schemas import Timeline
    from ...core.timeline_edit import trim

    return _edit_result(trim(Timeline.model_validate(body.timeline), body.layer_id, body.start_f, body.end_f))


class SplitBody(BaseModel):
    timeline: dict[str, Any]
    layer_id: str
    at_f: int


@router.post("/timeline/split")
def timeline_split(body: SplitBody) -> dict[str, Any]:
    from ...core.schemas import Timeline
    from ...core.timeline_edit import split

    return _edit_result(split(Timeline.model_validate(body.timeline), body.layer_id, body.at_f))


class ReorderBody(BaseModel):
    timeline: dict[str, Any]
    order: list[str]


@router.post("/timeline/reorder")
def timeline_reorder(body: ReorderBody) -> dict[str, Any]:
    from ...core.schemas import Timeline
    from ...core.timeline_edit import reorder

    return _edit_result(reorder(Timeline.model_validate(body.timeline), body.order))


class GainBody(BaseModel):
    timeline: dict[str, Any]
    index: int
    volume_db: float


@router.post("/timeline/audio-gain")
def timeline_gain(body: GainBody) -> dict[str, Any]:
    from ...core.schemas import Timeline
    from ...core.timeline_edit import set_audio_gain, summary

    return summary(set_audio_gain(Timeline.model_validate(body.timeline), body.index, body.volume_db))
