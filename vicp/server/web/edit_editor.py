"""Full Edit editor: timeline, grade, subtitles, VO backed by core media.

Exposes JSON endpoints so the dashboard/agent can drive a non-linear edit
without touching the render queue directly. Heavy rendering is delegated to
the existing job queue via Service.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, ValidationError

from ...core.film.vtt import parse_vtt
from ...core.media.colors import rgba
from ...core.media.lut import load_cube

if TYPE_CHECKING:
    from ...core.schemas import Timeline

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


def _apply_timeline_edit(timeline: dict[str, Any], edit: Callable[[Timeline], Timeline]) -> dict[str, Any]:
    """Validate the posted timeline, run one edit, and return its summary plus the new timeline.

    Bad input becomes a 4xx: an unknown layer is a 404; a malformed timeline, a refused value or
    a schema error is a 422 with the field and reason in the detail.
    """
    from ...core.schemas import Timeline

    try:
        return _edit_result(edit(Timeline.model_validate(timeline)))
    except ValidationError as exc:
        detail = "; ".join(f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}" for error in exc.errors())
        raise HTTPException(status_code=422, detail=detail or str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"layer {exc.args[0]!r} not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/timeline/summary")
def timeline_summary(body: TimelineBody) -> dict[str, Any]:
    return _apply_timeline_edit(body.timeline, lambda tl: tl)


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


class ClipGainBody(BaseModel):
    timeline: dict[str, Any]
    layer_id: str
    gain: float = Field(allow_inf_nan=False, description="Linear source gain, clamped to 0..2")


@router.post("/timeline/gain")
def timeline_clip_gain(body: ClipGainBody) -> dict[str, Any]:
    from ...core.timeline_edit import set_source_gain

    return _apply_timeline_edit(body.timeline, lambda tl: set_source_gain(tl, body.layer_id, body.gain))


class SpeedBody(BaseModel):
    timeline: dict[str, Any]
    layer_id: str
    speed: float = Field(allow_inf_nan=False, description="Playback speed, 0.1..100")


@router.post("/timeline/speed")
def timeline_speed(body: SpeedBody) -> dict[str, Any]:
    from ...core.timeline_edit import set_speed

    return _apply_timeline_edit(body.timeline, lambda tl: set_speed(tl, body.layer_id, body.speed))


class FadeBody(BaseModel):
    timeline: dict[str, Any]
    layer_id: str
    fade_in_s: float | None = Field(None, ge=0, allow_inf_nan=False)
    fade_out_s: float | None = Field(None, ge=0, allow_inf_nan=False)


@router.post("/timeline/fade")
def timeline_fade(body: FadeBody) -> dict[str, Any]:
    from ...core.timeline_edit import set_fades

    if body.fade_in_s is None and body.fade_out_s is None:
        raise HTTPException(status_code=422, detail="fade_in_s or fade_out_s is required")
    return _apply_timeline_edit(body.timeline, lambda tl: set_fades(tl, body.layer_id, body.fade_in_s, body.fade_out_s))


class ImportBody(BaseModel):
    format: str = Field(description="Timeline file format: 'edl' or 'fcpxml'")
    text: str
    fps: float | None = Field(None, gt=0, allow_inf_nan=False, description="EDL frame rate; defaults to 30")


@router.post("/timeline/import")
def timeline_import(body: ImportBody) -> dict[str, Any]:
    from ...core.interchange import from_edl, from_fcpxml

    fmt = body.format.strip().lower()
    if fmt not in ("edl", "fcpxml"):
        raise HTTPException(status_code=422, detail=f"unknown format {body.format!r}: use 'edl' or 'fcpxml'")
    try:
        if fmt == "edl":
            timeline = from_edl(body.text, fps=30.0 if body.fps is None else body.fps)
        else:
            timeline = from_fcpxml(body.text)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _edit_result(timeline)


class CropBody(BaseModel):
    timeline: dict[str, Any]
    layer_id: str = Field(min_length=1, description="Layer to place inside the crop box")
    x: float = Field(ge=0, allow_inf_nan=False, description="Left edge of the crop, pixels")
    y: float = Field(ge=0, allow_inf_nan=False, description="Top edge of the crop, pixels")
    w: float = Field(gt=0, allow_inf_nan=False, description="Crop width, pixels")
    h: float = Field(gt=0, allow_inf_nan=False, description="Crop height, pixels")


@router.post("/timeline/crop")
def timeline_crop(body: CropBody) -> dict[str, Any]:
    """Crop the selected layer into a pixel rectangle of the frame (its transform box)."""
    from ...core.timeline_edit import crop_to_box

    return _apply_timeline_edit(
        body.timeline, lambda tl: crop_to_box(tl, body.layer_id, body.x, body.y, body.w, body.h)
    )


class GradeActionBody(BaseModel):
    timeline: dict[str, Any]
    lut_path: str = Field(min_length=1, max_length=400, description="LUT file (.cube/.ctf/.clf)")
    layer_id: str | None = Field(None, description="Layer the grade targets; must exist when given")
    brightness: float = Field(1.0, ge=0, allow_inf_nan=False)
    contrast: float = Field(1.0, ge=0, allow_inf_nan=False)


@router.post("/timeline/grade")
def timeline_grade(body: GradeActionBody) -> dict[str, Any]:
    """Validate a look/LUT and store it on the timeline, where the render applies it.

    The LUT path lives in :attr:`~vicp.core.schemas.Timeline.grade`; the picture is
    graded with :func:`~vicp.core.color_grade.apply_lut` after it renders. Only the
    LUT is applied: ``brightness`` and ``contrast`` are validated and echoed back as
    editor metadata.
    """
    from ...core.timeline_edit import set_grade

    try:
        lut = load_cube(body.lut_path)
    except (OSError, ValueError):  # an unreadable path or an embedded NUL byte is an invalid LUT too
        lut = None
    if lut is None:
        raise HTTPException(status_code=404, detail=f"invalid lut {body.lut_path!r}")
    result = _apply_timeline_edit(body.timeline, lambda tl: set_grade(tl, body.lut_path))
    if body.layer_id is not None and not any(layer["id"] == body.layer_id for layer in result["layers"]):
        raise HTTPException(status_code=404, detail=f"layer {body.layer_id!r} not found")
    result["grade"] = {
        "lut_path": body.lut_path,
        "lut_size": lut["size"],
        "brightness": body.brightness,
        "contrast": body.contrast,
        "layer_id": body.layer_id,
        "stored": "timeline",
    }
    return result


class CaptionsEditBody(BaseModel):
    timeline: dict[str, Any]
    text: str = Field(min_length=1, max_length=100_000, description="SRT (or WebVTT) caption text")
    apply: bool = Field(True, description="Replace the timeline captions; false only validates")


@router.post("/timeline/captions")
def timeline_captions(body: CaptionsEditBody) -> dict[str, Any]:
    """Parse and validate SRT text, then replace the timeline captions with its words."""
    from ...core.caption_edit import from_srt, validate
    from ...core.schemas import Word
    from ...core.timeline_edit import replace_captions
    from ...core.transcript_edit import words_from_cues

    cues = from_srt(body.text)
    if not cues:
        raise HTTPException(status_code=422, detail="text: no SRT cues found")
    problems = validate(cues)
    if problems:
        raise HTTPException(status_code=422, detail="text: " + "; ".join(problems))
    words = [
        Word(w=span.text, start=span.start_s, end=span.end_s)
        for span in words_from_cues([(cue.start_s, cue.end_s, cue.text) for cue in cues])
    ]
    result = _apply_timeline_edit(body.timeline, lambda tl: replace_captions(tl, words) if body.apply else tl)
    result["captions"] = {"cue_count": len(cues), "word_count": len(words), "applied": body.apply}
    return result


class VoiceoverBody(BaseModel):
    timeline: dict[str, Any]
    path: str = Field(min_length=1, max_length=200, description="Voiceover audio asset name or file path")
    volume_db: float = Field(0.0, ge=-60, le=24, allow_inf_nan=False)
    start_f: int = Field(0, ge=0)


@router.post("/timeline/vo")
def timeline_voiceover(body: VoiceoverBody) -> dict[str, Any]:
    """Attach a voiceover audio path to the timeline as a voice :class:`AudioTrack`."""
    from ...core.schemas import AudioTrack
    from ...core.timeline_edit import append_audio

    path = body.path.strip()
    if not path:
        raise HTTPException(status_code=422, detail="path: must not be blank")
    track = AudioTrack(asset=path, start_f=body.start_f, role="voice", volume_db=body.volume_db)
    return _apply_timeline_edit(body.timeline, lambda tl: append_audio(tl, track))
