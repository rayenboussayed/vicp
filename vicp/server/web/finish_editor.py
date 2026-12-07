"""Finish editor: apply reframe, silence cut and audio mix to rendered videos."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel

from ...core.media.finish import apply_audio_mix, apply_reframe, apply_silence_cut
from ...core.reframe import plan_reframe
from ...core.silence_cutter import cut_plan

router = APIRouter(prefix="/api/finish", tags=["finish"])


class ReframeBody(BaseModel):
    input_path: str
    output_path: str
    src_width: int = 1920
    src_height: int = 1080
    dst_width: int = 1080
    dst_height: int = 1920


@router.post("/reframe")
def reframe(body: ReframeBody) -> dict[str, Any]:
    plan = plan_reframe(body.src_width, body.src_height, body.dst_width, body.dst_height)
    return apply_reframe(body.input_path, body.output_path, plan.ffmpeg_crop())


class SilenceBody(BaseModel):
    input_path: str
    output_path: str
    duration_s: float
    intervals: list[dict[str, float]] = []


@router.post("/silence-cut")
def silence_cut(body: SilenceBody) -> dict[str, Any]:
    if not body.duration_s:
        return {"ok": False, "error": "duration_s required"}
    ranges = cut_plan(body.intervals, body.duration_s)
    return apply_silence_cut(body.input_path, body.output_path, ranges)


class MixBody(BaseModel):
    input_path: str
    output_path: str
    tracks: list[dict[str, Any]]


@router.post("/audio-mix")
def audio_mix(body: MixBody) -> dict[str, Any]:
    resolved = [(str(t.get("path", "")), float(t.get("gain_db", 0.0))) for t in body.tracks]
    return apply_audio_mix(body.input_path, resolved, body.output_path)
