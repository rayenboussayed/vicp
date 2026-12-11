"""Finish editor: apply reframe, silence cut and audio mix to rendered videos.

The stateless endpoints take server-side paths (legacy CLI-style calls). When
a Service is available, session-scoped endpoints operate on session assets and
save their outputs back into the session.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastapi import APIRouter
from pydantic import BaseModel

from ...core.media.finish import apply_audio_mix, apply_reframe, apply_silence_cut
from ...core.reframe import plan_reframe
from ...core.silence_cutter import cut_plan

if TYPE_CHECKING:
    from ...core.service import Service


class ReframeBody(BaseModel):
    input_path: str
    output_path: str
    src_width: int = 1920
    src_height: int = 1080
    dst_width: int = 1080
    dst_height: int = 1920


def reframe(body: ReframeBody) -> dict[str, Any]:
    plan = plan_reframe(body.src_width, body.src_height, body.dst_width, body.dst_height)
    return apply_reframe(body.input_path, body.output_path, plan.ffmpeg_crop())


class SilenceBody(BaseModel):
    input_path: str
    output_path: str
    duration_s: float
    intervals: list[dict[str, float]] = []


def silence_cut(body: SilenceBody) -> dict[str, Any]:
    if not body.duration_s:
        return {"ok": False, "error": "duration_s required"}
    ranges = cut_plan(body.intervals, body.duration_s)
    return apply_silence_cut(body.input_path, body.output_path, ranges)


class MixBody(BaseModel):
    input_path: str
    output_path: str
    tracks: list[dict[str, Any]]


def audio_mix(body: MixBody) -> dict[str, Any]:
    resolved = [(str(t.get("path", "")), float(t.get("gain_db", 0.0))) for t in body.tracks]
    return apply_audio_mix(body.input_path, resolved, body.output_path)


class SessionReframeBody(BaseModel):
    asset: str
    output: str = "reframed.mp4"
    dst_width: int = 1080
    dst_height: int = 1920


class SessionSilenceBody(BaseModel):
    asset: str
    output: str = "silence-cut.mp4"


class SessionMixBody(BaseModel):
    video: str
    output: str = "mixed.mp4"
    tracks: list[dict[str, Any]] = []


def make_router(svc: Service | None) -> APIRouter:
    """Build the finish router; ``svc`` enables the session-scoped persisting endpoints."""
    router = APIRouter(prefix="/api/finish", tags=["finish"])
    router.post("/reframe")(reframe)
    router.post("/silence-cut")(silence_cut)
    router.post("/audio-mix")(audio_mix)

    if svc is not None:
        service = svc

        @router.post("/{session_id}/reframe")
        def session_reframe(session_id: str, body: SessionReframeBody) -> dict[str, Any]:
            return service.finish_reframe(session_id, body.asset, body.dst_width, body.dst_height, body.output)

        @router.post("/{session_id}/silence-cut")
        def session_silence_cut(session_id: str, body: SessionSilenceBody) -> dict[str, Any]:
            return service.finish_silence_cut(session_id, body.asset, body.output)

        @router.post("/{session_id}/audio-mix")
        def session_audio_mix(session_id: str, body: SessionMixBody) -> dict[str, Any]:
            return service.finish_audio_mix(session_id, body.video, body.tracks, body.output)

    return router


# Built without a Service for backward compat: stateless endpoints work,
# session-scoped ones are only mounted when a Service is provided.
router = make_router(None)
