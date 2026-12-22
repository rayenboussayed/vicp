"""Editor + Backlot routes (Screening/Edit/Canvas/Color + living storyboard).

Minimal, dependency-light: expose JSON endpoints over the core modules so any
host (browser, agent, desktop) can drive the editors. Heavy rendering stays in
core/media and is invoked via the job queue.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ...core.film.parser import parse_film
from ...core.film.vtt import parse_vtt
from ...core.media.lut import load_cube
from ...core.profiles import PROFILES, get_profile
from ...core.qc import inspect_media, slideshow_risk_score
from . import confine

if TYPE_CHECKING:
    from ...core.service import Service

router = APIRouter(prefix="/api/editors", tags=["editors"])


class FilmBody(BaseModel):
    html: str


@router.post("/film/parse")
def parse_film_endpoint(body: FilmBody) -> dict[str, Any]:
    film = parse_film(body.html)
    return {
        "width": film.width,
        "height": film.height,
        "tracks": len(film.tracks),
        "duration": film.duration(),
        "clips": sum(len(t.clips) for t in film.tracks),
    }


@router.get("/profiles")
def list_profiles() -> list[dict[str, Any]]:
    return [{"name": p.name, "width": p.width, "height": p.height, "aspect": p.aspect} for p in PROFILES.values()]


@router.get("/profiles/{name}")
def get_profile_endpoint(name: str) -> dict[str, Any]:
    p = get_profile(name)
    if p is None:
        raise HTTPException(status_code=404, detail="unknown profile")
    return {"name": p.name, "width": p.width, "height": p.height, "fps": p.fps, "aspect": p.aspect, "codec": p.codec}


class MediaBody(BaseModel):
    path: str


@router.post("/media/inspect")
def inspect_media_endpoint(body: MediaBody) -> dict[str, Any]:
    return inspect_media(str(confine.path(body.path)))


class RiskBody(BaseModel):
    repetition: float = 0.0
    decorative_visuals: float = 0.0
    weak_motion: float = 0.0
    shot_intent: float = 0.0
    typography_overreliance: float = 0.0
    unsupported_cinematic_claims: float = 0.0


@router.post("/qc/slideshow-risk")
def slideshow_risk_endpoint(body: RiskBody) -> dict[str, Any]:
    r = slideshow_risk_score(**body.model_dump())
    return {"score": r.score, "level": r.level, "dimensions": r.dimensions}


class ReferenceBody(BaseModel):
    path: str
    topic: str = ""


class VTTBody(BaseModel):
    text: str


@router.post("/vtt/parse")
def parse_vtt_endpoint(body: VTTBody) -> dict[str, Any]:
    vtt = parse_vtt(body.text)
    return {"cues": [{"start": c.start, "end": c.end, "text": c.text, "words": c.words} for c in vtt.cues]}


class LUTBody(BaseModel):
    path: str


@router.post("/lut/load")
def lut_load_endpoint(body: LUTBody) -> dict[str, Any]:
    lut = load_cube(str(confine.path(body.path)))
    if lut is None:
        raise HTTPException(status_code=404, detail="invalid or missing .cube")
    return {"size": lut["size"]}


class PrecomposeBody(BaseModel):
    promise_type: str = "motion_led"
    motion_ratio: float = 0.0
    has_source: bool = False
    has_avatar: bool = False
    has_screen: bool = False
    slideshow_risk: dict[str, float] | None = None
    renderer_available: bool = True


@router.post("/qc/precompose-gate")
def precompose_gate_endpoint(body: PrecomposeBody) -> dict[str, Any]:
    from ...core.delivery_promise import PROMISES, PromiseType
    from ...core.precompose import precompose_gate

    try:
        promise = PROMISES[PromiseType(body.promise_type)]
    except (KeyError, ValueError):
        raise HTTPException(status_code=400, detail="unknown promise_type") from None
    r = precompose_gate(
        promise=promise,
        motion_ratio=body.motion_ratio,
        has_source=body.has_source,
        has_avatar=body.has_avatar,
        has_screen=body.has_screen,
        slideshow_risk=body.slideshow_risk,
        renderer_available=body.renderer_available,
    )
    return {"ok": r.ok, "blockers": r.blockers, "warnings": r.warnings}


class ProfileBody(BaseModel):
    name: str


@router.post("/profiles/inspect")
def profile_inspect_endpoint(body: ProfileBody) -> dict[str, Any]:
    from ...core.media_profiles import get_profile

    p = get_profile(body.name)
    if p is None:
        raise HTTPException(status_code=404, detail="unknown profile")
    return {
        "name": p.name,
        "width": p.width,
        "height": p.height,
        "fps": p.fps,
        "video_codec": p.video_codec,
        "audio_codec": p.audio_codec,
        "crf": p.crf,
        "pixel_format": p.pixel_format,
        "max_file_size_mb": p.max_file_size_mb,
        "max_duration_s": p.max_duration_s,
        "caption_format": p.caption_format,
        "ffmpeg_output_args": p.ffmpeg_output_args(),
    }


class EnhanceBody(BaseModel):
    path: str
    scale: int = 2
    threshold: int = 230
    output: str | None = None


@router.post("/enhance/upscale")
def upscale_endpoint(body: EnhanceBody) -> dict[str, Any]:
    from ...core.enhance import upscale

    source = str(confine.path(body.path))
    dest = str(confine.path(body.output)) if body.output else None
    return upscale(source, body.scale, dest)


@router.post("/enhance/remove-bg")
def remove_bg_endpoint(body: EnhanceBody) -> dict[str, Any]:
    from ...core.enhance import remove_background

    source = str(confine.path(body.path))
    dest = str(confine.path(body.output)) if body.output else None
    return remove_background(source, dest, body.threshold)


@router.post("/enhance/restore-face")
def restore_face_endpoint(body: EnhanceBody) -> dict[str, Any]:
    from ...core.enhance import restore_face

    source = str(confine.path(body.path))
    dest = str(confine.path(body.output)) if body.output else None
    return restore_face(source, dest)


class ScopeBody(BaseModel):
    path: str
    bins: int = 256
    size: int = 256


@router.post("/color/histogram")
def histogram_endpoint(body: ScopeBody) -> dict[str, Any]:
    from ...core.color_scopes import histogram

    h = histogram(str(confine.path(body.path)), body.bins)
    return {"bins": h.bins, "red": h.red, "green": h.green, "blue": h.blue}


@router.post("/color/waveform")
def waveform_endpoint(body: ScopeBody) -> dict[str, Any]:
    from ...core.color_scopes import waveform

    w = waveform(str(confine.path(body.path)), body.bins, body.size)
    return {"columns": w.columns, "rows": w.rows, "data": w.data}


@router.post("/color/vectorscope")
def vectorscope_endpoint(body: ScopeBody) -> dict[str, Any]:
    from ...core.color_scopes import vectorscope

    v = vectorscope(str(confine.path(body.path)), body.size)
    return {"size": v.size, "data": v.data}


class CurveBody(BaseModel):
    path: str
    output: str
    points: list[tuple[float, float]] = [(0.0, 0.0), (1.0, 1.0)]


@router.post("/color/curve")
def curve_endpoint(body: CurveBody) -> dict[str, Any]:
    from ...core.color_scopes import apply_curve

    return apply_curve(str(confine.path(body.path)), str(confine.path(body.output)), body.points)


class DetectBody(BaseModel):
    path: str
    threshold: float = 0.3


@router.post("/analysis/scenes")
def scenes_endpoint(body: DetectBody) -> dict[str, Any]:
    from ...core.scene_detect import detect_scenes

    r = detect_scenes(str(confine.path(body.path)), body.threshold)
    return {"count": r.count, "scenes": [{"start": s.start_s, "end": s.end_s} for s in r.scenes]}


class AudioBody(BaseModel):
    path: str
    silence_db: float = -35.0
    min_silence_s: float = 0.5


@router.post("/analysis/audio")
def audio_endpoint(body: AudioBody) -> dict[str, Any]:
    from ...core.audio_analysis import analyze_audio

    r = analyze_audio(str(confine.path(body.path)), silence_db=body.silence_db, min_silence_s=body.min_silence_s)
    return {
        "ok": r.ok,
        "lufs": r.lufs,
        "true_peak_db": r.true_peak_db,
        "lra": r.lra,
        "clipping": r.clipping,
        "silence_ratio": r.silence_ratio,
        "errors": r.errors,
    }


class StockBody(BaseModel):
    query: str
    media_type: str = "video"
    sources: list[str] | None = None


@router.post("/stock/search-plan")
def stock_search_endpoint(body: StockBody) -> dict[str, Any]:
    from ...core.stock_search import plan_search

    results = plan_search(body.query, body.media_type, body.sources)
    return {"queries": [{"source": r.source, "url": r.url, "media_type": r.media_type} for r in results]}


class PacingBody(BaseModel):
    shot_durations: list[float]


@router.post("/analysis/pacing")
def pacing_endpoint(body: PacingBody) -> dict[str, Any]:
    from ...core.pacing import analyze_pacing

    r = analyze_pacing(body.shot_durations)
    return {
        "shots": r.shots,
        "total_s": r.total_s,
        "avg_shot_s": r.avg_shot_s,
        "min_shot_s": r.min_shot_s,
        "max_shot_s": r.max_shot_s,
        "cuts_per_minute": r.cuts_per_minute,
        "rhythm": r.rhythm,
        "issues": r.issues,
    }


class ImageMetricsBody(BaseModel):
    path: str


@router.post("/analysis/image-metrics")
def image_metrics_endpoint(body: ImageMetricsBody) -> dict[str, Any]:
    from ...core.image_metrics import analyze_image

    m = analyze_image(str(confine.path(body.path)))
    return {
        "width": m.width,
        "height": m.height,
        "sharpness": m.sharpness,
        "brightness": m.brightness,
        "contrast": m.contrast,
        "colorfulness": m.colorfulness,
        "overexposed_ratio": m.overexposed_ratio,
        "underexposed_ratio": m.underexposed_ratio,
        "issues": m.issues,
    }


class BeatsBody(BaseModel):
    path: str


@router.post("/analysis/beats")
def beats_endpoint(body: BeatsBody) -> dict[str, Any]:
    from ...core.beats import detect_beats

    g = detect_beats(str(confine.path(body.path)))
    return {"bpm": g.bpm, "beats_s": g.beats_s, "confidence": g.confidence}


class CueBody(BaseModel):
    start_s: float
    end_s: float
    text: str


class SyncBody(BaseModel):
    cues: list[CueBody]


@router.post("/analysis/subtitle-sync")
def subtitle_sync_endpoint(body: SyncBody) -> dict[str, Any]:
    from ...core.subtitle_sync import Cue, check_sync

    cues = [Cue(c.start_s, c.end_s, c.text) for c in body.cues]
    r = check_sync(cues)
    return {
        "cues": r.cues,
        "ok": r.ok,
        "overlaps": r.overlaps,
        "too_short": r.too_short,
        "too_fast": r.too_fast,
        "gaps": r.gaps,
    }


class TranscriptBody(BaseModel):
    text: str


@router.post("/transcript/parse")
def transcript_parse_endpoint(body: TranscriptBody) -> dict[str, Any]:
    from ...core.transcript import parse_transcript, to_words

    cues = parse_transcript(body.text)
    return {
        "cues": [{"start_s": c.start_s, "end_s": c.end_s, "text": c.text} for c in cues],
        "words": [{"w": w.w, "start_s": w.start_s, "end_s": w.end_s} for w in to_words(cues)],
    }


class TranscriptExportBody(BaseModel):
    text: str


@router.post("/transcript/to-srt")
def transcript_srt_endpoint(body: TranscriptExportBody) -> dict[str, Any]:
    from ...core.transcript import parse_transcript, to_srt

    return {"srt": to_srt(parse_transcript(body.text))}


class CharacterBundleBody(BaseModel):
    design: dict[str, Any]
    rig: dict[str, Any]
    poses: dict[str, Any]
    actions: dict[str, Any]


@router.post("/character/bundle")
def character_bundle_endpoint(body: CharacterBundleBody) -> dict[str, Any]:
    from ...core.character import (
        Action,
        ActionTimeline,
        CharacterDesign,
        Pose,
        PoseLibrary,
        RigPart,
        RigPlan,
        build_character_bundle,
    )

    design = CharacterDesign(**body.design)
    rig = RigPlan(
        character_id=body.rig.get("character_id", design.id),
        parts=[RigPart(**p) for p in body.rig.get("parts", [])],
        constraints=body.rig.get("constraints", {}),
    )
    poses = PoseLibrary(
        character_id=body.poses.get("character_id", design.id),
        poses=[Pose(**p) for p in body.poses.get("poses", [])],
    )
    timeline = ActionTimeline(
        character_id=body.actions.get("character_id", design.id),
        actions=[Action(**a) for a in body.actions.get("actions", [])],
    )
    return build_character_bundle(design, rig, poses, timeline)


@router.get("/providers/contracts")
def provider_contracts_endpoint() -> dict[str, Any]:
    from ...core.provider_contracts import CONTRACTS, to_dict

    return {"providers": [to_dict(c) for c in CONTRACTS.values()]}


@router.get("/providers/{name}")
def provider_contract_endpoint(name: str) -> dict[str, Any]:
    from fastapi import HTTPException

    from ...core.provider_contracts import get_contract, to_dict

    c = get_contract(name)
    if c is None:
        raise HTTPException(status_code=404, detail="unknown provider")
    return to_dict(c)


@router.get("/gpu")
def gpu_endpoint() -> dict[str, Any]:
    from ...core.gpu import summary

    return summary()


class AvatarSceneBody(BaseModel):
    avatar: dict[str, Any]
    lip_sync: dict[str, Any]
    background: str | None = None
    captions: bool = True


class AvatarBundleBody(BaseModel):
    scenes: list[AvatarSceneBody]


@router.post("/avatar/bundle")
def avatar_bundle_endpoint(body: AvatarBundleBody) -> dict[str, Any]:
    from ...core.avatar import Avatar, AvatarScene, LipSyncPlan, build_avatar_bundle

    scenes = [
        AvatarScene(
            avatar=Avatar(**s.avatar),
            lip_sync=LipSyncPlan(**s.lip_sync),
            background=s.background,
            captions=s.captions,
        )
        for s in body.scenes
    ]
    return build_avatar_bundle(scenes)


class AvatarRenderBody(BaseModel):
    session_id: str
    image_asset: str
    audio_asset: str
    output: str | None = None
    backend: str | None = None
    fps: int = 24
    width: int | None = None
    height: int | None = None
    max_open: float = 0.35
    mouth_x: float = 0.5
    mouth_y: float = 0.72
    mouth_width: float = 0.32
    mouth_height: float = 0.14


def make_avatar_router(svc: Service) -> APIRouter:
    """Avatar routes that need the Service; the bundle endpoint above stays stateless."""
    avatar_router = APIRouter(prefix="/api/editors", tags=["editors"])

    @avatar_router.post("/avatar/render")
    def avatar_render_endpoint(body: AvatarRenderBody) -> dict[str, Any]:
        return svc.avatar_render(
            body.session_id,
            body.image_asset,
            body.audio_asset,
            body.output,
            body.backend,
            body.fps,
            body.width,
            body.height,
            body.max_open,
            body.mouth_x,
            body.mouth_y,
            body.mouth_width,
            body.mouth_height,
        )

    return avatar_router


class RemotionImportBody(BaseModel):
    session_id: str
    composition: dict[str, Any]
    name: str = "remotion"


class Scene3dSimulateBody(BaseModel):
    scene: dict[str, Any]
    t: float = 0.0
    width: int = 1920
    height: int = 1080


def make_physics_router(svc: Service) -> APIRouter:
    """Physics routes that need the Service (collision reports for 3D scenes)."""
    physics_router = APIRouter(prefix="/api/editors", tags=["editors"])

    @physics_router.post("/physics/simulate")
    def physics_simulate_endpoint(body: Scene3dSimulateBody) -> dict[str, Any]:
        return svc.scene3d_simulate(body.scene, body.t, body.width, body.height)

    return physics_router


def make_remotion_router(svc: Service) -> APIRouter:
    """Remotion composition import route (thin caller of the Service, per D-004)."""
    remotion_router = APIRouter(prefix="/api/editors", tags=["editors"])

    @remotion_router.post("/remotion/import")
    def remotion_import_endpoint(body: RemotionImportBody) -> dict[str, Any]:
        return svc.remotion_import(body.session_id, body.composition, body.name)

    return remotion_router


class StockSearchBody(BaseModel):
    query: str
    limit: int = 10


@router.post("/stock/search")
def stock_search_live_endpoint(body: StockSearchBody) -> dict[str, Any]:
    from ...core.stock_fetch import nasa_search, wikimedia_search

    hits = nasa_search(body.query, body.limit) + wikimedia_search(body.query, body.limit)
    return {
        "hits": [
            {"source": h.source, "title": h.title, "url": h.url, "thumb": h.thumb, "license": h.license} for h in hits
        ]
    }
