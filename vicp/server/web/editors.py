"""Editor + Backlot routes (Screening/Edit/Canvas/Color + living storyboard).

Minimal, dependency-light: expose JSON endpoints over the core modules so any
host (browser, agent, desktop) can drive the editors. Heavy rendering stays in
core/media and is invoked via the job queue.
"""

from __future__ import annotations

import ast
import asyncio
import base64
import html
import io
import json
import os
import posixpath
import re
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote, urlsplit, urlunsplit

import httpx
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, ValidationError, field_validator

from ...core.config import Settings
from ...core.film.parser import parse_film
from ...core.film.vtt import parse_vtt
from ...core.media.lut import LUT_EXTENSIONS, load_cube
from ...core.plugin_manifest import PAGE_SUFFIXES
from ...core.plugin_runtime import (
    connectors_state,
    find_service,
    registry_state,
    run_entry,
    services_state,
    shared_registry,
)
from ...core.profiles import PROFILES, get_profile
from ...core.qc import inspect_media, slideshow_risk_score
from ...core.service import Service
from ...core.storyboard_gate import GateStatus, GateStore, StoryboardGate, approve, gate_blocks, reject

router = APIRouter(prefix="/api/editors", tags=["editors"])

# Host routes outside the /api/editors namespace: workbench pages are opened directly
# in a browser tab, not called as dashboard JSON.
plugin_router = APIRouter(tags=["plugins"])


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


@router.get("/profiles/list")
def profiles_list_endpoint() -> dict[str, Any]:
    from ...core.profile_list import list_profiles

    return {"profiles": list_profiles()}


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
    return inspect_media(body.path)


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
    lut = load_cube(body.path)
    if lut is None:
        raise HTTPException(status_code=404, detail="invalid or missing .cube")
    return {"size": lut["size"]}


def _luts_dir() -> Path:
    """The LUT library folder: ``VICP_LUTS_DIR`` when set, else the repo's ``assets/luts``."""
    override = os.environ.get("VICP_LUTS_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    return Path(__file__).resolve().parents[3] / "assets" / "luts"


@router.get("/color/luts")
def color_luts_endpoint() -> list[dict[str, Any]]:
    """Every LUT file (.cube/.ctf/.clf) in the library folder, sorted by name.

    A missing folder is an empty library, not an error. Each entry carries the
    display ``name``, the absolute ``path`` the grading endpoints take, and the
    file's ``size_bytes``.
    """
    directory = _luts_dir()
    if not directory.is_dir():
        return []
    entries: list[dict[str, Any]] = []
    for path in sorted(directory.iterdir(), key=lambda p: p.name):
        suffix = path.suffix.lower()
        if suffix not in LUT_EXTENSIONS or not path.is_file():
            continue
        try:
            size_bytes = path.stat().st_size
        except OSError:  # the file vanished between listing and stat
            continue
        entries.append({"name": path.name, "path": str(path), "size_bytes": size_bytes})
    return entries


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

    return upscale(body.path, body.scale, body.output)


@router.post("/enhance/remove-bg")
def remove_bg_endpoint(body: EnhanceBody) -> dict[str, Any]:
    from ...core.enhance import remove_background

    return remove_background(body.path, body.output, body.threshold)


@router.post("/enhance/restore-face")
def restore_face_endpoint(body: EnhanceBody) -> dict[str, Any]:
    from ...core.enhance import restore_face

    return restore_face(body.path, body.output)


class ScopeBody(BaseModel):
    path: str
    bins: int = 256
    size: int = 256


@router.post("/color/histogram")
def histogram_endpoint(body: ScopeBody) -> dict[str, Any]:
    from ...core.color_scopes import histogram

    h = histogram(body.path, body.bins)
    return {"bins": h.bins, "red": h.red, "green": h.green, "blue": h.blue}


@router.post("/color/waveform")
def waveform_endpoint(body: ScopeBody) -> dict[str, Any]:
    from ...core.color_scopes import waveform

    w = waveform(body.path, body.bins, body.size)
    return {"columns": w.columns, "rows": w.rows, "data": w.data}


@router.post("/color/vectorscope")
def vectorscope_endpoint(body: ScopeBody) -> dict[str, Any]:
    from ...core.color_scopes import vectorscope

    v = vectorscope(body.path, body.size)
    return {"size": v.size, "data": v.data}


class CurveBody(BaseModel):
    path: str
    output: str
    points: list[tuple[float, float]] = [(0.0, 0.0), (1.0, 1.0)]


@router.post("/color/curve")
def curve_endpoint(body: CurveBody) -> dict[str, Any]:
    from ...core.color_scopes import apply_curve

    return apply_curve(body.path, body.output, body.points)


class DetectBody(BaseModel):
    path: str
    threshold: float = 0.3


@router.post("/analysis/scenes")
def scenes_endpoint(body: DetectBody) -> dict[str, Any]:
    from ...core.scene_detect import detect_scenes

    r = detect_scenes(body.path, body.threshold)
    return {"count": r.count, "scenes": [{"start": s.start_s, "end": s.end_s} for s in r.scenes]}


class AudioBody(BaseModel):
    path: str
    silence_db: float = -35.0
    min_silence_s: float = 0.5


@router.post("/analysis/audio")
def audio_endpoint(body: AudioBody) -> dict[str, Any]:
    from ...core.audio_analysis import analyze_audio

    r = analyze_audio(body.path, silence_db=body.silence_db, min_silence_s=body.min_silence_s)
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

    m = analyze_image(body.path)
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

    g = detect_beats(body.path)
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


class StockFetchBody(BaseModel):
    url: str
    dest: str
    max_bytes: int = 200 * 1024 * 1024


@router.post("/stock/download")
def stock_download_endpoint(body: StockFetchBody) -> dict[str, Any]:
    from ...core.stock_fetch import download

    return download(body.url, body.dest, body.max_bytes)


class StockSearchBody(BaseModel):
    query: str
    limit: int = 10


@router.post("/stock/search")
def stock_search_live_endpoint(body: StockSearchBody) -> dict[str, Any]:
    from ...core.stock_fetch import search_all

    hits = search_all(body.query, body.limit)
    return {
        "hits": [
            {"source": h.source, "title": h.title, "url": h.url, "thumb": h.thumb, "license": h.license} for h in hits
        ]
    }


class StoryboardBody(BaseModel):
    topic: str
    lines: list[str]
    words_per_second: float = 2.5


@router.post("/storyboard/generate")
def storyboard_endpoint(body: StoryboardBody) -> dict[str, Any]:
    from ...core.storyboard import generate_storyboard, to_dict

    return to_dict(generate_storyboard(body.topic, body.lines, body.words_per_second))


@router.get("/library/productions")
def library_productions_endpoint(root: str) -> dict[str, Any]:
    """Every production on disk under *root*, most recently updated first."""
    from ...core.library_view import scan_library, sort_by_recent, to_dict

    path = Path(root)
    if not root.strip() or not path.is_dir():
        raise HTTPException(status_code=404, detail="library root not found")
    entries = sort_by_recent(scan_library(str(path)))
    return {"root": str(path), "count": len(entries), "entries": to_dict(entries)}


class LibraryRenameBody(BaseModel):
    root: str
    old_name: str
    new_name: str


class LibraryDeleteBody(BaseModel):
    root: str
    name: str
    confirm: bool = False


def _library_error(exc: Exception) -> HTTPException:
    """A library path error as HTTP: a missing thing is 404, an unsafe request is 400."""
    return HTTPException(status_code=404 if isinstance(exc, FileNotFoundError) else 400, detail=str(exc))


@router.post("/library/rename")
def library_rename_endpoint(body: LibraryRenameBody) -> dict[str, Any]:
    """Rename one production folder; the new name must be free and stay inside the root."""
    from ...core.library_view import rename_production

    try:
        target = rename_production(body.root, body.old_name, body.new_name)
    except (FileNotFoundError, ValueError) as exc:
        raise _library_error(exc) from None
    return {"ok": True, "old_name": body.old_name, "name": body.new_name, "path": str(target)}


@router.post("/library/delete")
def library_delete_endpoint(body: LibraryDeleteBody) -> dict[str, Any]:
    """Delete one production folder after an explicit confirmation."""
    from ...core.library_view import delete_production

    try:
        target = delete_production(body.root, body.name, confirm=body.confirm)
    except (FileNotFoundError, ValueError) as exc:
        raise _library_error(exc) from None
    return {"ok": True, "deleted": True, "name": body.name, "path": str(target)}


@router.get("/library/open")
def library_open_endpoint(root: str, name: str) -> dict[str, Any]:
    """The project's page URL (its film.html) when the production has one."""
    from ...core.library_view import film_path

    try:
        page = film_path(root, name)
    except (FileNotFoundError, ValueError) as exc:
        raise _library_error(exc) from None
    url = f"/api/editors/library/film?root={quote(root)}&name={quote(name)}"
    return {"project": name, "path": str(page.parent), "film": str(page), "url": url}


@router.get("/library/film")
def library_film_endpoint(root: str, name: str) -> FileResponse:
    """Serve a production's film.html, sandboxed so it cannot script the dashboard origin."""
    from ...core.library_view import film_path

    try:
        page = film_path(root, name)
    except (FileNotFoundError, ValueError) as exc:
        raise _library_error(exc) from None
    return FileResponse(page, media_type="text/html", headers={"Content-Security-Policy": "sandbox allow-scripts"})


@router.get("/library/typography")
def typography_endpoint() -> dict[str, Any]:
    from ...core.typography import ANIMATIONS

    return {"animations": [a.__dict__ for a in ANIMATIONS.values()]}


@router.get("/library/transitions")
def transitions_endpoint() -> dict[str, Any]:
    from ...core.transition_lib import TRANSITIONS

    return {"transitions": [t.__dict__ for t in TRANSITIONS.values()]}


@router.get("/library/templates")
def templates_endpoint() -> dict[str, Any]:
    from ...core.templates import TEMPLATES

    return {"templates": [t.__dict__ for t in TEMPLATES.values()]}


@router.get("/library/sound-packs")
def sound_packs_endpoint() -> dict[str, Any]:
    from ...core.sound_design import PACKS

    return {"packs": {name: [c.__dict__ for c in cues] for name, cues in PACKS.items()}}


class TemplateFillBody(BaseModel):
    template: str
    fills: dict[str, str]


@router.post("/library/template/instantiate")
def template_instantiate_endpoint(body: TemplateFillBody) -> dict[str, Any]:
    from fastapi import HTTPException

    from ...core.templates import instantiate

    try:
        return instantiate(body.template, body.fills)
    except KeyError:
        raise HTTPException(status_code=404, detail="unknown template") from None
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


@router.get("/library/logo-reveals")
def logo_reveals_endpoint() -> dict[str, Any]:
    from ...core.logo_anim import REVEALS

    return {"reveals": [r.__dict__ for r in REVEALS.values()]}


@router.get("/library/caption-styles")
def caption_styles_endpoint() -> dict[str, Any]:
    from ...core.caption_styles import STYLES

    return {"styles": [s.__dict__ for s in STYLES.values()]}


@router.get("/library/palettes")
def palettes_endpoint() -> dict[str, Any]:
    from ...core.palettes import PALETTES, to_css_vars

    return {"palettes": {name: to_css_vars(p) for name, p in PALETTES.items()}}


@router.get("/library/routes")
def routes_endpoint() -> dict[str, Any]:
    from ...core.routing import ROUTES

    return {"routes": [r.__dict__ for r in ROUTES.values()]}


class BundleBody(BaseModel):
    entries: list[dict[str, Any]]
    manifest: dict[str, Any]
    out_zip: str


@router.post("/bundle/build")
def bundle_build_endpoint(body: BundleBody) -> dict[str, Any]:
    from ...core.bundle import BundleEntry, build_bundle

    entries = [BundleEntry(**e) for e in body.entries]
    return build_bundle(entries, body.manifest, body.out_zip)


class BundlePathBody(BaseModel):
    zip_path: str


@router.post("/bundle/manifest")
def bundle_manifest_endpoint(body: BundlePathBody) -> dict[str, Any]:
    from ...core.bundle import read_manifest

    return {"manifest": read_manifest(body.zip_path)}


@router.get("/library/layouts")
def layouts_endpoint() -> dict[str, Any]:
    from ...core.layouts import LAYOUTS

    return {
        "layouts": [
            {"name": lay.name, "description": lay.description, "boxes": {k: b.__dict__ for k, b in lay.boxes.items()}}
            for lay in LAYOUTS.values()
        ]
    }


class DuckingBody(BaseModel):
    voice_segments: list[tuple[float, float]]
    music_gain_db: float = -18.0
    total_s: float
    depth_db: float = -12.0
    attack_s: float = 0.05
    release_s: float = 0.35
    hold_s: float = 0.0


@router.post("/audio/ducking-plan")
def ducking_plan_endpoint(body: DuckingBody) -> dict[str, Any]:
    from ...core.ducking import DuckConfig, ffmpeg_sidechain_filter, plan_ducking

    cfg = DuckConfig(depth_db=body.depth_db, attack_s=body.attack_s, release_s=body.release_s, hold_s=body.hold_s)
    return {
        "points": plan_ducking(body.voice_segments, body.music_gain_db, cfg, body.total_s),
        "filter": ffmpeg_sidechain_filter(cfg),
    }


class ThumbnailBody(BaseModel):
    duration_s: float
    scenes: list[tuple[float, float]] | None = None
    n: int = 5


@router.post("/thumbnails/plan")
def thumbnails_plan_endpoint(body: ThumbnailBody) -> dict[str, Any]:
    from ...core.thumbnails import plan_thumbnail

    plan = plan_thumbnail(body.duration_s, body.scenes, body.n)
    return {"candidates": plan.candidate_times, "chosen_s": plan.chosen_s, "score": plan.score, "reason": plan.reason}


_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff", ".avif"}


class TimelineThumbnailsBody(BaseModel):
    asset: str
    times_s: list[float] = []
    width: int = 96


def _png_data_uri(frame_path: Path, width: int) -> str | None:
    """A ``data:image/png;base64`` URI of *frame_path* scaled to *width*, or ``None`` when unreadable."""
    from PIL import Image

    try:
        with Image.open(frame_path) as img:
            thumb = img.convert("RGBA")
    except OSError:
        return None
    thumb.thumbnail((width, width * 4))
    buffer = io.BytesIO()
    thumb.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


@router.post("/timeline/thumbnails")
def timeline_thumbnails_endpoint(body: TimelineThumbnailsBody) -> list[dict[str, Any]]:
    """Filmstrip stills of *asset* at *times_s*, each as ``{"t": seconds, "uri": data-uri-png}``.

    The strip on the Edit page is decoration: a missing file returns ``[]``, and a time past
    the clip's end or a failing ffmpeg only drops that one thumbnail, never the request.
    Image assets have a single frame, so they are always sampled at zero.
    """
    path = Path(body.asset).expanduser()
    if not path.is_file():
        return []
    from ...core.frame_inspect import extract_frame

    ffmpeg = Settings().ffmpeg
    still = path.suffix.lower() in _IMAGE_SUFFIXES
    thumbs: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="vicp-thumbs-") as tmp:
        for i, at_s in enumerate((body.times_s or [0.0])[:24]):
            frame = Path(tmp) / f"thumb_{i:02d}.png"
            try:
                extract_frame(str(path), 0.0 if still else max(0.0, at_s), str(frame), ffmpeg)
            except RuntimeError:
                continue
            uri = _png_data_uri(frame, body.width) if frame.is_file() else None
            if uri is not None:
                thumbs.append({"t": at_s, "uri": uri})
    return thumbs


class ChaptersBody(BaseModel):
    cues: list[tuple[float, float, str]]
    min_gap_s: float = 30.0


@router.post("/publish/chapters")
def chapters_endpoint(body: ChaptersBody) -> dict[str, Any]:
    from ...core.chapters import build_chapters, youtube_timestamps

    chapters = build_chapters(body.cues, body.min_gap_s)
    return {
        "chapters": [{"start_s": c.start_s, "title": c.title} for c in chapters],
        "youtube": youtube_timestamps(chapters),
    }


class MetadataBody(BaseModel):
    topic: str
    summary: str
    platform: str = "youtube"
    max_tags: int = 8


@router.post("/publish/metadata")
def metadata_endpoint(body: MetadataBody) -> dict[str, Any]:
    from ...core.metadata import build_metadata, to_dict, validate_metadata

    meta = build_metadata(body.topic, body.summary, body.platform, body.max_tags)
    return {"metadata": to_dict(meta), "errors": validate_metadata(meta, body.platform)}


class LoudnessBody(BaseModel):
    name: str


@router.post("/publish/loudness")
def loudness_endpoint(body: LoudnessBody) -> dict[str, Any]:
    from fastapi import HTTPException

    from ...core.loudness import get_profile, loudnorm_filter

    p = get_profile(body.name)
    if p is None:
        raise HTTPException(status_code=404, detail="unknown profile")
    return {
        "name": p.name,
        "target_lufs": p.target_lufs,
        "true_peak_db": p.true_peak_db,
        "lra": p.lra,
        "filter": loudnorm_filter(p),
    }


class WatermarkBody(BaseModel):
    image_path: str
    position: str = "bottom_right"
    opacity: float = 1.0
    scale: float = 0.15
    margin_px: int = 24
    width: int = 1920
    height: int = 1080


@router.post("/watermark/args")
def watermark_endpoint(body: WatermarkBody) -> dict[str, Any]:
    from ...core.watermark import Watermark, ffmpeg_args, validate

    wm = Watermark(
        image_path=body.image_path,
        position=body.position,  # type: ignore[arg-type]
        opacity=body.opacity,
        scale=body.scale,
        margin_px=body.margin_px,
    )
    return {"errors": validate(wm), "args": ffmpeg_args(wm, body.width, body.height)}


class ColorMatchBody(BaseModel):
    src: list[tuple[int, int, int]]
    ref: list[tuple[int, int, int]]


@router.post("/color/match")
def color_match_endpoint(body: ColorMatchBody) -> dict[str, Any]:
    from ...core.color_match import ffmpeg_colorbalance, match_gains, stats_from_pixels, summarize

    gains = match_gains(stats_from_pixels(body.src), stats_from_pixels(body.ref))
    return {"gains": gains, "filter": ffmpeg_colorbalance(gains), "summary": summarize(gains)}


class LocalizeBody(BaseModel):
    source_lang: str
    target_langs: list[str]
    dub: bool = True
    subtitle_formats: list[str] | None = None


@router.post("/localize/plan")
def localize_plan_endpoint(body: LocalizeBody) -> dict[str, Any]:
    from ...core.localize import plan_localization

    plan = plan_localization(body.source_lang, body.target_langs, dub=body.dub, subtitle_formats=body.subtitle_formats)
    return {"plan": plan.__dict__}


@router.get("/localize/locales")
def locales_endpoint() -> dict[str, Any]:
    from ...core.localize import LOCALES

    return {"locales": {k: v.__dict__ for k, v in LOCALES.items()}}


class RenderReportBody(BaseModel):
    path: str
    expected_duration_s: float | None = None
    expected_fps: float | None = None
    has_subtitles: bool = False


@router.post("/render/report")
def render_report_endpoint(body: RenderReportBody) -> dict[str, Any]:
    from ...core.render_report import build_report, to_dict

    r = build_report(
        body.path,
        expected_duration_s=body.expected_duration_s,
        expected_fps=body.expected_fps,
        has_subtitles=body.has_subtitles,
    )
    return to_dict(r)


class ShotListBody(BaseModel):
    text: str


@router.post("/storyboard/shot-list")
def shot_list_endpoint(body: ShotListBody) -> dict[str, Any]:
    from ...core.shot_list import parse_shot_list, to_markdown, total_duration

    shots = parse_shot_list(body.text)
    return {
        "shots": [s.__dict__ for s in shots],
        "markdown": to_markdown(shots),
        "total_duration": total_duration(shots),
    }


_STORYBOARD_GATES_DIR = "storyboard_gates"


def _gate_store() -> GateStore:
    """Storyboard gates live under the service data directory (``VICP_DATA_DIR``)."""
    return GateStore(Settings().data_dir / _STORYBOARD_GATES_DIR)


def _gate_payload(gate: StoryboardGate) -> dict[str, Any]:
    """A gate as a JSON-ready dict, with ``status`` as a plain string."""
    payload = asdict(gate)
    payload["status"] = str(gate.status)
    return payload


class StoryboardGateBody(BaseModel):
    scene_id: str
    status: str | None = None
    contact_sheet_path: str | None = None
    takes: list[str] | None = None
    prompts: list[str] | None = None
    per_asset_cost: dict[str, float] | None = None
    quality_scores: dict[str, float] | None = None


@router.get("/storyboard/gates")
def storyboard_gates_endpoint() -> dict[str, Any]:
    """Every scene gate, plus the scene ids an asset stage must not generate yet."""
    store = _gate_store()
    gates = sorted(store.list(), key=lambda gate: gate.scene_id)
    return {
        "gates": [_gate_payload(gate) for gate in gates],
        "count": len(gates),
        "blocked": gate_blocks([gate.scene_id for gate in gates], store),
    }


@router.post("/storyboard/gates")
def storyboard_gate_upsert_endpoint(body: StoryboardGateBody) -> dict[str, Any]:
    """Create or update one scene's gate: contact sheet, takes, prompts, cost, quality."""
    store = _gate_store()
    gate = store.get(body.scene_id) or StoryboardGate(scene_id=body.scene_id)
    if body.status is not None:
        try:
            gate.status = GateStatus(body.status)
        except ValueError:
            raise HTTPException(status_code=400, detail="unknown gate status") from None
    if body.contact_sheet_path is not None:
        gate.contact_sheet_path = body.contact_sheet_path
    if body.takes is not None:
        gate.takes = body.takes
    if body.prompts is not None:
        gate.prompts = body.prompts
    if body.per_asset_cost is not None:
        gate.per_asset_cost = body.per_asset_cost
    if body.quality_scores is not None:
        gate.quality_scores = body.quality_scores
    gate.updated_at = time.time()
    store.upsert(gate)
    return _gate_payload(gate)


class StoryboardGateDecisionBody(BaseModel):
    scene_id: str
    reason: str = ""


@router.post("/storyboard/gates/approve")
def storyboard_gate_approve_endpoint(body: StoryboardGateDecisionBody) -> dict[str, Any]:
    """Approve one scene's gate; ``reason`` names the approver (``approved_by``)."""
    store = _gate_store()
    gate = store.get(body.scene_id)
    if gate is None:
        raise HTTPException(status_code=404, detail="unknown scene gate")
    store.upsert(approve(gate, by=body.reason or "user"))
    return _gate_payload(gate)


@router.post("/storyboard/gates/reject")
def storyboard_gate_reject_endpoint(body: StoryboardGateDecisionBody) -> dict[str, Any]:
    """Reject one scene's gate with *reason*; the asset stage reports it back."""
    store = _gate_store()
    gate = store.get(body.scene_id)
    if gate is None:
        raise HTTPException(status_code=404, detail="unknown scene gate")
    store.upsert(reject(gate, reason=body.reason))
    return _gate_payload(gate)


class PublishLogBody(BaseModel):
    platform: str
    title: str
    url: str = ""
    status: str = "queued"
    error: str = ""


@router.post("/publish/log")
def publish_log_endpoint(body: PublishLogBody) -> dict[str, Any]:
    from pathlib import Path

    from ...core.publish_log import PublishEntry, PublishLog

    log = PublishLog(Path("/tmp/vicp-publish.json"))  # noqa: S108
    entry = PublishEntry(platform=body.platform, title=body.title, url=body.url, status=body.status, error=body.error)
    log.append(entry)
    return {"count": log.count(), "entries": log.read()}


class VersionDiffBody(BaseModel):
    old_files: list[str]
    new_files: list[str]


@router.post("/versions/diff")
def version_diff_endpoint(body: VersionDiffBody) -> dict[str, Any]:
    from ...core.version_diff import diff_versions, summarize

    d = diff_versions(body.old_files, body.new_files)
    return {
        "added": d.added,
        "removed": d.removed,
        "changed": d.changed,
        "unchanged": d.unchanged,
        "summary": summarize(d),
    }


_VERSIONS_ROOT = "/tmp/vicp-versions"  # noqa: S108


class VersionRestoreBody(BaseModel):
    version_id: str
    root: str = _VERSIONS_ROOT


class VersionMergeBody(BaseModel):
    base: dict[str, Any]
    ours: dict[str, Any]
    theirs: dict[str, Any]


@router.get("/versions/list")
def version_list_endpoint(root: str = _VERSIONS_ROOT) -> dict[str, Any]:
    from ...core.version_history import VersionStore, list_versions

    versions = list_versions(VersionStore(Path(root)))
    return {"versions": versions, "count": len(versions)}


@router.post("/versions/restore")
def version_restore_endpoint(body: VersionRestoreBody) -> dict[str, Any]:
    from ...core.version_history import VersionStore, restore_version

    try:
        restored = restore_version(VersionStore(Path(body.root)), body.version_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="unknown version") from exc
    return {"ok": True, "version": restored}


@router.post("/versions/merge")
def version_merge_endpoint(body: VersionMergeBody) -> dict[str, Any]:
    from ...core.version_history import merge3

    merged, conflicts = merge3(body.base, body.ours, body.theirs)
    return {"merged": merged, "conflicts": conflicts}


class FilmHtmlBody(BaseModel):
    html: str


class FilmImportBody(BaseModel):
    html: str
    fps: int = 30


@router.post("/film/html/import")
def film_html_import_endpoint(body: FilmImportBody) -> dict[str, Any]:
    """Import a film.html into a Timeline: layer count, frame size, duration and the import errors."""
    from ...core.film_html import film_to_timeline, validate_timeline_import

    timeline = film_to_timeline(body.html, fps=body.fps)
    return {
        "layers": len(timeline.layers),
        "duration_f": timeline.duration_f,
        "width": timeline.width,
        "height": timeline.height,
        "errors": validate_timeline_import(timeline),
    }


@router.post("/film/html/parse")
def film_html_parse_endpoint(body: FilmHtmlBody) -> dict[str, Any]:
    from ...core.film_html import parse_film_html

    return parse_film_html(body.html)


@router.post("/film/html/overrides")
def film_html_overrides_endpoint(body: FilmHtmlBody) -> dict[str, Any]:
    from ...core.film_html import extract_overrides

    return extract_overrides(body.html)


class ScoringBody(BaseModel):
    provider: str
    dims: dict[str, float]
    weights: dict[str, float] | None = None


@router.post("/scoring/score")
def scoring_endpoint(body: ScoringBody) -> dict[str, Any]:
    from ...core.scoring import ScoreWeights, explain, score_provider

    w = ScoreWeights(**body.weights) if body.weights else None
    s = score_provider(body.provider, body.dims, w)
    return {"provider": s.provider, "total": s.total, "explanation": explain(s), "score": s.__dict__}


class SelectorsBody(BaseModel):
    capability: str
    available: list[str]
    user_pref: str | None = None


@router.post("/selectors/select")
def selectors_select_endpoint(body: SelectorsBody) -> dict[str, Any]:
    from ...core.selectors import select

    return {"selected": select(body.capability, body.available, user_pref=body.user_pref)}


@router.get("/selectors/capabilities")
def selectors_capabilities_endpoint() -> dict[str, Any]:
    from ...core.selectors import list_capabilities

    return {"capabilities": list_capabilities()}


class BudgetModesBody(BaseModel):
    mode: str
    spent_usd: float
    budget_usd: float
    action_cost_usd: float


@router.post("/budget/modes/decide")
def budget_modes_endpoint(body: BudgetModesBody) -> dict[str, Any]:
    from ...core.budget_modes import decide, mode_from_str

    d = decide(mode_from_str(body.mode), body.spent_usd, body.budget_usd, body.action_cost_usd)
    return d.__dict__


class SlideshowRiskBody(BaseModel):
    dims: dict[str, float]


@router.post("/risk/slideshow")
def slideshow_risk_score_endpoint(body: SlideshowRiskBody) -> dict[str, Any]:
    from ...core.slideshow_risk import score, to_dict

    return to_dict(score(body.dims))


class CostLogBody(BaseModel):
    provider: str
    capability: str
    amount_usd: float
    note: str = ""


@router.post("/cost/log")
def cost_log_endpoint(body: CostLogBody) -> dict[str, Any]:
    from pathlib import Path

    from ...core.cost_log import CostEntry, CostLog

    log = CostLog(Path("/tmp/vicp-costlog.json"))  # noqa: S108
    entry = CostEntry(provider=body.provider, capability=body.capability, amount_usd=body.amount_usd, note=body.note)
    log.append(entry)
    return {"total_usd": log.total_usd(), "by_provider": log.by_provider(), "by_capability": log.by_capability()}


class RuntimeLockBody(BaseModel):
    runtime: str
    locked_by: str = "system"


@router.post("/runtime/lock")
def runtime_lock_endpoint(body: RuntimeLockBody) -> dict[str, Any]:
    from pathlib import Path

    from ...core.runtime_lock import RuntimeLockStore

    store = RuntimeLockStore(Path("/tmp/vicp-runtime.json"))  # noqa: S108
    lock = store.lock(body.runtime, body.locked_by)
    return lock.__dict__


@router.get("/runtime/lock")
def runtime_lock_get_endpoint() -> dict[str, Any]:
    from pathlib import Path

    from ...core.runtime_lock import RuntimeLockStore

    store = RuntimeLockStore(Path("/tmp/vicp-runtime.json"))  # noqa: S108
    lock = store.get()
    return {"locked": store.is_locked(), "lock": (lock.__dict__ if lock else None)}


class ProfileListQuery(BaseModel):
    name: str


@router.post("/profiles/get")
def profiles_get_endpoint(body: ProfileListQuery) -> dict[str, Any]:
    from ...core.profile_list import get_profile

    p = get_profile(body.name)
    return {"profile": (p.__dict__ if p else None)}


class EnvKeysBody(BaseModel):
    text: str
    required: list[str] | None = None


@router.post("/env/parse")
def env_parse_endpoint(body: EnvKeysBody) -> dict[str, Any]:
    from ...core.env_keys import parse_env, validate_required

    env = parse_env(body.text)
    return {"env": env, "missing": (validate_required(env, body.required) if body.required else [])}


class EditorStateBody(BaseModel):
    duration_f: int = 300
    frame: int | None = None
    rate: float | None = None


@router.post("/state/transport")
def editor_state_transport(body: EditorStateBody, action: str = "play") -> dict[str, Any]:
    from ...core.editor_state import new_state, pause, play, seek, set_rate, to_dict

    state = new_state(body.duration_f)
    match action:
        case "play":
            state = play(state)
        case "pause":
            state = pause(state)
        case "seek":
            state = seek(state, body.frame or 0)
        case "rate":
            from fastapi import HTTPException

            if body.rate is not None and body.rate <= 0:
                raise HTTPException(status_code=422, detail="rate must be > 0")
            state = set_rate(state, 1.0 if body.rate is None else body.rate)
    return to_dict(state)


class EditorSelectionBody(BaseModel):
    layer_ids: list[str] | None = None
    clip_ids: list[str] | None = None
    scene_id: str | None = None
    duration_f: int = 300


@router.post("/state/select")
def editor_state_select(body: EditorSelectionBody) -> dict[str, Any]:
    from ...core.editor_state import new_state, select, to_dict

    state = select(new_state(body.duration_f), layer_ids=body.layer_ids, clip_ids=body.clip_ids, scene_id=body.scene_id)
    return to_dict(state)


class SceneBody(BaseModel):
    scene_id: str
    label: str = ""
    start_s: float = 0.0
    end_s: float = 0.0
    clip_ids: list[str] = []


class ScenesBody(BaseModel):
    scenes: list[SceneBody] = []


# Process-local scene list for the editor pages: there is no project store, so the
# Screening page keeps the scenes it mirrors from the loaded film timeline here.
_SCENES: list[SceneBody] = []


@router.get("/state/scenes")
def editor_state_scenes() -> dict[str, Any]:
    return {"scenes": [scene.model_dump() for scene in _SCENES]}


@router.post("/state/scenes")
def editor_state_scenes_set(body: ScenesBody) -> dict[str, Any]:
    _SCENES[:] = body.scenes
    return {"scenes": [scene.model_dump() for scene in _SCENES]}


@router.get("/preview/stats")
def preview_stats_endpoint(request: Request, session_id: str) -> dict[str, int]:
    """Previewer counters for the session's current timeline (zeros when it never previewed).

    Same payload as the MCP ``preview_stats`` tool: ``hits`` growing between two
    identical previews proves the preview ring survived across calls.
    """
    service: Service = request.app.state.service
    return service.preview_stats(session_id)


@router.get("/preview/frame")
def preview_frame_endpoint(
    request: Request,
    session_id: str,
    frame: int = Query(0, ge=0),
    width: int = Query(640, ge=64, le=3840),
    timeline: str = "main",
) -> Response:
    """One PNG frame of a stored timeline, for the Screening page's preview player.

    Same bounds as the MCP ``preview_frame`` tool (frame >= 0, width 64..3840);
    an unknown session or timeline is a 404 through the app's NotFoundError handler.
    """
    service: Service = request.app.state.service
    return Response(content=service.preview_frame(session_id, timeline, frame, width), media_type="image/png")


class ChromaKeyBody(BaseModel):
    color: tuple[int, int, int] = (0, 255, 0)
    similarity: float = 0.1
    blend: float = 0.1
    despill: float = 0.5


@router.post("/key/chroma")
def chroma_key_endpoint(body: ChromaKeyBody) -> dict[str, Any]:
    from ...core.chroma_key import ffmpeg_filter, plan, to_dict

    p = plan(color=body.color, similarity=body.similarity, blend=body.blend, despill=body.despill)
    return {"filter": ffmpeg_filter(p), "plan": to_dict(p)}


class BeautyBody(BaseModel):
    smoothing: float = 0.4
    sharpen: float = 0.2
    brightness: float = 0.0
    warmth: float = 0.0


@router.post("/beauty/filter")
def beauty_endpoint(body: BeautyBody) -> dict[str, Any]:
    from ...core.beauty import ffmpeg_filter, plan

    p = plan(smoothing=body.smoothing, sharpen=body.sharpen, brightness=body.brightness, warmth=body.warmth)
    return {"filter": ffmpeg_filter(p)}


class ProxyBody(BaseModel):
    source_width: int
    source_height: int
    preset: str = "half"


@router.post("/proxy/plan")
def proxy_endpoint(body: ProxyBody) -> dict[str, Any]:
    from ...core.proxy_media import plan as proxy_plan
    from ...core.proxy_media import to_dict

    return to_dict(proxy_plan(body.source_width, body.source_height, body.preset))


class MulticamBody(BaseModel):
    angles: list[dict[str, Any]]
    duration_s: float
    switch_every_s: float = 8.0


@router.post("/multicam/plan")
def multicam_endpoint(body: MulticamBody) -> dict[str, Any]:
    from ...core.multicam import Angle, plan_switches, to_dict, validate

    angles = [
        Angle(
            name=str(a.get("name", "")),
            offset_s=float(a.get("offset_s", 0.0)),
            duration_s=float(a.get("duration_s", body.duration_s)),
        )
        for a in body.angles
    ]
    plan = plan_switches(angles, body.duration_s, body.switch_every_s)
    return {**to_dict(plan), "errors": validate(plan)}


class FaceTrackBody(BaseModel):
    detections: list[list[dict[str, float]]]


@router.post("/faces/track")
def face_track_endpoint(body: FaceTrackBody) -> dict[str, Any]:
    from ...core.face_tracking import Box, to_dict, track_faces

    detections = [
        [
            Box(x=d.get("x", 0.0), y=d.get("y", 0.0), w=d.get("w", 0.0), h=d.get("h", 0.0), score=d.get("score", 1.0))
            for d in frame
        ]
        for frame in body.detections
    ]
    return {"tracks": to_dict(track_faces(detections))}


class PluginBody(BaseModel):
    directory: str


@router.post("/plugins/discover")
def plugin_discover_endpoint(body: PluginBody) -> dict[str, Any]:
    from ...core.plugin_manifest import discover, to_dict

    return {"plugins": [to_dict(m) for m in discover(body.directory)]}


@router.get("/plugins/list")
def plugin_list_endpoint(directory: str = "") -> dict[str, Any]:
    """Every valid plugin manifest under ``directory``; a missing directory is an empty list."""
    from ...core.plugin_manifest import discover, to_dict

    if not directory.strip():
        return {"plugins": []}
    return {"plugins": [to_dict(m) for m in discover(directory)]}


@router.get("/plugins/detail")
def plugin_detail_endpoint(directory: str = "", name: str = "") -> dict[str, Any]:
    """One plugin manifest plus the resolved path of its entry file."""
    from ...core.plugin_manifest import discover_entries, to_dict

    if directory.strip() and name.strip():
        for manifest, entry_path in discover_entries(directory):
            if manifest.name == name:
                return {"plugin": to_dict(manifest), "entry": str(entry_path)}
    raise HTTPException(status_code=404, detail="plugin not found")


# Process-local plugin runtime registry (like the Screening scenes above): a plugin loaded
# from this page stays addressable for the life of the server process, and the MCP tools
# share the same registry.
_PLUGIN_REGISTRY = shared_registry()


def _plugin_runtime_state() -> dict[str, Any]:
    """The runtime registry as the Plugins page and the MCP tools read it."""
    return registry_state(_PLUGIN_REGISTRY)


class PluginRuntimeLoadBody(BaseModel):
    directory: str
    sandboxed: bool = True


class PluginRuntimeUnloadBody(BaseModel):
    name: str


@router.post("/plugins/runtime/load")
def plugin_runtime_load_endpoint(body: PluginRuntimeLoadBody) -> dict[str, Any]:
    """Load every plugin under ``directory``; a broken plugin is reported, never raised."""
    loaded = _PLUGIN_REGISTRY.load(body.directory, sandboxed=body.sandboxed)
    return {
        "directory": body.directory,
        "loaded": [plugin.manifest.name for plugin in loaded],
        **_plugin_runtime_state(),
    }


@router.get("/plugins/runtime/list")
def plugin_runtime_list_endpoint() -> dict[str, Any]:
    """The current runtime registry: per-kind summary and every loaded plugin with its errors."""
    return _plugin_runtime_state()


@router.post("/plugins/runtime/unload")
def plugin_runtime_unload_endpoint(body: PluginRuntimeUnloadBody) -> dict[str, Any]:
    """Unload one entry name or a whole plugin and return the updated registry."""
    removed = _PLUGIN_REGISTRY.unload(body.name)
    return {"name": body.name, "removed": removed, **_plugin_runtime_state()}


@router.get("/plugins/services")
def plugin_services_endpoint() -> dict[str, Any]:
    """Services the loaded plugins declare, each with its models and whether its key is configured."""
    return {"services": services_state(_PLUGIN_REGISTRY)}


@router.get("/plugins/connectors")
def plugin_connectors_endpoint() -> dict[str, Any]:
    """Connectors the loaded plugins declare, each with its target and operations."""
    return {"connectors": connectors_state(_PLUGIN_REGISTRY)}


# The confined proxy in front of a declared service (OpenFilm audit rows #29-#31): a service
# is metadata until something can call it. Requests only ever reach base_url + a relative
# path, carry the service's key as a Bearer header, and never return that key.
_SERVICE_METHODS = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE"})
_SERVICE_TIMEOUT_S = 30.0

#: Injectable httpx transport for the service proxy; tests set it, production leaves it ``None``.
_SERVICE_TRANSPORT: httpx.BaseTransport | None = None


class ServiceRequestBody(BaseModel):
    """One proxied service call: which service, where, how and with what JSON payload."""

    name: str
    path: str
    method: str = "GET"
    payload: dict[str, Any] = {}

    @field_validator("name", "path")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("must not be blank")
        return stripped

    @field_validator("method")
    @classmethod
    def _known_method(cls, value: str) -> str:
        method = value.strip().upper()
        if method not in _SERVICE_METHODS:
            raise ValueError(f"must be one of {', '.join(sorted(_SERVICE_METHODS))}")
        return method


def _service_url(base_url: str, path: str) -> str:
    """Join a client-supplied path onto a service's base URL, refusing anything that escapes it.

    The path must be relative: an absolute URL (or a host-only form like ``//host/x``) is
    refused, as is any ``..`` segment - raw or percent-encoded, so an upstream that decodes
    once cannot be walked out of the base - and both the raw and the decoded join are
    checked to still live under the base URL's own path.

    Raises:
        HTTPException: 400 when the base URL is not http(s) or the path is unsafe.
    """
    base = urlsplit(base_url.strip())
    if base.scheme not in ("http", "https") or not base.netloc:
        raise HTTPException(status_code=400, detail=f"service base_url is not an http(s) URL: {base_url!r}")
    target = urlsplit(path.strip())
    if target.scheme or target.netloc:
        raise HTTPException(status_code=400, detail="path must be relative to the service base URL")
    decoded = unquote(target.path)
    segments = [segment for segment in decoded.replace("\\", "/").split("/") if segment not in ("", ".")]
    base_path = posixpath.normpath(base.path or "/").rstrip("/")
    joined = posixpath.normpath(f"{base_path}/{decoded.lstrip('/')}")
    if base_path and joined != base_path and not joined.startswith(base_path + "/"):
        raise HTTPException(status_code=400, detail="path escapes the service base URL")
    if any(segment == ".." for segment in segments):
        raise HTTPException(status_code=400, detail="path must not contain '..'")
    joined = posixpath.normpath(f"{base_path}/{target.path.lstrip('/')}")
    return urlunsplit((base.scheme, base.netloc, joined, target.query, ""))


def _redact_secret(value: Any, secret: str) -> Any:
    """``value`` with every occurrence of the non-empty ``secret`` replaced, walking JSON containers."""
    if isinstance(value, str):
        return value.replace(secret, "[redacted]")
    if isinstance(value, list):
        return [_redact_secret(item, secret) for item in value]
    if isinstance(value, dict):
        return {key: _redact_secret(item, secret) for key, item in value.items()}
    return value


@router.post("/plugins/services/request")
def plugin_service_request_endpoint(body: ServiceRequestBody) -> JSONResponse:
    """Forward one request to a declared plugin service, confined to its base URL.

    The service must declare ``api_key_env`` (set to a non-empty value in the
    environment) and ``base_url``. The key only travels as a Bearer header and is
    redacted from everything returned. The upstream answer comes back as
    ``{status, json | text}``; an upstream HTTP error also mirrors its status on
    this response, and a transport failure is a 502.
    """
    descriptor = find_service(_PLUGIN_REGISTRY, body.name)
    if descriptor is None:
        raise HTTPException(status_code=404, detail=f"unknown service {body.name!r}")
    if not descriptor.api_key_env:
        raise HTTPException(status_code=400, detail=f"service {body.name!r} declares no api_key_env")
    api_key = os.environ.get(descriptor.api_key_env, "")
    if not api_key:
        raise HTTPException(
            status_code=400,
            detail=f"service {body.name!r} is not configured: set {descriptor.api_key_env}",
        )
    if not descriptor.base_url:
        raise HTTPException(status_code=400, detail=f"service {body.name!r} declares no base_url")
    url = _service_url(descriptor.base_url, body.path)
    headers = {"Authorization": f"Bearer {api_key}"}
    try:
        with httpx.Client(transport=_SERVICE_TRANSPORT, timeout=_SERVICE_TIMEOUT_S) as http:
            if body.method == "GET":
                params = {
                    key: value if isinstance(value, str | int | float | bool) else json.dumps(value)
                    for key, value in body.payload.items()
                }
                response = http.get(url, params=params or None, headers=headers)
            else:
                response = http.request(body.method, url, json=body.payload, headers=headers)
    except httpx.HTTPError as exc:
        detail = str(exc).replace(api_key, "[redacted]")
        raise HTTPException(status_code=502, detail=f"service request failed: {detail}") from None
    result: dict[str, Any] = {"status": response.status_code}
    try:
        result["json"] = _redact_secret(response.json(), api_key)
    except ValueError:
        result["text"] = response.text.replace(api_key, "[redacted]")
    return JSONResponse(status_code=response.status_code if response.is_error else 200, content=result)


@router.get("/plugins/services/{name}/models")
def plugin_service_models_endpoint(name: str) -> dict[str, Any]:
    """The models a declared service offers, in declaration order."""
    descriptor = find_service(_PLUGIN_REGISTRY, name)
    if descriptor is None:
        raise HTTPException(status_code=404, detail=f"unknown service {name!r}")
    return {"name": descriptor.name, "models": list(descriptor.models)}


#: CSP for workbench pages: their own scripts may run, but in an opaque origin that
#: cannot read the dashboard's cookies, DOM or same-origin storage.
WORKBENCH_CSP = "sandbox allow-scripts; default-src 'self' data:"


def _workbench_entry_path(name: str) -> Path:
    """Resolve a loaded workbench name to its entry file, or raise 404."""
    if name not in _PLUGIN_REGISTRY.list("workbench"):
        raise HTTPException(status_code=404, detail=f"unknown workbench {name!r}")
    path = _PLUGIN_REGISTRY.entry_path("workbench", name)
    if path is None:
        raise HTTPException(status_code=404, detail=f"workbench {name!r} has no entry file")
    return path


def _read_entry(path: Path) -> str:
    """The entry file's text, or 404 when it vanished or is unreadable."""
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise HTTPException(status_code=404, detail=f"workbench entry is not readable: {exc}") from None


def _python_entry_summary(source: str) -> tuple[str, str]:
    """The module docstring and the ``run`` signature of a workbench entry source, best effort."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return "", "run(params)"
    docstring = ast.get_docstring(tree) or ""
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "run":
            return docstring, f"run({ast.unparse(node.args)})"
    return docstring, "run(params)"


def _workbench_page(name: str, docstring: str, signature: str) -> str:
    """A minimal standalone page for a Python workbench entry, safe under :data:`WORKBENCH_CSP`.

    No inline script or style: the CSP allows neither, so the form posts to the run
    endpoint and the browser shows its JSON answer in place of the page.
    """
    safe_name = html.escape(name)
    doc_block = f"<pre>{html.escape(docstring)}</pre>\n" if docstring else ""
    return (
        "<!doctype html>\n"
        '<html lang="en">\n<head><meta charset="utf-8">'
        f"<title>{safe_name} · workbench</title></head>\n<body>\n"
        f"<h1>{safe_name}</h1>\n"
        f"<p><code>{html.escape(signature)}</code></p>\n"
        f"{doc_block}"
        '<form method="post" action="/plugins/workbench/run">\n'
        f'  <input type="hidden" name="name" value="{safe_name}">\n'
        '  <label for="params">Parameters (JSON object)</label><br>\n'
        '  <textarea id="params" name="params" rows="6" cols="60">{}</textarea><br>\n'
        '  <button type="submit">Run</button>\n'
        "</form>\n"
        "<p>The JSON result replaces this page.</p>\n"
        "</body>\n</html>\n"
    )


@plugin_router.get("/plugins/workbench", response_class=HTMLResponse)
def workbench_page_endpoint(name: str = "") -> HTMLResponse:
    """A loaded workbench's entry page, sandboxed so it cannot script the dashboard origin.

    An HTML entry is served as written. A Python entry gets a minimal generated
    page: its module docstring, the ``run`` signature, and a form that posts
    parameters to :func:`workbench_run_endpoint` and shows the JSON result.
    """
    path = _workbench_entry_path(name)
    source = _read_entry(path)
    if path.suffix.lower() in PAGE_SUFFIXES:
        content = source
    else:
        docstring, signature = _python_entry_summary(source)
        content = _workbench_page(name, docstring, signature)
    return HTMLResponse(content, headers={"Content-Security-Policy": WORKBENCH_CSP})


async def _workbench_run_input(request: Request) -> tuple[str, dict[str, Any]]:
    """The workbench name and params from the JSON or form-encoded POST body."""
    if request.headers.get("content-type", "").startswith("application/json"):
        payload = await request.json()
        if not isinstance(payload, dict):
            raise HTTPException(status_code=422, detail="expected a JSON object")
        name = payload.get("name")
        params = payload.get("params", {})
    else:
        form = await request.form()
        name = form.get("name")
        raw = form.get("params") or "{}"
        try:
            params = json.loads(str(raw))
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail=f"params is not JSON: {exc.msg}") from None
    if not isinstance(name, str) or not name.strip():
        raise HTTPException(status_code=400, detail="name is required")
    if not isinstance(params, dict):
        raise HTTPException(status_code=400, detail="params must be a JSON object")
    return name, params


@plugin_router.post("/plugins/workbench/run")
async def workbench_run_endpoint(request: Request) -> Any:
    """Run one loaded workbench entry in the sandbox with the posted params.

    Returns the entry's JSON result. An unknown workbench is 404; a workbench
    that is a page instead of code, or whose entry fails, is 400.
    """
    name, params = await _workbench_run_input(request)
    path = _workbench_entry_path(name)
    if path.suffix.lower() in PAGE_SUFFIXES:
        raise HTTPException(status_code=400, detail=f"workbench {name!r} is a page, not a runnable entry")
    try:
        return await asyncio.to_thread(run_entry, path, params)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


@router.get("/commands/search")
def commands_search_endpoint(q: str = "") -> dict[str, Any]:
    from ...core.editor_commands import COMMANDS, search, to_dict

    hits = search(q) if q else COMMANDS
    return {"commands": [to_dict(c) for c in hits]}


class InterchangeBody(BaseModel):
    timeline: dict[str, Any]
    title: str = "vicp"
    reel: str = "AX"
    project_name: str = "vicp"


@router.post("/interchange/edl")
def interchange_edl_endpoint(body: InterchangeBody) -> dict[str, Any]:
    from ...core.interchange import to_edl, validate_export
    from ...core.schemas import Timeline

    text = to_edl(Timeline.model_validate(body.timeline), title=body.title, reel=body.reel)
    return {"edl": text, "errors": validate_export(text)}


@router.post("/interchange/fcpxml")
def interchange_fcpxml_endpoint(body: InterchangeBody) -> dict[str, Any]:
    from ...core.interchange import to_fcpxml, validate_export
    from ...core.schemas import Timeline

    text = to_fcpxml(Timeline.model_validate(body.timeline), project_name=body.project_name)
    return {"fcpxml": text, "errors": validate_export(text)}


class WaveformBody(BaseModel):
    samples: list[float]
    buckets: int = 100


@router.post("/waveform/peaks")
def audio_waveform_endpoint(body: WaveformBody) -> dict[str, Any]:
    from ...core.waveform import from_samples, to_dict, to_svg

    peaks = from_samples(body.samples, body.buckets)
    return {"peaks": to_dict(peaks), "svg": to_svg(peaks)}


class KeyframeBody(BaseModel):
    property_name: str = "x"
    keyframes: list[dict[str, Any]]
    t: float = 0.0
    duration_s: float | None = None
    fps: int = 30


@router.post("/keyframes/evaluate")
def keyframes_endpoint(body: KeyframeBody) -> dict[str, Any]:
    from ...core.keyframes import Keyframe, animate, interpolate, track, validate

    kfs = [
        Keyframe(t=float(k.get("t", 0.0)), value=float(k.get("value", 0.0)), easing=str(k.get("easing", "linear")))
        for k in body.keyframes
    ]
    tr = track(body.property_name, kfs)
    result: dict[str, Any] = {"value": interpolate(tr, body.t), "errors": validate(tr)}
    if body.duration_s is not None:
        result["frames"] = animate(tr, body.duration_s, body.fps)
    return result


class AutosaveBody(BaseModel):
    payload: dict[str, Any] = {}
    label: str = ""
    keep: int = 10


@router.post("/autosave/save")
def autosave_save_endpoint(body: AutosaveBody) -> dict[str, Any]:
    from pathlib import Path

    from ...core.autosave import Autosaver

    saver = Autosaver(Path("/tmp/vicp-autosave"), keep=body.keep)  # noqa: S108
    snap = saver.save(body.payload, label=body.label)
    return {"path": snap.path, "size_bytes": snap.size_bytes, "count": len(saver.list())}


@router.post("/autosave/restore")
def autosave_restore_endpoint() -> dict[str, Any]:
    from pathlib import Path

    from ...core.autosave import Autosaver

    saver = Autosaver(Path("/tmp/vicp-autosave"))  # noqa: S108
    return {"payload": saver.restore()}


class CanvasNodeBody(BaseModel):
    id: str
    kind: str = "note"
    start: float | None = None
    end: float | None = None


class CanvasWireBody(BaseModel):
    source: str
    target: str


class CanvasBoardBody(BaseModel):
    nodes: list[CanvasNodeBody] = []
    wires: list[CanvasWireBody] = []
    width: int = 1920
    height: int = 1080
    fps: int = 30


@router.post("/canvas/validate")
def canvas_validate_endpoint(body: CanvasBoardBody) -> dict[str, Any]:
    """Validate the canvas node board as a composition; each node is one layer.

    Issues come back with the offending node's id (``node_id``) so the board can
    mark that node inline; board-level issues keep ``node_id`` null.
    """
    from ...core.composition_validator import validate_composition

    layers: list[dict[str, Any]] = []
    for node in body.nodes:
        layer: dict[str, Any] = {"id": node.id, "kind": node.kind}
        if node.start is not None:
            layer["start"] = node.start
        if node.end is not None:
            layer["end"] = node.end
        layers.append(layer)
    comp: dict[str, Any] = {"width": body.width, "height": body.height, "fps": body.fps, "layers": layers}
    result = validate_composition(comp)
    by_location = {f"layers[{i}]": node.id for i, node in enumerate(body.nodes)}
    issues = [
        {
            "severity": issue.severity,
            "message": issue.message,
            "location": issue.location,
            "node_id": by_location.get(issue.location),
        }
        for issue in result.issues
    ]
    return {"ok": result.ok, "issues": issues, "node_count": len(body.nodes), "wire_count": len(body.wires)}


class CanvasNodeVersionBody(BaseModel):
    node_id: str
    nodes: list[dict[str, Any]] = []


class CanvasGenerateNode(BaseModel):
    """One node of a canvas generate payload: the renderer reads its id, kind and text."""

    id: str
    kind: str = "note"
    text: str = ""

    @field_validator("id")
    @classmethod
    def _not_blank_id(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("must not be blank")
        return stripped


class CanvasGenerateBody(BaseModel):
    node_id: str
    kind: str = "image"
    nodes: list[dict[str, Any]] = []


class CanvasGroupBody(BaseModel):
    name: str
    node_ids: list[str] = []


# Process-local canvas stores (like the Screening scenes above): the canvas has no project
# store yet, so node versions and groups live for the life of this server process.
_NODE_VERSIONS: dict[str, list[dict[str, Any]]] = {}
_GROUPS: dict[str, list[str]] = {}


@router.post("/canvas/nodes/version")
def canvas_node_version_save_endpoint(body: CanvasNodeVersionBody) -> dict[str, Any]:
    """Snapshot *body.nodes* as the next saved version of *body.node_id*."""
    node_id = body.node_id.strip()
    if not node_id:
        raise HTTPException(status_code=400, detail="node_id is required")
    versions = _NODE_VERSIONS.setdefault(node_id, [])
    snapshot = {"version": len(versions) + 1, "nodes": body.nodes, "saved_at": time.time()}
    versions.append(snapshot)
    return {"node_id": node_id, "count": len(versions), **snapshot}


@router.get("/canvas/nodes/versions")
def canvas_node_versions_endpoint(node_id: str = "") -> dict[str, Any]:
    """Every saved version of *node_id*, oldest first; an empty list when it has none."""
    node_id = node_id.strip()
    if not node_id:
        raise HTTPException(status_code=400, detail="node_id is required")
    versions = _NODE_VERSIONS.get(node_id, [])
    return {"node_id": node_id, "versions": versions, "count": len(versions)}


@router.post("/canvas/groups")
def canvas_group_save_endpoint(body: CanvasGroupBody) -> dict[str, Any]:
    """Create a group, or replace the members of the group with the same name."""
    name = body.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="group name is required")
    node_ids = list(dict.fromkeys(node_id.strip() for node_id in body.node_ids if node_id.strip()))
    if not node_ids:
        raise HTTPException(status_code=400, detail="node_ids must name at least one node")
    _GROUPS[name] = node_ids
    return {"name": name, "node_ids": node_ids}


@router.get("/canvas/groups")
def canvas_groups_endpoint() -> dict[str, Any]:
    """Every canvas group, in creation order."""
    groups = [{"name": name, "node_ids": node_ids} for name, node_ids in _GROUPS.items()]
    return {"groups": groups, "count": len(groups)}


_CANVAS_GENERATED_DIR = "canvas_generated"
#: Node kinds the canvas can draw as a real asset; anything else keeps the dry-run answer.
_CANVAS_RENDER_KINDS = frozenset({"text", "number", "data"})
#: Caps on what a node's free-form text can make the rasteriser draw (a card, not a billboard).
_CANVAS_TEXT_LIMIT = 200
_CANVAS_BARS_LIMIT = 24


def _canvas_generate_nodes(raw: list[dict[str, Any]]) -> list[CanvasGenerateNode]:
    """Validate a generate request's board nodes, as a 400 instead of a body-level 422.

    Raises:
        HTTPException: 400 when a node is not a valid :class:`CanvasGenerateNode`.
    """
    try:
        return [CanvasGenerateNode.model_validate(node) for node in raw]
    except ValidationError as exc:
        first = exc.errors()[0]
        location = ".".join(str(part) for part in first["loc"])
        raise HTTPException(status_code=400, detail=f"invalid node payload at {location}: {first['msg']}") from None


def _canvas_scene_markup(kind: str, text: str) -> tuple[str, tuple[int, int]]:
    """SVG markup and pixel size of one renderable canvas node."""
    from ...core.scene_components import bar_chart, stat_card, text_card
    from ...core.svg_scene import render

    size = (1080, 1080)
    text = text[:_CANVAS_TEXT_LIMIT]
    if kind == "text":
        node = text_card(text or "Text", width=size[0], height=size[1])
    elif kind == "number":
        value, _, label = text.partition("|")
        node = stat_card(label.strip() or "Number", value.strip() or "0", width=size[0], height=size[1])
    else:  # data: every number in the text is one bar
        values = [float(match) for match in re.findall(r"-?\d+(?:\.\d+)?", text)][:_CANVAS_BARS_LIMIT] or [1.0]
        node = bar_chart(values, width=size[0], height=size[1])
    return render(node), size


def _canvas_generate_asset(node_id: str, kind: str, text: str, version: int) -> dict[str, str]:
    """Render one canvas node to a PNG under the data dir; return its ``asset`` and ``data_uri``.

    ``asset`` is the file path relative to ``Settings().data_dir`` and ``data_uri`` carries
    the same pixels inline (``data:image/png;base64,…``) so the board can show it at once.
    """
    from ...core.media.svg_raster import rasterize_svg

    markup, size = _canvas_scene_markup(kind, text)
    directory = Settings().data_dir / _CANVAS_GENERATED_DIR
    directory.mkdir(parents=True, exist_ok=True)
    # Node ids are free-form, so only a conservative character set reaches the filename.
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", node_id).strip("._") or "node"
    png = directory / f"{safe}_v{version}.png"
    rasterize_svg(markup, size).save(png, format="PNG")
    data = png.read_bytes()
    return {
        "asset": f"{_CANVAS_GENERATED_DIR}/{png.name}",
        "data_uri": "data:image/png;base64," + base64.b64encode(data).decode("ascii"),
    }


@router.post("/canvas/generate")
def canvas_generate_endpoint(body: CanvasGenerateBody) -> dict[str, Any]:
    """Generate one canvas node asset: a real PNG for renderable kinds, a dry run otherwise.

    The board nodes come in the payload and the node whose ``id`` is ``node_id`` decides
    the kind. ``text``, ``number`` and ``data`` render through
    :mod:`vicp.core.scene_components` and :mod:`vicp.core.media.svg_raster` into
    ``Settings().data_dir / "canvas_generated"``; the answer keeps the old keys, with
    ``asset`` relative to the data dir, ``dry_run: false`` and the PNG as ``data_uri``.
    An unknown kind (or a failed render) keeps the dry-run shape - the asset a render
    would name - and adds ``error``. Same node, version and text in, same answer out.
    """
    node_id = body.node_id.strip()
    if not node_id:
        raise HTTPException(status_code=400, detail="node_id is required")
    nodes = _canvas_generate_nodes(body.nodes)
    target = next((node for node in nodes if node.id == node_id), None)
    kind = target.kind if target is not None else body.kind
    version = len(_NODE_VERSIONS.get(node_id, [])) or 1
    base: dict[str, Any] = {
        "node_id": node_id,
        "kind": kind,
        "version": version,
        "asset": f"{node_id}_v{version}.png",
    }
    if kind not in _CANVAS_RENDER_KINDS:
        return {**base, "dry_run": True, "error": f"no renderer for kind {kind!r}"}
    try:
        rendered = _canvas_generate_asset(node_id, kind, target.text if target is not None else "", version)
    except Exception as exc:  # a broken scene must not take the endpoint down
        return {**base, "dry_run": True, "error": f"render failed: {exc}"}
    return {
        "node_id": node_id,
        "kind": kind,
        "version": version,
        "asset": rendered["asset"],
        "dry_run": False,
        "data_uri": rendered["data_uri"],
    }


class DurationBody(BaseModel):
    kind: str = "seconds"
    value: float = 0.0
    fps: float = 30.0
    audio_s: float | None = None
    video_s: float | None = None
    scene_total_s: float | None = None


@router.post("/duration/resolve")
def duration_resolve_endpoint(body: DurationBody) -> dict[str, Any]:
    from ...core.duration import auto, frames, from_audio, from_video, resolve, to_frames
    from ...core.duration import seconds as seconds_d

    # ``value`` is given in the unit of ``kind``; the constructors store seconds.
    match body.kind:
        case "frames":
            d = frames(body.value, body.fps)
        case "from_audio":
            d = from_audio(body.value)
        case "from_video":
            d = from_video(body.value)
        case "auto":
            d = auto()
        case _:
            d = seconds_d(body.value)
    seconds = resolve(d, fps=body.fps, audio_s=body.audio_s, video_s=body.video_s, scene_total_s=body.scene_total_s)
    return {"seconds": seconds, "frames": to_frames(d, body.fps)}


class HtmlBody(BaseModel):
    html: str


@router.post("/frame-protocol/parse")
def frame_protocol_parse_endpoint(body: HtmlBody) -> dict[str, Any]:
    from ...core.frame_protocol import parse_page_protocol

    page = parse_page_protocol(body.html)
    return {"width": page.width, "height": page.height, "duration_s": page.duration_s, "ready": page.ready}


class FrameRequestsBody(BaseModel):
    duration_s: float
    fps: float = 30.0
    how: str = "export"


@router.post("/frame-protocol/requests")
def frame_protocol_requests_endpoint(body: FrameRequestsBody) -> dict[str, Any]:
    from ...core.frame_protocol import frame_requests

    reqs = frame_requests(body.duration_s, body.fps, body.how)
    return {"count": len(reqs), "requests": [{"t": r.t, "how": r.how, "index": r.index} for r in reqs]}


class CompoundBody(BaseModel):
    outer: dict[str, Any]
    nested: list[dict[str, Any]] = []


@router.post("/compound/flatten")
def compound_flatten_endpoint(body: CompoundBody) -> dict[str, Any]:
    from ...core.compound import NestedLayer, flatten
    from ...core.schemas import Timeline

    outer = Timeline.model_validate(body.outer)
    nested = [
        NestedLayer(
            outer_id=str(n.get("outer_id", "n")),
            inner_timeline=Timeline.model_validate(n.get("inner_timeline", {})),
            at_f=int(n.get("at_f", 0)),
            duration_f=n.get("duration_f"),
            speed=float(n.get("speed", 1.0)),
        )
        for n in body.nested
    ]
    flat = flatten(outer, nested)
    return {"timeline": flat.model_dump()}


class CssPlacementBody(BaseModel):
    x: float = 0.0
    y: float = 0.0
    w: float = 1.0
    h: float = 1.0
    frame_w: int = 1920
    frame_h: int = 1080
    rotate: float = 0.0
    z: float = 0.0
    rx: float = 0.0
    ry: float = 0.0
    opacity: float = 1.0


@router.post("/css/placement")
def css_placement_endpoint(body: CssPlacementBody) -> dict[str, Any]:
    from ...core.css_transform import placement, to_style, validate

    p = placement(
        body.x,
        body.y,
        body.w,
        body.h,
        frame_w=body.frame_w,
        frame_h=body.frame_h,
        rotate=body.rotate,
        z=body.z,
        rx=body.rx,
        ry=body.ry,
        opacity=body.opacity,
    )
    return {"style": to_style(p), "errors": validate(p)}


class SvgNodeBody(BaseModel):
    tag: str = "g"
    attrs: dict[str, str] = {}
    text: str | None = None
    children: list[SvgNodeBody] = []


@router.post("/svg/render-cached")
def svg_render_cached_endpoint(body: list[SvgNodeBody]) -> dict[str, Any]:
    from ...core.svg_scene import RenderStats, SubtreeCache, SvgNode

    def build(spec: SvgNodeBody) -> SvgNode:
        return SvgNode(tag=spec.tag, attrs=dict(spec.attrs), text=spec.text, children=[build(c) for c in spec.children])

    nodes = [build(n) for n in body]
    cache = SubtreeCache()
    stats = RenderStats(frames=0, nodes=0, cache_hits=0, cache_misses=0)
    first = "".join(cache.render(n, stats) for n in nodes)
    second = "".join(cache.render(n, stats) for n in nodes)
    return {"svg": second, "stable": first == second, "stats": stats.__dict__}
