"""The application service: every operation is implemented once here; MCP tools and the dashboard call it.

Heavy work is submitted to a job pool and returns a :class:`~vicp.db.Job`; fast lookups return directly.
Methods are synchronous unless they touch the job queues, and callers move CPU-bound ones off the event loop.
"""

from __future__ import annotations

import base64
import contextlib
import dataclasses
import importlib.util
import io
import json
import math
import os
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any, ClassVar, Literal

import psutil
from fontTools.ttLib import TTFont
from PIL import Image

from . import (
    __version__,
    analysis_tools,
    artifacts,
    backlot_sim,
    composition_validator,
    contract_tests,
    fonts,
    graphics,
    math_text,
    paste_video,
    sandbox,
    scene,
    shot_compose,
    shot_recipes,
    shot_sequence,
    source_media,
    text_segment,
)
from .assets import KINDS, AssetStore, check_name
from .audio_analysis import (
    audio_summary,
    chroma,
    harmonic_percussive,
    mel_spectrogram,
    mfcc,
    onset_times,
    pitch,
    segment_boundaries,
    spectral_features,
    tempo_and_beats,
)
from .avatar_render import MouthRegion, TalkingHeadParams, render_talking_head
from .batch import BATCH_CACHE_DOC, BatchRecipe, plan_batch
from .cache import bind_store, cached, unbind_store
from .cache import stats as cache_stats
from .catalog import asset_refs, check_timeline, font_refs
from .config import PoolName, RuntimeConfig, Settings
from .db import Function, Job, JobStatus, JsonValue, NotFoundError, Session, SessionAsset, Store
from .decision_log import Decision, DecisionLog
from .engines import avatar as avatar_backend
from .engines import blender, blender_socket, piper, speech
from .engines.models import Engine, ModelInfo, ModelManager
from .events import EventLog
from .export_bundle import build_bundle
from .film.convert import film_to_timeline
from .film.parser import parse_film
from .film.writer import timeline_to_film
from .jobs import JobContext, JobManager, ModelCache
from .log import traced
from .media import audio, captions, ffmpeg, ffmpeg_tools, qc, render
from .media.box3d import simulate_scene3d
from .media.compositor import Compositor
from .media.text import RAQM
from .overrides import OverrideStore
from .plugins import discover_plugins, order_plugins
from .precompose import expand_compound
from .remotion_import import composition_to_timeline
from .schemas import Effect, Scene3dSource, TextSource, Timeline, TransitionType
from .stock_fetch import iter_download_chunks
from .storyboard_gate import GateStore, StoryboardGate, approve, reject
from .text_segment import segment_sentences
from .uploads import UploadStore
from .version_history import VersionStore
from .video_analysis_brief import analyze as analyze_video
from .voices import Voice, check_consent, check_duration, check_extension, sample_duration, voice_dest

RUNTIME_KEY = "runtime"
# font_install copies into a process-wide directory; serialize it with the rescan.
_FONT_INSTALL_LOCK = threading.Lock()
# Function kind -> default output extension. ``None`` means "no file output"
# (frame/data kinds resolve their extension from the input at call time).
OUTPUT_EXT: dict[str, str | None] = {"frame": None, "audio": "wav", "image": "png", "data": None}
# Local renders are already on disk; do not re-enforce the upload cap when
# saving them back to the blob store. 1 TiB is a sanity bound only; operators
# who need a hard disk-usage ceiling set VICP_LOCAL_SAVE_MAX_MB.
LOCAL_SAVE_MAX_BYTES = 1 << 40
# nvidia-smi spawns a process per health() call; cache the probe briefly.
_GPU_TTL_S = 10.0
# Shared-runtime refresh throttle: dashboard/operator writes land at most once a second.
_RUNTIME_REFRESH_S = 1.0
# Health dashboard scan budgets: the two list_jobs scans dominate latency (see db.py N+1 note).
_HEALTH_JOBS_SCAN = 500
_HEALTH_RUNNING_SCAN = 50


# -------------------------------------------------------------------------------------------- pure helpers


def png_bytes(img: Image.Image) -> bytes:
    """Encode a Pillow image as PNG bytes (previews, stills)."""
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def _output_ext_for_function(kind: str, src: Path | None) -> str:
    """Default output extension for a custom-function run.

    Keeps the ``OUTPUT_EXT or sniff-the-input`` ternary in one place so
    ``run_function`` reads as intent, not branching. ``frame`` functions
    inherit the input image extension (png) or fall back to mp4; ``data``
    callers never reach here (they return JSON, no file).
    """
    preset = OUTPUT_EXT.get(kind)
    if preset is not None:
        return preset
    if src is not None and src.suffix.lstrip(".").lower() in KINDS["image"]:
        return "png"
    return "mp4"


def decode_inline_blob(data_base64: str, limit_mb: int) -> bytes:
    """Validate the inline-upload cap and base64-decode; MCP bodies cap at ~4 MiB."""
    if len(data_base64) > (limit_mb << 20) * 4 // 3 + 4:
        raise ValueError(
            f"inline data is limited to {limit_mb} MiB; "
            "upload big files with HTTP PUT /api/sessions/{id}/assets/{name}"
        )
    return base64.b64decode(data_base64, validate=True)


def _confine_to_roots(path: str, import_roots: list[Path]) -> Path:
    """Resolve a server-side path and confine it to VICP_IMPORT_ROOTS."""
    resolved = Path(path).expanduser().resolve()
    if not any(resolved.is_relative_to(root.expanduser().resolve()) for root in import_roots):
        raise PermissionError("path is outside the server's VICP_IMPORT_ROOTS")
    return resolved


def resolve_import_path(path: str, import_roots: list[Path]) -> Path:
    """Resolve a server-side import path and confine it to VICP_IMPORT_ROOTS."""
    src = _confine_to_roots(path, import_roots)
    if not src.is_file():
        raise ValueError(f"no such file: {src}")
    return src


def lint_timeline(tl: Timeline) -> list[str]:
    """Style warnings that cost nothing to check before a render (see the catalog's style guide).

    Pure read of the timeline: poster frame, legibility floor, WCAG flash
    density, layers overrunning the duration. Never raises for bad content
    (``check_timeline`` owns validation); returns human-readable warnings.
    """
    warnings: list[str] = []
    if not any(layer.start_f == 0 for layer in tl.layers):
        warnings.append("frame 0 shows only the background: frame 0 is the poster, open on a composed frame")
    floor = 0.045 if tl.width >= tl.height else 0.032
    small = [layer.id for layer in tl.layers if isinstance(layer.source, TextSource) and layer.source.size < floor]
    if small:
        warnings.append(f"text below the legibility floor ({floor:.1%} of frame height): {', '.join(small)}")
    flashes = sorted(transition.at_f for transition in tl.transitions if transition.type == "flash")
    if any(flashes[idx + 3] - flashes[idx] < tl.fps for idx in range(len(flashes) - 3)):
        warnings.append("more than 3 flashes within one second (WCAG 2.3.1)")
    late = [layer.id for layer in tl.layers if layer.end_f > tl.duration_f]
    if late:
        warnings.append(f"layers run past the end and will be cut: {', '.join(late)}")
    return warnings


@cached(ttl_s=_GPU_TTL_S, namespace="service")
def _gpus() -> list[dict[str, Any]]:
    """Probe nvidia-smi, cached briefly: health() calls this per dashboard poll.

    The shared :func:`~vicp.cache.cached` TTL keeps concurrent polls from
    spawning one subprocess each; an absent binary means "no GPUs", not an error.
    """
    smi = shutil.which("nvidia-smi")
    if not smi:
        return []
    out = subprocess.run(
        [smi, "--query-gpu=name,memory.total,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    gpus = []
    for line in out.stdout.strip().splitlines():
        name, total, used, util = (part.strip() for part in line.split(","))
        gpus.append({"name": name, "memory_total_mb": int(total), "memory_used_mb": int(used), "util_pct": int(util)})
    return gpus


def summarize_job_statuses(jobs: list[Job]) -> dict[JobStatus, int]:
    """Count jobs per status for the health dashboard (500 most recent)."""
    counts: dict[JobStatus, int] = {}
    for job in jobs:
        counts[job.status] = counts.get(job.status, 0) + 1
    return counts


def engine_availability(settings: Settings) -> dict[str, object]:
    """Which heavy engines this process can actually use (imports + binaries)."""
    return {
        "faster_whisper": importlib.util.find_spec("faster_whisper") is not None,
        "coqui_tts": importlib.util.find_spec("TTS") is not None,
        "piper_tts": importlib.util.find_spec("piper_tts") is not None,
        "torch": importlib.util.find_spec("torch") is not None,
        "pyo": importlib.util.find_spec("pyo") is not None,
        "blender": settings.blender or ("bpy" if importlib.util.find_spec("bpy") else None),
        "raqm": RAQM,
        "ffmpeg": settings.ffmpeg,
    }


def _resource_snapshot(data_dir: Path) -> dict[str, dict[str, Any]]:
    """One psutil pass for the health payload: cpu, ram and disk.

    Extracted so ``health()`` reads as assembly (snapshot + jobs + engines)
    instead of interleaving measurement with response shaping. Same numbers,
    same units (MiB/GiB/percent) as inline before.
    """
    vm, disk = psutil.virtual_memory(), psutil.disk_usage(str(data_dir))
    return {
        "cpu": {
            "count": psutil.cpu_count(),
            "percent": psutil.cpu_percent(interval=None),
            "load": [round(load_avg, 2) for load_avg in psutil.getloadavg()],
        },
        "ram": {"total_mb": vm.total >> 20, "used_mb": vm.used >> 20, "percent": vm.percent},
        "disk": {"total_gb": disk.total >> 30, "free_gb": disk.free >> 30, "percent": disk.percent},
    }


class Service:
    def __init__(self, settings: Settings) -> None:
        settings.ensure_dirs()
        fonts.set_user_fonts_dir(settings.fonts_dir)
        self.settings = settings
        self.store = Store(settings.db_path)
        bind_store(self.store)
        self.assets = AssetStore(settings.blobs_dir, self.store)
        self.uploads = UploadStore(settings.uploads_dir, self.store)
        self.models = ModelManager(settings.models_dir)
        self.cache = ModelCache()
        self.jobs = JobManager(self.store)
        self._runtime = self._load_runtime()
        self._runtime_at = time.monotonic()
        self.started_at = time.time()

    # ------------------------------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        self.jobs.recover()
        await self.jobs.apply(self._runtime)

    async def stop(self) -> None:
        await self.jobs.shutdown()
        unbind_store(self.store)
        self.store.close()

    # ------------------------------------------------------------------------------------------ runtime config
    def _load_runtime(self) -> RuntimeConfig:
        raw = self.store.get_setting(RUNTIME_KEY)
        return RuntimeConfig.model_validate(raw) if raw else RuntimeConfig()

    @property
    def runtime(self) -> RuntimeConfig:
        return self._runtime

    async def refresh_runtime(self) -> RuntimeConfig:
        """Re-read the shared config at most once a second; another process may have changed it."""
        if time.monotonic() - self._runtime_at >= _RUNTIME_REFRESH_S:
            fresh, self._runtime_at = self._load_runtime(), time.monotonic()
            if fresh != self._runtime:
                self._runtime = fresh
                await self.jobs.apply(fresh)
        return self._runtime

    async def update_runtime(self, changes: dict[str, JsonValue]) -> RuntimeConfig:
        fresh = RuntimeConfig.model_validate({**self._load_runtime().model_dump(), **changes})
        self.store.set_setting(RUNTIME_KEY, fresh.model_dump(mode="json"))
        self._runtime, self._runtime_at = fresh, time.monotonic()
        await self.jobs.apply(fresh)
        return fresh

    def log(
        self,
        session_id: str | None,
        tool: str,
        params: dict[str, JsonValue],
        status: str,
        result: JsonValue,
        error: str | None,
        duration_ms: float,
    ) -> None:
        if session_id is not None:
            with contextlib.suppress(NotFoundError):
                self.store.get_session(session_id)
                self.store.log_action(session_id, tool, params, status, result, error, duration_ms)
                return
        self.store.log_action(None, tool, params, status, result, error, duration_ms)

    # ------------------------------------------------------------------------------------------ sessions
    def create_session(self, title: str) -> Session:
        return self.store.create_session(title)

    def session_info(self, session_id: str) -> dict[str, Any]:
        return {
            "session": self.store.get_session(session_id),
            "assets": self.store.list_assets(session_id),
            "timelines": self.store.list_timelines(session_id),
            "jobs": self.store.list_jobs(10, session_id),
            "actions": self.store.list_actions(session_id, 20),
        }

    def delete_session(self, session_id: str) -> None:
        self.store.delete_session(session_id)
        self.uploads.delete_session(session_id)

    # ------------------------------------------------------------------------------------------ assets
    @staticmethod
    def _ext(name: str) -> str:
        ext = Path(name).suffix
        if not ext:
            raise ValueError(f"asset name {name!r} needs a file extension, e.g. logo.png")
        return ext

    def import_asset(
        self, session_id: str, name: str, data_base64: str | None = None, path: str | None = None
    ) -> SessionAsset:
        check_name(name)
        self.store.get_session(session_id)
        ext = self._ext(name)
        if (data_base64 is None) == (path is None):
            raise ValueError("give exactly one of data_base64 or path")
        if data_base64 is not None:
            raw = decode_inline_blob(data_base64, self.settings.inline_upload_mb)
            blob = self.assets.ingest_bytes(raw, ext)
            source = "inline"
        else:
            src = resolve_import_path(str(path), self.settings.import_roots)
            blob = self.assets.ingest_file(src, self.settings.max_upload_mb << 20, ext)
            source = "path"
        return self.store.link_asset(session_id, name, blob.sha256, {"source": source})

    async def upload(self, session_id: str, name: str, chunks: AsyncIterator[bytes]) -> SessionAsset:
        """Stream an HTTP body to ``uploads/`` as a plain file: constant memory whatever the file size."""
        check_name(name)
        self.store.get_session(session_id)
        info = await self.uploads.asave_stream(session_id, name, chunks, self.settings.max_upload_mb << 20)
        # The hash is metadata only (it keys the asset row); the bytes live once as the plain file.
        blob = self.store.put_blob(info.sha256, info.size, info.ext, info.kind)
        rel = f"{session_id}/{name}"
        return self.store.link_asset(
            session_id, name, blob.sha256, {"storage": "uploads", "path": rel, "source": "upload"}
        )

    def stock_download(self, session_id: str, url: str, name: str, max_bytes: int = 200 * 1024 * 1024) -> SessionAsset:
        """Fetch public stock media straight into a session (SSRF-checked, size-capped).

        The destination is confined to the session's uploads by construction:
        callers name an asset, never a server path. ``max_bytes`` is clamped
        to the configured upload ceiling so no caller can raise it.
        """
        check_name(name)
        self.store.get_session(session_id)
        if max_bytes <= 0:
            raise ValueError("max_bytes must be > 0")
        cap = min(max_bytes, self.settings.max_upload_mb << 20)
        with self.uploads.writer(session_id, name, cap) as writer:
            for chunk in iter_download_chunks(url, cap):
                writer.write(chunk)
            info = writer.commit()
        blob = self.store.put_blob(info.sha256, info.size, info.ext, info.kind)
        rel = f"{session_id}/{name}"
        return self.store.link_asset(
            session_id, name, blob.sha256, {"storage": "uploads", "path": rel, "source": "stock"}
        )

    def resolve(self, session_id: str, ref: str) -> Path:
        if ref.startswith("sha256:"):
            return self.assets.blob_path(self.store.get_blob(ref.removeprefix("sha256:")))
        asset = self.store.get_asset(session_id, ref)
        if asset.meta.get("storage") == "uploads":
            return self.uploads.resolve(session_id, ref)
        return self.assets.path(asset.sha256, asset.ext)

    def asset_map(self, session_id: str, tl: Timeline) -> dict[str, str]:
        mapping = {ref: str(self.resolve(session_id, ref)) for ref in sorted(asset_refs(tl))}
        for font in font_refs(tl):
            with contextlib.suppress(NotFoundError):
                mapping[font] = str(self.resolve(session_id, font))
        return mapping

    def font_install(self, session_id: str, name: str) -> Path:
        """Install a session font asset into ``Settings.fonts_dir`` so future lookups prefer it."""
        if not name.startswith("sha256:"):
            check_name(name)
        ext = Path(name).suffix.lower().lstrip(".")
        if ext and ext not in {"ttf", "otf", "ttc"}:
            raise ValueError(f"font asset {name!r} needs one of .ttf/.otf/.ttc")
        src = self.resolve(session_id, name)
        # sha256: refs carry no extension themselves, so check the resolved blob too.
        if src.suffix.lower().lstrip(".") not in {"ttf", "otf", "ttc"}:
            raise ValueError(f"font asset {name!r} needs one of .ttf/.otf/.ttc")
        try:
            with TTFont(src, fontNumber=0, lazy=True) as font:
                font.getBestCmap()
        except Exception as exc:
            raise ValueError(f"font asset {name!r} is not a readable font: {exc}") from exc
        self.settings.fonts_dir.mkdir(parents=True, exist_ok=True)
        # A blob ref has no friendly name, so keep the stored file's name.
        dest = self.settings.fonts_dir / (src.name if name.startswith("sha256:") else Path(name).name)
        # Serialize copy+rescan: a concurrent render must never see a half-written font.
        with _FONT_INSTALL_LOCK:
            shutil.copyfile(src, dest)
            fonts.refresh_fonts()
        return dest

    def save_output(self, session_id: str, name: str, path: Path, meta: dict[str, JsonValue]) -> SessionAsset:
        """Persist a locally rendered file to the blob store.

        The upload cap does not apply (the file was produced locally), but an
        operator-set ``local_save_max_mb`` caps it; ingest streams and refuses
        an oversized file instead of filling the data volume.
        """
        check_name(name)
        cap_mb = self.settings.local_save_max_mb
        max_bytes = cap_mb * 1024 * 1024 if cap_mb > 0 else LOCAL_SAVE_MAX_BYTES
        blob = self.assets.ingest_file(path, max_bytes, Path(name).suffix)
        return self.store.link_asset(session_id, name, blob.sha256, meta)

    @staticmethod
    def output_name(name: str, default_ext: str) -> str:
        return check_name(name if Path(name).suffix else f"{name}.{default_ext}")

    # ------------------------------------------------------------------------------------------ plugins
    def plugins(self) -> dict[str, Any]:
        """Installed plugins under the data directory, dependency-ordered, with problems."""
        root = self.settings.data_dir / "plugins"
        manifests = discover_plugins(root)
        ordered, errors = order_plugins(manifests)
        manifest_errors = [f"{manifest.name}: {error}" for manifest in manifests for error in manifest.errors]
        return {
            "root": str(root),
            "plugins": [manifest.as_dict() for manifest in ordered],
            "order": [manifest.name for manifest in ordered],
            "errors": [*manifest_errors, *errors],
        }

    # ------------------------------------------------------------------------------------------ audio analysis
    _AUDIO_ANALYSIS_KINDS: ClassVar[dict[str, Callable[[str | Path], dict[str, Any]]]] = {
        "summary": audio_summary,
        "tempo": tempo_and_beats,
        "onsets": onset_times,
        "chroma": chroma,
        "mel": mel_spectrogram,
        "mfcc": mfcc,
        "pitch": pitch,
        "spectral": spectral_features,
        "hpss": harmonic_percussive,
        "segments": segment_boundaries,
    }

    def audio_analyze(self, session_id: str, asset: str, kind: str = "summary", **kwargs: Any) -> dict[str, Any]:
        if kind not in self._AUDIO_ANALYSIS_KINDS:
            raise ValueError(f"unknown analysis kind: {kind!r}")
        src = self.resolve(session_id, asset)
        fn = self._AUDIO_ANALYSIS_KINDS[kind]
        if kind == "mel":
            return mel_spectrogram(src, n_mels=kwargs.get("n_mels", 64))
        if kind == "mfcc":
            return mfcc(src, n_mfcc=kwargs.get("n_mfcc", 13))
        if kind == "segments":
            return segment_boundaries(src, n_segments=kwargs.get("n_segments", 8))
        return fn(src)

    # ------------------------------------------------------------------------------------------ documents
    # Generic editor state (canvas board, color grade, ...): named JSON objects per session.
    def save_document(self, session_id: str, name: str, body: dict[str, Any]) -> dict[str, Any]:
        check_name(name)
        size = len(json.dumps(body, separators=(",", ":")))
        limit = self.settings.max_document_mb * 1024 * 1024
        if size > limit:
            raise ValueError(f"document is too large ({size} bytes; max {self.settings.max_document_mb} MB)")
        self.store.save_document(session_id, name, body)
        return {"name": name, "bytes": size}

    def get_document(self, session_id: str, name: str) -> dict[str, Any]:
        check_name(name)
        return self.store.get_document(session_id, name)

    def list_documents(self, session_id: str) -> list[str]:
        return self.store.list_documents(session_id)

    def delete_document(self, session_id: str, name: str) -> dict[str, Any]:
        check_name(name)
        return {"name": name, "deleted": self.store.delete_document(session_id, name)}

    # ------------------------------------------------------------------------------------------ versions
    # Snapshots of a session's timelines and documents (OpenFilm project folders).
    def _version_store(self, session_id: str) -> VersionStore:
        self.store.get_session(session_id)  # NotFoundError for an unknown session
        return VersionStore(self.settings.data_dir / "versions" / session_id)

    def _version_scratch(self, session_id: str, label: str) -> Path:
        scratch = self.settings.data_dir / "versions" / session_id / f".{label}"
        shutil.rmtree(scratch, ignore_errors=True)
        scratch.mkdir(parents=True, exist_ok=True)
        return scratch

    def version_snapshot(self, session_id: str, version: str, summary: str = "") -> dict[str, Any]:
        """Snapshot the session's timelines and documents under a version label."""
        check_name(version)
        store = self._version_store(session_id)
        export = self._version_scratch(session_id, "export")
        files: list[Path] = []
        for name in self.store.list_timelines(session_id):
            written = export / f"{name}.timeline.json"
            written.write_text(json.dumps(self.store.get_timeline(session_id, name)), encoding="utf-8")
            files.append(written)
        for name in self.store.list_documents(session_id):
            written = export / f"{name}.document.json"
            written.write_text(json.dumps(self.store.get_document(session_id, name)), encoding="utf-8")
            files.append(written)
        snapshot = store.snapshot(version, files, summary)
        shutil.rmtree(export, ignore_errors=True)
        return dataclasses.asdict(snapshot)

    def version_list(self, session_id: str) -> list[dict[str, Any]]:
        """Saved versions of a session, oldest first."""
        return self._version_store(session_id).list_versions()

    def version_restore(self, session_id: str, version: str) -> dict[str, Any]:
        """Restore a session's timelines and documents from a saved version."""
        check_name(version)
        store = self._version_store(session_id)
        restored = self._version_scratch(session_id, "restore")
        if not store.restore(version, restored):
            shutil.rmtree(restored, ignore_errors=True)
            raise NotFoundError(f"version {version} not found")
        timelines = documents = 0
        for written in sorted(restored.iterdir()):
            if written.name.endswith(".timeline.json"):
                self.store.save_timeline(
                    session_id, written.name.removesuffix(".timeline.json"), json.loads(written.read_text())
                )
                timelines += 1
            elif written.name.endswith(".document.json"):
                self.store.save_document(
                    session_id, written.name.removesuffix(".document.json"), json.loads(written.read_text())
                )
                documents += 1
        shutil.rmtree(restored, ignore_errors=True)
        return {"version": version, "timelines": timelines, "documents": documents}

    # ------------------------------------------------------------------------------------------ artifacts
    def artifact_validate(self, artifact_type: str, data: dict[str, Any]) -> dict[str, Any]:
        """Validate a pipeline artifact against its canonical schema."""
        art = artifacts.validate(artifact_type, data)
        return {"artifact_type": art.artifact_type, "valid": art.valid, "errors": art.errors}

    def artifact_types(self) -> list[str]:
        """Every canonical pipeline artifact type."""
        return artifacts.list_types()

    # ------------------------------------------------------------------------------------------ analysis
    def analysis_transcript_stats(self, text: str) -> dict[str, Any]:
        """Word/sentence counts, average word length and reading time for a transcript."""
        return analysis_tools.transcript_stats(text)

    def analysis_frame_plan(self, duration: float, n: int) -> list[float]:
        """``n`` evenly spaced sample timestamps across ``duration`` seconds."""
        return analysis_tools.frame_sampler_plan(duration, n)

    def composition_validate(self, composition: dict[str, Any]) -> dict[str, Any]:
        """Validate a HyperFrames-style composition dict before render."""
        result = composition_validator.validate_composition(composition)
        return {"ok": result.ok, "issues": [dataclasses.asdict(issue) for issue in result.issues]}

    # ------------------------------------------------------------------------------------------ paste video
    def paste_video_plan(
        self, ref_analysis: dict[str, Any], topic: str, target_duration_s: float = 60.0
    ) -> dict[str, Any]:
        """Scaffold a differentiated video plan (keeps/changes/look/cost) from a reference analysis."""
        return dataclasses.asdict(paste_video.plan_from_reference(ref_analysis, topic, target_duration_s))

    def paste_video_cost(self, target_duration_s: float, provider_cost_per_s: float) -> float:
        """Production cost for a target duration at a per-second provider rate."""
        plan = paste_video.PasteVideoPlan(target_duration_s=float(target_duration_s))
        return paste_video.estimate_cost(plan, provider_cost_per_s)

    # ------------------------------------------------------------------------------------------ video analysis
    def video_analysis_brief(self, session_id: str, asset: str) -> dict[str, Any]:
        """Structured reference-video analysis (probed media facts) for a session asset."""
        return dataclasses.asdict(analyze_video(str(self.resolve(session_id, asset))))

    # ------------------------------------------------------------------------------------------ 3D simulation
    def scene3d_simulate(
        self, scene: dict[str, Any], t: float = 0.0, width: int = 1920, height: int = 1080
    ) -> dict[str, Any]:
        """Collision report for a 3D scene at time t: solved body states and impact events."""
        return simulate_scene3d(Scene3dSource.model_validate(scene), width, height, t)

    # ------------------------------------------------------------------------------------------ source media
    def source_media_probe(self, session_id: str, asset: str) -> dict[str, Any]:
        """Probe a session asset: duration, size, format and stream details (best effort)."""
        return source_media.probe(self.resolve(session_id, asset))

    def source_media_implications(self, facts: dict[str, Any]) -> list[str]:
        """Planning notes derived from probe facts (orientation, missing streams, clip length)."""
        return source_media.planning_implications(facts)

    # ------------------------------------------------------------------------------------------ tool contracts
    def contract_check(self, tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Run the BaseTool contract checks over tool descriptions (name, execute, schemas, deps)."""
        return [dataclasses.asdict(result) for result in contract_tests.run_contracts(tools)]

    # ------------------------------------------------------------------------------------------ board simulation
    def backlot_simulate(self, project: str, stages: list[str]) -> dict[str, Any]:
        """Simulate a production run for the board: per-stage cost/duration and the totals."""
        return dataclasses.asdict(backlot_sim.simulate_run(project, stages))

    # ------------------------------------------------------------------------------------------ avatars
    def avatar_engines(self) -> list[dict[str, Any]]:
        """Known local avatar backends with availability, capabilities and install hints."""
        return avatar_backend.available_backends()

    def avatar_render(
        self,
        session_id: str,
        image_asset: str,
        audio_asset: str,
        output: str | None = None,
        backend: str | None = None,
        fps: int = 24,
        width: int | None = None,
        height: int | None = None,
        max_open: float = 0.35,
        mouth_x: float = 0.5,
        mouth_y: float = 0.72,
        mouth_width: float = 0.32,
        mouth_height: float = 0.14,
    ) -> dict[str, Any]:
        """Render a talking-head clip from a portrait and a voice track with the builtin engine."""
        selected = avatar_backend.select_backend(backend)
        image = self.resolve(session_id, image_asset)
        audio = self.resolve(session_id, audio_asset)
        work = Path(tempfile.mkdtemp(dir=self.settings.work_dir))
        produced = work / "talking.mp4"
        try:
            if selected == avatar_backend.BUILTIN:
                rendered = render_talking_head(
                    self.settings.ffmpeg,
                    image,
                    audio,
                    produced,
                    size=(width, height) if width and height else None,
                    params=TalkingHeadParams(
                        fps=fps,
                        max_open=max_open,
                        mouth=MouthRegion(x=mouth_x, y=mouth_y, width=mouth_width, height=mouth_height),
                    ),
                    encoder=ffmpeg.pick_encoder(self.settings.ffmpeg, self.runtime.encoder),
                    target_lufs=self.runtime.loudness_lufs,
                )
            else:
                facts = avatar_backend.load_runner(selected)(image, audio, produced)
                if not produced.is_file():
                    raise ValueError(f"avatar backend {selected!r} produced no output")
                rendered = {
                    "output": str(produced),
                    "frames": int(facts.get("frames", 0)),
                    "fps": int(facts.get("fps", fps)),
                    "duration_s": float(facts.get("duration_s", 0.0)),
                }
            blob = self.assets.ingest_file(produced, self.settings.max_upload_mb << 20, "mp4")
        finally:
            shutil.rmtree(work, ignore_errors=True)
        name = self.output_name(output or f"{Path(image_asset).stem}-talking.mp4", "mp4")
        asset = self.store.link_asset(
            session_id,
            name,
            blob.sha256,
            {"source": "avatar", "backend": selected, "frames": rendered["frames"]},
        )
        return {**rendered, "asset": asset.name, "backend": selected}

    # ------------------------------------------------------------------------------------------ bundles
    def bundle_export(
        self, session_id: str, output: str, assets: list[str] | None = None, manifest: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Collect a session's assets (all, or the named ones) into a bundle folder with a manifest."""
        info = self.session_info(session_id)
        names = assets if assets is not None else [asset.name for asset in info["assets"]]
        dest = self.confine_path(output)
        # Blobs are content-addressed: stage under the session names so the
        # bundle holds deliverable names, not hashes.
        with tempfile.TemporaryDirectory(prefix="vicp-bundle-") as scratch_raw:
            scratch = Path(scratch_raw)
            staged = []
            for name in names:
                copy = scratch / name
                shutil.copy2(self.resolve(session_id, name), copy)
                staged.append(copy)
            body: dict[str, Any] = {"session": session_id, "assets": sorted(names), **(manifest or {})}
            out = build_bundle(dest, staged, body)
        return {"path": str(out), "files": sorted(item.name for item in out.iterdir() if item.is_file())}

    # ------------------------------------------------------------------------------------------ decisions
    def _session_file(self, session_id: str, kind: str) -> Path:
        if not session_id or "/" in session_id or "\\" in session_id or session_id in {".", ".."}:
            raise ValueError(f"invalid session id: {session_id!r}")
        self.store.get_session(session_id)
        return self.settings.data_dir / kind / f"{session_id}.json"

    def _decision_log(self, session_id: str) -> DecisionLog:
        return DecisionLog(self._session_file(session_id, "decisions"))

    def decision_record(
        self,
        session_id: str,
        stage: str,
        choice: str,
        confidence: float = 1.0,
        alternatives: list[str] | None = None,
        reasoning: str = "",
    ) -> dict[str, Any]:
        """Append one production decision (stage, choice, alternatives, confidence, reasoning)."""
        decision = Decision(
            stage=stage, choice=choice, alternatives=alternatives or [], confidence=confidence, reasoning=reasoning
        )
        self._decision_log(session_id).append(decision)
        return dataclasses.asdict(decision)

    def decision_list(self, session_id: str, stage: str | None = None) -> list[dict[str, Any]]:
        """Decisions recorded for a session, optionally only one stage."""
        log = self._decision_log(session_id)
        return log.for_stage(stage) if stage else log.read()

    # ------------------------------------------------------------------------------------------ storyboard gates
    def _gate_store(self, session_id: str) -> GateStore:
        return GateStore(self._session_file(session_id, "gates"))

    def _existing_gate(self, store: GateStore, scene_id: str) -> StoryboardGate:
        gate = store.get(scene_id)
        if gate is None:
            raise ValueError(f"no storyboard gate for scene: {scene_id!r}")
        return gate

    def storyboard_gate_append(
        self,
        session_id: str,
        scene_id: str,
        contact_sheet_path: str | None = None,
        takes: list[str] | None = None,
        prompts: list[str] | None = None,
        per_asset_cost: dict[str, float] | None = None,
        quality_scores: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Create or replace a scene's storyboard gate (contact sheet, takes, prompts, costs, scores)."""
        gate = StoryboardGate(
            scene_id=scene_id,
            contact_sheet_path=contact_sheet_path,
            takes=takes or [],
            prompts=prompts or [],
            per_asset_cost=per_asset_cost or {},
            quality_scores=quality_scores or {},
        )
        return dataclasses.asdict(self._gate_store(session_id).append(gate))

    def storyboard_gate_list(self, session_id: str) -> list[dict[str, Any]]:
        """All storyboard gates for a session."""
        return [dataclasses.asdict(gate) for gate in self._gate_store(session_id).list()]

    def storyboard_gate_approve(self, session_id: str, scene_id: str, by: str = "user") -> dict[str, Any]:
        """Mark a scene's gate approved by ``by``."""
        store = self._gate_store(session_id)
        return dataclasses.asdict(store.append(approve(self._existing_gate(store, scene_id), by)))

    def storyboard_gate_reject(self, session_id: str, scene_id: str, reason: str = "") -> dict[str, Any]:
        """Mark a scene's gate rejected with ``reason``."""
        store = self._gate_store(session_id)
        return dataclasses.asdict(store.append(reject(self._existing_gate(store, scene_id), reason)))

    def storyboard_gate_delete(self, session_id: str, scene_id: str) -> bool:
        """Delete a scene's gate; True when it existed."""
        return self._gate_store(session_id).delete(scene_id)

    # ------------------------------------------------------------------------------------------ events
    def _event_log(self, session_id: str) -> EventLog:
        return EventLog(self._session_file(session_id, "events"))

    def event_emit(self, session_id: str, kind: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Append one board event (kind + payload) to a session's event log."""
        return dataclasses.asdict(self._event_log(session_id).emit(kind, payload))

    def event_list(self, session_id: str, since: float | None = None) -> list[dict[str, Any]]:
        """Board events for a session, optionally only those at or after ``since`` (epoch seconds)."""
        log = self._event_log(session_id)
        return log.since(since) if since is not None else log.read()

    # ------------------------------------------------------------------------------------------ overrides
    def _override_store(self, session_id: str) -> OverrideStore:
        return OverrideStore(self._session_file(session_id, "overrides"))

    def override_set(self, session_id: str, clip_id: str, overrides: dict[str, Any]) -> dict[str, Any]:
        """Store hand edits for one clip/layer id (applied by ``film_convert`` with a session)."""
        store = self._override_store(session_id)
        store.set(clip_id, overrides)
        return store.get(clip_id)

    def override_list(self, session_id: str) -> dict[str, Any]:
        """Every stored override for a session, keyed by clip/layer id."""
        return self._override_store(session_id).read()

    def override_remove(self, session_id: str, clip_id: str) -> None:
        """Drop the stored overrides of one clip/layer id."""
        self._override_store(session_id).remove(clip_id)

    # ------------------------------------------------------------------------------------------ timelines
    def save_timeline(self, session_id: str, name: str, tl: Timeline) -> dict[str, Any]:
        check_name(name)
        check_timeline(tl)
        self.asset_map(session_id, tl)  # every referenced asset must exist now, not at render time
        self.store.save_timeline(session_id, name, tl.model_dump(mode="json"))
        return {
            "name": name,
            "frames": tl.duration_f,
            "duration_s": round(tl.duration_s, 3),
            "layers": len(tl.layers),
            "warnings": lint_timeline(tl),
        }

    def get_timeline(self, session_id: str, name: str) -> Timeline:
        check_name(name)
        return Timeline.model_validate(self.store.get_timeline(session_id, name))

    def graphics_add(self, session_id: str, name: str, spec: graphics.GraphicsSpec) -> dict[str, Any]:
        """Append a motion-graphics template to a stored timeline as editable layers."""
        tl = self.get_timeline(session_id, name)
        layers = graphics.unique_layers(graphics.template_layers(spec), {layer.id for layer in tl.layers})
        updated = tl.model_copy(update={"layers": [*tl.layers, *layers], "duration_f": max(tl.duration_f, spec.end_f)})
        saved = self.save_timeline(session_id, name, updated)
        return {"template": spec.template, "layer_ids": [layer.id for layer in layers], **saved}

    def math_render(
        self, session_id: str, expression: str, output: str, color: str = "#ffffff", font_size_px: int = 48
    ) -> SessionAsset:
        image = math_text.render_math(expression, color=color, font_size_px=font_size_px)
        blob = self.assets.ingest_bytes(png_bytes(image), "png")
        return self.store.link_asset(session_id, self.output_name(output, "png"), blob.sha256, {"source": "math"})

    def shot_recipe_list(self, category: str | None = None, query: str | None = None) -> list[dict[str, Any]]:
        items: list[shot_recipes.ShotRecipe] = list(shot_recipes.RECIPES)
        if category:
            items = [r for r in items if r.category == category]
        if query:
            items = [r for r in shot_recipes.search(query) if (not category or r.category == category)]
        return [
            {
                "id": r.id,
                "category": r.category,
                "one_liner": r.one_liner,
                "duration": r.duration,
                "energy": r.energy,
                "tags": r.tags,
            }
            for r in items
        ]

    def shot_recipe_get(self, recipe_id: str) -> dict[str, Any] | None:
        r = shot_recipes.get(recipe_id)
        if r is None:
            return None
        return {
            "id": r.id,
            "category": r.category,
            "one_liner": r.one_liner,
            "duration": r.duration,
            "energy": r.energy,
            "tags": r.tags,
        }

    def shot_recipe_apply(self, session_id: str, recipe_id: str, name: str) -> dict[str, Any]:
        """Create a session timeline from a shot recipe via the matching graphics template."""
        recipe = shot_recipes.get(recipe_id)
        if recipe is None:
            raise NotFoundError(f"shot recipe not found: {recipe_id}")
        timeline = shot_compose.compose_shot(recipe)
        saved = self.save_timeline(session_id, name, timeline)
        return {"recipe": recipe.id, "layers": len(timeline.layers), "end_f": timeline.duration_f, **saved}

    def confine_path(self, path: str, *, must_exist: bool = False) -> Path:
        """Resolve a server-side path and confine it to VICP_IMPORT_ROOTS.

        Tools that call core modules directly use this so they honour the same
        file boundary as the Service, for reads and writes alike.
        """
        resolved = _confine_to_roots(path, self.settings.import_roots)
        if must_exist and not resolved.is_file():
            raise ValueError(f"no such file: {resolved}")
        return resolved

    def media_probe(self, path: str, fps: int = 30) -> dict[str, Any]:
        """Duration of a media file in seconds and frames (fframes Duration::FromAudio/FromVideo).

        The path is confined to ``VICP_IMPORT_ROOTS`` like every other server-side
        path input; session assets are probed via their own tools instead.
        """
        source = resolve_import_path(path, self.settings.import_roots)
        info = ffmpeg.probe(self.settings.ffprobe, source)
        duration = float((info.get("format") or {}).get("duration", 0) or 0)
        if duration <= 0:
            raise ValueError(f"could not determine the duration of {path!r}")
        return {
            "path": str(source),
            "duration_s": round(duration, 6),
            "fps": fps,
            "duration_f": max(1, math.ceil(duration * fps)),
        }

    def timeline_fit(self, session_id: str, name: str) -> dict[str, Any]:
        """Extend a stored timeline to cover its last layer and audio end (fframes Duration::Auto).

        Only grows: a timeline that is already long enough is left unchanged.
        Audio without ``duration_s`` has unknown length and contributes only
        its start frame.
        """
        tl = self.get_timeline(session_id, name)
        fitted = max(tl.duration_f, tl.content_end_f)
        saved = self.save_timeline(session_id, name, tl.model_copy(update={"duration_f": fitted}))
        return {"duration_f": fitted, "old_duration_f": tl.duration_f, **saved}

    def shot_sequence_apply(
        self,
        session_id: str,
        name: str,
        recipe_ids: list[str] | None = None,
        total_frames: int = 900,
        arc: str = "promo-energy-arc",
        transition: TransitionType = "whip",
        slot_recipes: list[str] | None = None,
    ) -> dict[str, Any]:
        """Create a session timeline arranging several shot recipes in sequence."""
        timeline = shot_sequence.compose_sequence(
            recipe_ids, total_frames=total_frames, arc=arc, transition=transition, slot_recipes=slot_recipes
        )
        saved = self.save_timeline(session_id, name, timeline)
        return {"shots": len(timeline.transitions) + 1, "end_f": timeline.duration_f, **saved}

    def scene_apply(self, session_id: str, name: str, script: dict[str, Any]) -> dict[str, Any]:
        """Compile an ordered play/wait/section scene script into a session timeline."""
        compiled = scene.SceneScript.model_validate(script)
        timeline, sections = scene.compile_scene(compiled)
        saved = self.save_timeline(session_id, name, timeline)
        return {"sections": sections, "end_f": timeline.duration_f, **saved}

    def blender_bridge_probe(self, host: str = "127.0.0.1", port: int = 9876) -> dict[str, Any]:
        """Probe a live Blender MCP bridge socket (local by default)."""
        return {"available": blender_socket.bridge_available(host, port)}

    def blender_bridge_objects(self, host: str = "127.0.0.1", port: int = 9876) -> list[str]:
        """List object names in a live Blender session via its bridge socket."""
        with blender_socket.BlenderSocketClient(host, port) as client:
            return client.list_objects()

    def blender_bridge_execute(self, code: str, host: str = "127.0.0.1", port: int = 9876) -> dict[str, Any]:
        """Execute Python inside a live Blender session via its bridge socket (needs eval_enabled)."""
        if not self.runtime.eval_enabled:
            raise PermissionError("blender bridge code execution is disabled in the dashboard (eval_enabled)")
        with blender_socket.BlenderSocketClient(host, port) as client:
            return client.execute_code(code)

    def blender_bridge_snapshot(self, path: str, host: str = "127.0.0.1", port: int = 9876) -> dict[str, Any]:
        """Render a still from a live Blender session to ``path``, confined to the import roots."""
        dest = self.confine_path(path)
        with blender_socket.BlenderSocketClient(host, port) as client:
            return client.snapshot(str(dest))

    # ------------------------------------------------------------------------------------------ batch
    def _batch_cache(self, session_id: str) -> dict[str, str]:
        """The session's item cache: ``cache_key -> output asset name``."""
        try:
            stored = self.store.get_document(session_id, BATCH_CACHE_DOC)
        except NotFoundError:
            return {}
        entries = stored.get("entries")
        if not isinstance(entries, dict):
            return {}
        return {str(key): str(value) for key, value in entries.items()}

    def batch_process(
        self,
        session_id: str,
        recipe: BatchRecipe,
        output: str = "batch-report.json",
        *,
        dry_run: bool = False,
        force: bool = False,
    ) -> Job | dict[str, Any]:
        """Apply ``recipe`` to every matching session asset; a dry run returns the plan instead of a job.

        Each item runs the steps in order (output feeding the next), saves the final
        file as a session asset and records it in the cache so re-runs skip it.
        Per-item failures are reported in the report asset, never abort the batch.
        """
        assets = [(asset.name, asset.sha256) for asset in self.store.list_assets(session_id)]
        known = {name for name, _ in assets}
        cache = self._batch_cache(session_id)
        plan = plan_batch(assets, recipe, cache, known=known, force=force)
        if not plan["items"]:
            raise ValueError(f"no session assets match {recipe.glob!r}")
        if dry_run:
            return plan

        def make(ctx: JobContext, report: Path) -> dict[str, JsonValue]:
            results: list[dict[str, JsonValue]] = []
            work = self.settings.work_dir / ctx.job_id
            total = len(plan["items"])
            try:
                for index, item in enumerate(plan["items"], start=1):
                    if item["status"] == "cached":
                        results.append({"asset": item["asset"], "status": "cached", "output": item["cached_as"]})
                    else:
                        try:
                            current = self.resolve(session_id, item["asset"])
                            for step_index, step in enumerate(recipe.steps):
                                target = work / f"{item['key']}-{step_index}{Path(item['asset']).suffix or '.mp4'}"
                                target.parent.mkdir(parents=True, exist_ok=True)
                                getattr(ffmpeg_tools, step.tool)(input_path=current, output_path=target, **step.args)
                                current = target
                            saved = self.save_output(
                                session_id, item["output"], current, {"source": "batch", "recipe": plan["recipe"]}
                            )
                            cache[item["key"]] = saved.name
                            entries: dict[str, JsonValue] = dict(cache.items())
                            self.store.save_document(session_id, BATCH_CACHE_DOC, {"entries": entries})
                            results.append({"asset": item["asset"], "status": "done", "output": saved.name})
                        except Exception as exc:  # one bad item must not lose the rest of the batch
                            results.append(
                                {"asset": item["asset"], "status": "error", "error": f"{type(exc).__name__}: {exc}"}
                            )
                    ctx.progress(index / total, f"batch {index}/{total}")
                report.write_text(json.dumps({"recipe": plan["recipe"], "items": results}, indent=2), encoding="utf-8")
                done = sum(item["status"] == "done" for item in results)
                cached = sum(item["status"] == "cached" for item in results)
                return {"items": len(results), "done": done, "cached": cached, "errors": len(results) - done - cached}
            finally:
                shutil.rmtree(work, ignore_errors=True)

        return self._job_to_asset(PoolName.RENDER, "batch", session_id, output, {"recipe": plan["recipe"]}, make)

    def _render_timeline(self, session_id: str, name: str) -> Timeline:
        """The timeline with compound layers inlined (nested timelines resolved in this session)."""
        return expand_compound(
            self.get_timeline(session_id, name), lambda nested: self.get_timeline(session_id, nested)
        )

    def render_frame(self, session_id: str, name: str, frame: int) -> Image.Image:
        tl = self._render_timeline(session_id, name)
        mapping = self.asset_map(session_id, tl)
        comp = Compositor(tl, lambda ref: Path(mapping[ref]), self.settings.ffmpeg, self.settings.ffprobe)
        try:
            return Image.fromarray(comp.frame(min(max(frame, 0), tl.duration_f - 1)))
        finally:
            comp.close()

    def preview_frame(self, session_id: str, name: str, frame: int, width: int | None) -> bytes:
        img = self.render_frame(session_id, name, frame)
        if width and width < img.width:
            img.thumbnail((width, width * img.height // img.width))
        return png_bytes(img)

    def save_still(self, session_id: str, name: str, frame: int, output: str) -> SessionAsset:
        blob = self.assets.ingest_bytes(png_bytes(self.render_frame(session_id, name, frame)), "png")
        return self.store.link_asset(
            session_id,
            self.output_name(output, "png"),
            blob.sha256,
            {"source": "still", "timeline": name, "frame": frame},
        )

    def text_segment(self, text: str, language: str = "en") -> list[str]:
        """Split text into sentences (pySBD) for script lines, TTS chunking and pacing."""
        return segment_sentences(text, language)

    def film_convert(self, html: str, session_id: str | None = None) -> Timeline:
        """Parse film.html (OpenFilm subset) and convert it to a Timeline.

        With ``session_id``, that session's stored overrides are applied on top
        (hand edits stay separate from the generated timeline).
        """
        timeline = film_to_timeline(parse_film(html))
        if session_id is None:
            return timeline
        return self._override_store(session_id).apply(timeline)

    def film_export(self, session_id: str, timeline: str) -> str:
        """Serialize a stored timeline back to film.html (see film.writer for the lossy edges)."""
        return timeline_to_film(self.get_timeline(session_id, timeline))

    def nle_export(self, session_id: str, timeline: str, output: str = "timeline.xml") -> SessionAsset:
        """Export a stored timeline for an NLE, saved as a session asset.

        ``output`` ending in ``.otio`` writes OTIO JSON (lossless metadata);
        anything else writes FCP7 XML (Premiere/DaVinci import).
        Media references are asset names under the session uploads directory
        (relink them in the NLE); generator layers travel as metadata only.
        Needs the ``nle`` extra.
        """
        from .export_nle import export_fcp7_xml, export_otio_json  # lazy: optional extra

        tl = self.get_timeline(session_id, timeline)
        as_otio = Path(output).suffix.lower() == ".otio"
        out_name = self.output_name(output, "otio" if as_otio else "xml")
        self.settings.work_dir.mkdir(parents=True, exist_ok=True)
        suffix = ".otio" if as_otio else ".xml"
        fd, tmp_name = tempfile.mkstemp(dir=self.settings.work_dir, prefix="nle-", suffix=suffix)
        os.close(fd)
        tmp = Path(tmp_name)
        try:
            exporter = export_otio_json if as_otio else export_fcp7_xml
            exporter(tl, tmp, media_dir=str(self.settings.uploads_dir / session_id))
            return self.save_output(
                session_id,
                out_name,
                tmp,
                {"source": "nle", "timeline": timeline, "format": "otio" if as_otio else "fcp7"},
            )
        finally:
            tmp.unlink(missing_ok=True)

    def nle_import(self, session_id: str, asset: str, name: str = "imported") -> dict[str, Any]:
        """Import an OTIO JSON asset back into a stored timeline (the inverse of ``nle_export``).

        Reads the session asset as ``.otio`` JSON, maps it to a Timeline and saves
        it under ``name``. Needs the ``nle`` extra.
        """
        from .import_nle import import_otio_json  # lazy: optional extra

        return self.save_timeline(session_id, name, import_otio_json(self.resolve(session_id, asset)))

    def remotion_import(self, session_id: str, composition: dict[str, Any], name: str = "remotion") -> dict[str, Any]:
        """Import a Remotion-style JSON composition as a stored timeline."""
        return self.save_timeline(session_id, name, composition_to_timeline(composition))

    # ------------------------------------------------------------------------------------------ jobs
    def _work_file(self, job_id: str, suffix: str) -> Path:
        return self.settings.work_dir / f"{job_id}{suffix}"

    def _job_to_asset(
        self,
        pool: PoolName,
        kind: str,
        session_id: str,
        output: str,
        params: dict[str, JsonValue],
        make: Callable[[JobContext, Path], dict[str, JsonValue]],
    ) -> Job:
        """Submit a job whose function writes one file that becomes the session asset ``output``."""

        def work(ctx: JobContext) -> dict[str, JsonValue]:
            tmp = self._work_file(ctx.job_id, Path(output).suffix)
            try:
                info = make(ctx, tmp)
                asset = self.save_output(session_id, output, tmp, {"source": kind, **params})
                return {**info, "asset": asset.name, "sha256": asset.sha256}
            finally:
                tmp.unlink(missing_ok=True)

        return self.jobs.submit(pool, kind, {**params, "output": output}, work, session_id)

    @traced("render")
    def render(
        self,
        session_id: str,
        timeline: str,
        output: str,
        start_f: int = 0,
        end_f: int | None = None,
        draft: bool = False,
    ) -> Job:
        # Local snapshots: the (compound-expanded) timeline plus the runtime/settings in force at submit time.
        timeline_obj, runtime, settings = self._render_timeline(session_id, timeline), self.runtime, self.settings
        mapping, out_name = self.asset_map(session_id, timeline_obj), self.output_name(output, "mp4")

        def make(ctx: JobContext, out: Path) -> dict[str, JsonValue]:
            work = settings.work_dir / ctx.job_id
            try:
                spec = render.RenderSpec(
                    timeline_json=timeline_obj.model_dump_json(),
                    assets=mapping,
                    ffmpeg=settings.ffmpeg,
                    ffprobe=settings.ffprobe,
                    encoder=ffmpeg.pick_encoder(settings.ffmpeg, runtime.encoder),
                    crf=runtime.crf,
                    preset=runtime.preset,
                    workers=runtime.render_workers,
                    work_dir=str(work),
                    loudness_lufs=runtime.loudness_lufs,
                    start_f=start_f,
                    end_f=end_f,
                    draft=draft,
                )
                return render.render(spec, out, ctx.progress)
            finally:
                shutil.rmtree(work, ignore_errors=True)

        return self._job_to_asset(
            PoolName.RENDER,
            "render",
            session_id,
            out_name,
            {"timeline": timeline, "start_f": start_f, "end_f": end_f, "draft": draft},
            make,
        )

    def _resolve_voice_wav(self, session_id: str, speaker_asset: str | None, voice_id: str | None) -> Path | None:
        """Resolve the cloning sample: an enrolled voice id or a session asset, never both."""
        if voice_id is not None and speaker_asset is not None:
            raise ValueError("pass either voice_id or speaker_asset, not both")
        if voice_id is not None:
            return Path(self.store.get_voice(voice_id).sample_path)
        return self.resolve(session_id, speaker_asset) if speaker_asset else None

    @traced("tts")
    def tts(
        self,
        session_id: str,
        text: str,
        output: str,
        model: str | None = None,
        speaker_asset: str | None = None,
        language: str | None = None,
        speaker: str | None = None,
        voice_id: str | None = None,
        sentence_timings: bool = False,
        sentence_pause_s: float = 0.25,
    ) -> Job:
        runtime = self.runtime
        model = model or runtime.tts_model
        speaker_wav = self._resolve_voice_wav(session_id, speaker_asset, voice_id)
        if model.startswith("piper:") and speaker_wav is not None:
            raise ValueError("Piper voices are fixed single-speaker voices; voice cloning needs a coqui model")

        def make(ctx: JobContext, out: Path) -> dict[str, JsonValue]:
            ctx.progress(0.05, "loading model")
            if model.startswith("piper:"):
                info = piper.synthesize_piper(
                    self.models,
                    self.cache,
                    model=model,
                    text=text,
                    out=out,
                    limit=runtime.concurrency[PoolName.TTS],
                    auto_install=runtime.auto_install_models,
                    sentences=(text_segment.segment_sentences(text, language or "en") if sentence_timings else None),
                    pause_s=sentence_pause_s,
                    ffmpeg_bin=self.settings.ffmpeg,
                    ffprobe_bin=self.settings.ffprobe,
                )
                return {**info, "duration_s": float(ffmpeg.probe(self.settings.ffprobe, out)["format"]["duration"])}
            info = speech.synthesize(
                self.models,
                self.cache,
                model=model,
                text=text,
                out=out,
                device=runtime.device,
                limit=runtime.concurrency[PoolName.TTS],
                auto_install=runtime.auto_install_models,
                tos_agreed=runtime.coqui_tos_agreed,
                speaker_wav=speaker_wav,
                language=language,
                speaker=speaker,
                sentences=(text_segment.segment_sentences(text, language or "en") if sentence_timings else None),
                pause_s=sentence_pause_s,
                ffmpeg_bin=self.settings.ffmpeg,
                ffprobe_bin=self.settings.ffprobe,
            )
            return {**info, "duration_s": float(ffmpeg.probe(self.settings.ffprobe, out)["format"]["duration"])}

        return self._job_to_asset(
            PoolName.TTS, "tts", session_id, self.output_name(output, "wav"), {"model": model, "chars": len(text)}, make
        )

    @traced("stt")
    def stt(
        self, session_id: str, asset: str, output: str, model: str | None = None, language: str | None = None
    ) -> Job:
        runtime, src = self.runtime, self.resolve(session_id, asset)
        model = model or runtime.stt_model

        def make(ctx: JobContext, out: Path) -> dict[str, JsonValue]:
            ctx.progress(0.05, "loading model")
            result = speech.transcribe(
                self.models,
                self.cache,
                model=model,
                audio=src,
                ffmpeg_bin=self.settings.ffmpeg,
                device=runtime.device,
                limit=runtime.concurrency[PoolName.STT],
                auto_install=runtime.auto_install_models,
                language=language,
            )
            out.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            return result

        return self._job_to_asset(
            PoolName.STT, "stt", session_id, self.output_name(output, "json"), {"input": asset, "model": model}, make
        )

    def voice_enroll(
        self,
        session_id: str,
        name: str,
        sample_asset: str,
        language: str | None = None,
        consent: bool = False,
        note: str = "",
    ) -> Voice:
        """Enroll a cloning voice from a session asset.

        The sample is validated (WAV/MP3/M4A, 3s-120s) and streamed under
        ``uploads/voices`` (the ``UploadStore`` root, but outside its
        per-session dirs: a voice must outlive the session it was enrolled
        from, while UploadStore GC is session-scoped). The copy is atomic:
        a temp file in the same directory is replaced over the destination,
        so a failed copy never truncates the previously enrolled sample.
        """
        check_consent(consent)
        check_name(name)
        src = self.resolve(session_id, sample_asset)
        ext = check_extension(src)
        check_duration(sample_duration(self.settings.ffprobe, src))
        dest = voice_dest(self.settings.uploads_dir, name, ext)
        dest.parent.mkdir(parents=True, exist_ok=True)
        # Remember (do not yet delete) a previous sample under a different
        # extension: it is unlinked only after the new sample is in place
        # and saved, so a failed re-enroll never loses the working voice.
        old_path: Path | None = None
        with contextlib.suppress(NotFoundError):
            old = self.store.get_voice(name)
            if Path(old.sample_path) != dest:
                old_path = Path(old.sample_path)
        fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp")
        tmp = Path(tmp_name)
        try:
            with src.open("rb") as fin, os.fdopen(fd, "wb") as fout:
                shutil.copyfileobj(fin, fout, length=1024 * 1024)
            tmp.replace(dest)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        voice = Voice(
            id=name,
            name=name,
            model=self.runtime.tts_model,
            sample_path=str(dest),
            language=language,
            consent=True,
            note=note,
            created_at=time.time(),
        )
        saved = self.store.save_voice(voice)
        if old_path is not None:
            old_path.unlink(missing_ok=True)
        return saved

    def voice_list(self) -> list[Voice]:
        """All enrolled voices, ordered by name."""
        return self.store.list_voices()

    def voice_delete(self, name: str) -> None:
        """Delete an enrolled voice and its sample file."""
        check_name(name)
        voice = self.store.get_voice(name)
        sample = Path(voice.sample_path).resolve()
        if sample.is_relative_to(self.settings.voices_dir.resolve()):
            sample.unlink(missing_ok=True)
        self.store.delete_voice(name)

    def sfx(self, session_id: str, name: str, params: dict[str, JsonValue], output: str | None = None) -> Job:
        audio.SFX.parse(name, params)  # fail now, not inside the job

        def make(_ctx: JobContext, out: Path) -> dict[str, JsonValue]:
            samples = audio.synth(name, params)
            ffmpeg.write_wav(self.settings.ffmpeg, out, samples)
            return {"duration_s": round(len(samples) / audio.SR, 3)}

        return self._job_to_asset(
            PoolName.AUDIO,
            "sfx",
            session_id,
            self.output_name(output or name, "wav"),
            {"name": name, "params": params},
            make,
        )

    def audio_effects(self, session_id: str, asset: str, effects: list[Effect], output: str) -> Job:
        for effect in effects:
            audio.AUDIO_FX.parse(effect.name, effect.params)
        src = self.resolve(session_id, asset)

        def make(_ctx: JobContext, out: Path) -> dict[str, JsonValue]:
            samples = audio.apply_effects(ffmpeg.decode_audio(self.settings.ffmpeg, src), effects)
            ffmpeg.write_wav(self.settings.ffmpeg, out, samples)
            return {"duration_s": round(len(samples) / audio.SR, 3)}

        return self._job_to_asset(
            PoolName.AUDIO,
            "audio_effects",
            session_id,
            self.output_name(output, "wav"),
            {"input": asset, "effects": [effect.model_dump() for effect in effects]},
            make,
        )

    @traced("blender_render")
    def blender_render(self, session_id: str, scene: blender.BlenderScene, output: str) -> Job:
        mapping = {ref: str(self.resolve(session_id, ref)) for ref in scene.refs()}
        out_name = self.output_name(output, "png" if scene.frames == 1 else "mp4")
        settings, runtime = self.settings, self.runtime

        def make(ctx: JobContext, out: Path) -> dict[str, JsonValue]:
            frames = settings.work_dir / f"{ctx.job_id}-frames"
            try:
                ctx.progress(0.05, "rendering in Blender")
                info = blender.run(scene, mapping, frames, settings.blender)
                if scene.frames == 1:
                    shutil.copyfile(frames / "frame_0001.png", out)
                else:
                    enc = ffmpeg.pick_encoder(settings.ffmpeg, runtime.encoder)
                    ffmpeg.run(
                        [
                            settings.ffmpeg,
                            "-y",
                            "-v",
                            "error",
                            "-framerate",
                            str(scene.fps),
                            "-i",
                            str(frames / "frame_%04d.png"),
                            "-c:v",
                            enc,
                            *ffmpeg.encoder_args(enc, runtime.crf, runtime.preset),
                            "-pix_fmt",
                            "yuv420p",
                            "-movflags",
                            "+faststart",
                            str(out),
                        ]
                    )
                return info
            finally:
                shutil.rmtree(frames, ignore_errors=True)

        return self._job_to_asset(
            PoolName.BLENDER,
            "blender",
            session_id,
            out_name,
            {"frames": scene.frames, "size": [scene.width, scene.height]},
            make,
        )

    def install_model(self, engine: Engine, name: str) -> Job:
        tos = self.runtime.coqui_tos_agreed

        def work(ctx: JobContext) -> dict[str, JsonValue]:
            ctx.progress(0.05, f"downloading {name}")
            path = self.models.install(engine, name, tos)
            return {"engine": engine, "name": name, "path": str(path)}

        return self.jobs.submit(PoolName.INSTALL, "install", {"engine": engine, "name": name}, work)

    def remove_model(self, engine: Engine, name: str) -> None:
        self.cache.clear()
        self.models.remove(engine, name)

    def model_catalog(self) -> list[ModelInfo]:
        return self.models.catalog()

    # ------------------------------------------------------------------------------------------ custom functions
    def create_function(
        self, name: str, kind: sandbox.FunctionKind, description: str, source: str, replace: bool = False
    ) -> Function:
        sandbox.validate(name, source)
        if not replace:
            with contextlib.suppress(NotFoundError):
                self.store.get_function(name)
                raise ValueError(f"function {name!r} exists; pass replace=true to update it")
        return self.store.save_function(name, kind, description, source, sandbox.digest(source))

    def run_function(
        self, session_id: str, name: str, params: dict[str, JsonValue], input_asset: str | None, output: str | None
    ) -> Job:
        # Snapshot runtime once: the worker thread reads these values, never live config.
        runtime = self.runtime
        if not runtime.eval_enabled:
            raise PermissionError("custom functions are disabled in the dashboard (eval_enabled)")
        stored_fn = self.store.get_function(name)
        input_path = self.resolve(session_id, input_asset) if input_asset else None
        if stored_fn.kind in ("frame", "audio") and input_path is None:
            raise ValueError(f"a {stored_fn.kind} function needs input_asset")
        ext = _output_ext_for_function(stored_fn.kind, input_path)
        out_name = self.output_name(output or name, ext) if stored_fn.kind != "data" else None

        def work(ctx: JobContext) -> dict[str, JsonValue]:
            tmp = self._work_file(ctx.job_id, f".{ext}") if out_name else None
            try:
                result = sandbox.execute(
                    stored_fn.kind,
                    stored_fn.source,
                    params,
                    input_path=input_path,
                    output_path=tmp,
                    ffmpeg=self.settings.ffmpeg,
                    timeout_s=runtime.eval_timeout_s,
                    memory_mb=runtime.eval_memory_mb,
                    ffprobe=self.settings.ffprobe,
                )
                if tmp is None or out_name is None:
                    return {"result": result}
                asset = self.save_output(session_id, out_name, tmp, {"source": "function", "function": name})
                return {"result": result, "asset": asset.name, "sha256": asset.sha256}
            finally:
                if tmp:
                    tmp.unlink(missing_ok=True)

        return self.jobs.submit(PoolName.EVAL, "function", {"function": name, "params": params}, work, session_id)

    # ------------------------------------------------------------------------------------------ inspection
    def captions_export(
        self,
        session_id: str,
        words_asset: str,
        fmt: Literal["srt", "vtt", "ass"],
        output: str | None = None,
        width: int = 1920,
        height: int = 1080,
    ) -> SessionAsset:
        words = captions.load_words(json.loads(self.resolve(session_id, words_asset).read_text(encoding="utf-8")))
        match fmt:
            case "srt":
                text = captions.to_srt(words)
            case "vtt":
                text = captions.to_vtt(words)
            case "ass":
                text = captions.to_ass(words, width, height)
        blob = self.assets.ingest_bytes(text.encode(), fmt)
        name = self.output_name(output or f"{Path(words_asset).stem}.{fmt}", fmt)
        return self.store.link_asset(session_id, name, blob.sha256, {"source": "captions", "words": words_asset})

    def inspect_frame(self, session_id: str, asset: str, t: float, width: int | None) -> bytes:
        info = self.store.get_asset(session_id, asset) if not asset.startswith("sha256:") else None
        path = self.resolve(session_id, asset)
        kind = info.kind if info is not None else "video"
        if kind == "image":
            img = Image.open(path).convert("RGBA")
            if width and width < img.width:
                img.thumbnail((width, width * img.height // img.width))
            return png_bytes(img)
        return ffmpeg.frame_png(self.settings.ffmpeg, path, t, width)

    def contact_sheet(self, session_id: str, asset: str) -> bytes:
        return qc.contact_sheet(self.settings.ffmpeg, self.settings.ffprobe, self.resolve(session_id, asset))

    def quality_check(
        self, session_id: str, asset: str, min_s: float = 0.0, max_s: float | None = None
    ) -> dict[str, JsonValue]:
        return qc.report(
            self.settings.ffmpeg,
            self.settings.ffprobe,
            self.resolve(session_id, asset),
            min_s,
            max_s if max_s is not None else float("inf"),
            self.runtime.loudness_lufs,
        )

    # ------------------------------------------------------------------------------------------ health
    def health(self) -> dict[str, Any]:
        # Fast local snapshot first; one list_jobs scan (500 rows) feeds both
        # the status counts and the running-jobs list (was 2 scans, ~560 queries).
        resources = _resource_snapshot(self.settings.data_dir)
        jobs = self.store.list_jobs(_HEALTH_JOBS_SCAN)
        counts = summarize_job_statuses(jobs)
        return {
            "version": __version__,
            "uptime_s": round(time.time() - self.started_at),
            "mcp_enabled": self.runtime.mcp_enabled,
            "cpu": resources["cpu"],
            "ram": resources["ram"],
            "disk": resources["disk"],
            "gpus": _gpus(),
            "encoder": ffmpeg.pick_encoder(self.settings.ffmpeg, self.runtime.encoder),
            "engines": engine_availability(self.settings),
            "queues": self.jobs.stats(),
            "loaded_models": self.cache.loaded(),
            "cache": cache_stats(),
            "jobs": counts,
            "running": [job for job in jobs if job.status == JobStatus.RUNNING],
        }

    # --- enhancement / grading / reframe (Phase 3) ---
    def color_grade(self, session_id: str, asset: str, lut_path: str, output: str) -> dict[str, Any]:
        from .color_grade import apply_lut

        src = self.resolve(session_id, asset)
        name = self.output_name(output, "mp4")  # validate before building the path
        try:
            lut = resolve_import_path(lut_path, self.settings.import_roots)
        except (PermissionError, ValueError):
            return {"ok": False, "error": f"lut not found or outside the import roots: {lut_path}"}
        dest = self.settings.data_dir / "outputs" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        result = apply_lut(src, lut, dest)
        if not result.get("ok"):
            return result
        saved = self.save_output(session_id, name, dest, {"source": "color_grade"})
        return {"ok": True, "asset": saved.name, "sha256": saved.sha256, **result}

    def silence_cut(self, session_id: str, asset: str) -> dict[str, Any]:
        from .silence_cutter import cut_plan, detect_silence

        src = self.resolve(session_id, asset)
        import shutil
        import subprocess

        ffprobe = shutil.which("ffprobe")
        dur = 0.0
        if ffprobe:
            try:
                import json as _json

                out = subprocess.run(
                    [ffprobe, "-v", "error", "-show_format", "-of", "json", str(src)],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                dur = float((_json.loads(out.stdout or "{}").get("format", {}) or {}).get("duration", 0) or 0)
            except Exception:
                dur = 0.0
        intervals = detect_silence(src)
        plan = cut_plan(intervals, dur)
        return {"ok": True, "duration_s": dur, "silence_intervals": intervals, "kept_ranges": plan}

    def reframe(self, session_id: str, asset: str, dst_w: int, dst_h: int) -> dict[str, Any]:
        from .reframe import plan_reframe

        src = self.resolve(session_id, asset)
        # probe source dims
        import json as _json
        import shutil
        import subprocess

        ffprobe = shutil.which("ffprobe")
        sw, sh = 1920, 1080
        if ffprobe:
            try:
                out = subprocess.run(
                    [
                        ffprobe,
                        "-v",
                        "error",
                        "-select_streams",
                        "v:0",
                        "-show_entries",
                        "stream=width,height",
                        "-of",
                        "json",
                        str(src),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                st = (_json.loads(out.stdout or "{}").get("streams", [{}]) or [{}])[0]
                sw = int(st.get("width", sw))
                sh = int(st.get("height", sh))
            except Exception:
                import logging

                logging.getLogger("vicp.service").debug("probe failed", exc_info=True)
        plan = plan_reframe(sw, sh, dst_w, dst_h)
        return {"ok": True, "src": (sw, sh), "dst": (dst_w, dst_h), "ffmpeg_crop": plan.ffmpeg_crop()}

    def audio_enhance(
        self, session_id: str, asset: str, output: str, denoise: bool = True, normalize_lufs: float = -16.0
    ) -> dict[str, Any]:
        from .audio_enhance import enhance

        src = self.resolve(session_id, asset)
        name = self.output_name(output, "wav")  # validate before building the path
        dest = self.settings.data_dir / "outputs" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        result = enhance(src, dest, denoise=denoise, normalize_lufs=normalize_lufs)
        if not result.get("ok"):
            return result
        saved = self.save_output(session_id, name, dest, {"source": "audio_enhance"})
        return {"ok": True, "asset": saved.name, "sha256": saved.sha256, **result}

    def enhance_image(
        self, session_id: str, asset: str, op: str, output: str | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        from .enhance import remove_background, restore_face, upscale

        src = self.resolve(session_id, asset)
        if op not in {"upscale", "remove_bg", "restore_face"}:
            return {"ok": False, "error": f"unknown op: {op}"}
        # ``output`` is an asset name, never a caller-chosen path: the tool writes
        # into the confined outputs dir and the result is ingested as an asset.
        defaults = {
            "upscale": f"{src.stem}_x{int(kwargs.get('scale', 2))}.png",
            "remove_bg": f"{src.stem}_nobg.png",
            "restore_face": f"{src.stem}_restored.png",
        }
        name = self.output_name(output, "png") if output else check_name(defaults[op])
        dest = self.settings.data_dir / "outputs" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if op == "upscale":
            result = upscale(str(src), scale=int(kwargs.get("scale", 2)), output=str(dest))
        elif op == "remove_bg":
            result = remove_background(str(src), output=str(dest), threshold=int(kwargs.get("threshold", 230)))
        else:
            result = restore_face(str(src), output=str(dest))
        if not result.get("ok"):
            return result
        saved = self.save_output(session_id, name, dest, {"source": "enhance_image", "op": op})
        return {**result, "asset": saved.name, "sha256": saved.sha256}

    # --- post-render finishing: reframe / silence cut / audio mix ---
    def _finish_output(
        self, output: str, operation: Callable[[Path], dict[str, Any]]
    ) -> tuple[Path | None, dict[str, Any]]:
        """Run ``operation`` into a partial file, renaming it over the output on success.

        Returns the final path (None on failure) and the operation result. A
        failure only ever removes this call's partial file: a previous good
        output with the same name, or a concurrent run's file, is untouched.
        """
        name = self.output_name(output, "mp4")  # validate before building the path
        dest = self.settings.data_dir / "outputs" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        partial = dest.with_name(f".{dest.stem}.partial{dest.suffix}")
        result = operation(partial)
        if not result.get("ok"):
            partial.unlink(missing_ok=True)
            return None, result
        partial.replace(dest)
        return dest, result

    def finish_reframe(self, session_id: str, asset: str, dst_w: int, dst_h: int, output: str) -> dict[str, Any]:
        from .media.finish import apply_reframe
        from .reframe import plan_reframe

        src = self.resolve(session_id, asset)
        info = self.store.get_asset(session_id, asset) if not asset.startswith("sha256:") else None
        sw, sh = 1920, 1080
        if info is not None and info.meta.get("width") and info.meta.get("height"):
            sw, sh = int(info.meta["width"]), int(info.meta["height"])
        else:
            # Stored metadata can be missing (sha256: refs, assets linked without
            # dimensions): probe the real video stream instead of guessing 1080p.
            try:
                stream = next(
                    s for s in ffmpeg.probe(self.settings.ffprobe, src)["streams"] if s.get("codec_type") == "video"
                )
            except (OSError, ffmpeg.FFmpegError, StopIteration, KeyError, TypeError, ValueError):
                pass  # unreadable media keeps the conservative default plan
            else:
                sw, sh = ffmpeg.display_size(stream)  # rotation-aware: phone videos are stored sideways
        plan = plan_reframe(sw, sh, dst_w, dst_h)
        dest, result = self._finish_output(
            output, lambda path: apply_reframe(src, path, plan.ffmpeg_crop(), self.settings.ffmpeg)
        )
        if dest is None:
            return result
        saved = self.save_output(session_id, dest.name, dest, {"source": "finish_reframe"})
        return {"ok": True, "asset": saved.name, "sha256": saved.sha256, "crop": plan.ffmpeg_crop(), **result}

    def finish_silence_cut(self, session_id: str, asset: str, output: str) -> dict[str, Any]:
        from .media.finish import apply_silence_cut
        from .silence_cutter import cut_plan, detect_silence

        src = self.resolve(session_id, asset)
        # The cut plan needs the real duration; a failed probe must surface
        # instead of silently planning against a zero-length timeline. Probe
        # before the expensive silence detection so a bad file fails fast.
        try:
            duration = float((ffmpeg.probe(self.settings.ffprobe, src).get("format") or {}).get("duration", 0) or 0)
        except (OSError, ffmpeg.FFmpegError, ValueError) as exc:
            return {"ok": False, "error": f"ffprobe failed: {exc}"}
        if duration <= 0:
            return {"ok": False, "error": "could not determine duration"}
        ranges = cut_plan(detect_silence(src, ffmpeg_bin=self.settings.ffmpeg), duration)
        dest, result = self._finish_output(
            output, lambda path: apply_silence_cut(src, path, ranges, self.settings.ffmpeg, self.settings.ffprobe)
        )
        if dest is None:
            return result
        saved = self.save_output(session_id, dest.name, dest, {"source": "finish_silence_cut"})
        return {"ok": True, "asset": saved.name, "sha256": saved.sha256, "ranges": ranges, **result}

    def finish_audio_mix(
        self, session_id: str, video: str, tracks: list[dict[str, Any]], output: str
    ) -> dict[str, Any]:
        from .media.finish import apply_audio_mix

        src = self.resolve(session_id, video)
        resolved: list[tuple[str, float]] = []
        for t in tracks:
            gain = t.get("gain_db", 0.0)
            gain = 0.0 if gain is None else float(gain)
            if not math.isfinite(gain):
                raise ValueError(f"gain_db must be finite, got {gain!r}")
            resolved.append((str(self.resolve(session_id, str(t.get("asset", "")))), gain))
        dest, result = self._finish_output(
            output, lambda path: apply_audio_mix(src, resolved, path, self.settings.ffmpeg)
        )
        if dest is None:
            return result
        saved = self.save_output(session_id, dest.name, dest, {"source": "finish_audio_mix"})
        return {"ok": True, "asset": saved.name, "sha256": saved.sha256, **result}

    # --- ffmpeg-skill operations (typed file ops over session assets) ---
    def _ffmpeg_tool(
        self,
        session_id: str,
        output: str,
        default_ext: str,
        source: str,
        operation: Callable[[Path], dict[str, Any]],
    ) -> dict[str, Any]:
        """Run a path-based ffmpeg operation into a temp file, then link it as a session asset."""
        suffix = Path(output).suffix or f".{default_ext}"
        self.settings.work_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=self.settings.work_dir, prefix="ffmpeg-tool-", suffix=suffix)
        os.close(fd)
        tmp = Path(tmp_name)
        tmp.unlink()  # the operation's own guard_output owns creation from here
        try:
            result = operation(tmp)
            saved = self.save_output(session_id, self.output_name(output, default_ext), tmp, {"source": source})
            return {"ok": True, "asset": saved.name, "sha256": saved.sha256, **result}
        finally:
            tmp.unlink(missing_ok=True)

    def ffmpeg_cut(self, session_id: str, asset: str, ranges: list[list[float]], output: str) -> dict[str, Any]:
        from .media.ffmpeg_tools import cut_ranges

        src = self.resolve(session_id, asset)
        kept = [(float(item[0]), float(item[1])) for item in ranges]
        return self._ffmpeg_tool(
            session_id,
            output,
            "mp4",
            "ffmpeg_cut",
            lambda dest: cut_ranges(
                src, kept, dest, ffmpeg_bin=self.settings.ffmpeg, ffprobe_bin=self.settings.ffprobe
            ),
        )

    def ffmpeg_concat(
        self,
        session_id: str,
        assets: list[str],
        output: str,
        transition: Literal["none", "fade"] = "none",
        transition_duration_s: float = 0.5,
        width: int | None = None,
        height: int | None = None,
        fps: float | None = None,
    ) -> dict[str, Any]:
        from .media.ffmpeg_tools import concat_media

        sources = [self.resolve(session_id, asset) for asset in assets]
        return self._ffmpeg_tool(
            session_id,
            output,
            "mp4",
            "ffmpeg_concat",
            lambda dest: concat_media(
                sources,
                dest,
                transition=transition,
                transition_duration_s=transition_duration_s,
                width=width,
                height=height,
                fps=fps,
                ffmpeg_bin=self.settings.ffmpeg,
                ffprobe_bin=self.settings.ffprobe,
            ),
        )

    def ffmpeg_cropdetect(
        self, session_id: str, asset: str, start_s: float = 0.0, duration_s: float = 1.0, black_threshold: int = 24
    ) -> dict[str, Any]:
        from .media.ffmpeg_tools import cropdetect

        return cropdetect(
            self.resolve(session_id, asset),
            start_s=start_s,
            duration_s=duration_s,
            black_threshold=black_threshold,
            ffmpeg_bin=self.settings.ffmpeg,
            ffprobe_bin=self.settings.ffprobe,
        )

    def ffmpeg_deinterlace(
        self,
        session_id: str,
        asset: str,
        output: str,
        mode: Literal["frame", "field"] = "frame",
        parity: Literal["auto", "tff", "bff", "0", "1"] | None = None,
    ) -> dict[str, Any]:
        from .media.ffmpeg_tools import deinterlace

        src = self.resolve(session_id, asset)
        return self._ffmpeg_tool(
            session_id,
            output,
            "mp4",
            "ffmpeg_deinterlace",
            lambda dest: deinterlace(
                src, dest, mode=mode, parity=parity, ffmpeg_bin=self.settings.ffmpeg, ffprobe_bin=self.settings.ffprobe
            ),
        )

    def ffmpeg_denoise(
        self,
        session_id: str,
        asset: str,
        output: str,
        strength: Literal["low", "medium", "high"] = "medium",
    ) -> dict[str, Any]:
        from .media.ffmpeg_tools import denoise_video

        src = self.resolve(session_id, asset)
        return self._ffmpeg_tool(
            session_id,
            output,
            "mp4",
            "ffmpeg_denoise",
            lambda dest: denoise_video(
                src, dest, strength=strength, ffmpeg_bin=self.settings.ffmpeg, ffprobe_bin=self.settings.ffprobe
            ),
        )

    def ffmpeg_redact(
        self,
        session_id: str,
        asset: str,
        output: str,
        x: int,
        y: int,
        width: int,
        height: int,
        mode: Literal["blur", "pixelate", "delogo"] = "blur",
        pixel_size: int = 8,
    ) -> dict[str, Any]:
        from .media.ffmpeg_tools import redact_rect

        src = self.resolve(session_id, asset)
        return self._ffmpeg_tool(
            session_id,
            output,
            "mp4",
            "ffmpeg_redact",
            lambda dest: redact_rect(
                src,
                dest,
                x=x,
                y=y,
                width=width,
                height=height,
                mode=mode,
                pixel_size=pixel_size,
                ffmpeg_bin=self.settings.ffmpeg,
                ffprobe_bin=self.settings.ffprobe,
            ),
        )

    def ffmpeg_straighten(
        self, session_id: str, asset: str, output: str, degrees: float, fit: Literal["crop", "pad"] = "crop"
    ) -> dict[str, Any]:
        from .media.ffmpeg_tools import straighten

        src = self.resolve(session_id, asset)
        return self._ffmpeg_tool(
            session_id,
            output,
            "mp4",
            "ffmpeg_straighten",
            lambda dest: straighten(
                src, dest, degrees, fit=fit, ffmpeg_bin=self.settings.ffmpeg, ffprobe_bin=self.settings.ffprobe
            ),
        )

    def ffmpeg_reverse(self, session_id: str, asset: str, output: str, audio: bool = True) -> dict[str, Any]:
        from .media.ffmpeg_tools import reverse_media

        src = self.resolve(session_id, asset)
        return self._ffmpeg_tool(
            session_id,
            output,
            "mp4",
            "ffmpeg_reverse",
            lambda dest: reverse_media(
                src, dest, audio=audio, ffmpeg_bin=self.settings.ffmpeg, ffprobe_bin=self.settings.ffprobe
            ),
        )

    def ffmpeg_pad(
        self, session_id: str, asset: str, output: str, start_s: float = 0.0, end_s: float = 0.0
    ) -> dict[str, Any]:
        from .media.ffmpeg_tools import pad_timeline

        src = self.resolve(session_id, asset)
        return self._ffmpeg_tool(
            session_id,
            output,
            "mp4",
            "ffmpeg_pad",
            lambda dest: pad_timeline(
                src,
                dest,
                start_s=start_s,
                end_s=end_s,
                ffmpeg_bin=self.settings.ffmpeg,
                ffprobe_bin=self.settings.ffprobe,
            ),
        )

    def ffmpeg_freeze(
        self,
        session_id: str,
        asset: str,
        output: str,
        at_s: float = 0.0,
        hold_s: float = 1.0,
        mode: Literal["insert", "extend"] = "insert",
    ) -> dict[str, Any]:
        from .media.ffmpeg_tools import freeze_frame

        src = self.resolve(session_id, asset)
        return self._ffmpeg_tool(
            session_id,
            output,
            "mp4",
            "ffmpeg_freeze",
            lambda dest: freeze_frame(
                src,
                dest,
                at_s=at_s,
                hold_s=hold_s,
                mode=mode,
                ffmpeg_bin=self.settings.ffmpeg,
                ffprobe_bin=self.settings.ffprobe,
            ),
        )

    def delivery_check(
        self,
        session_id: str,
        asset: str,
        platform: str,
        max_duration_s: float | None = None,
        max_mb: float | None = None,
        content: bool = False,
    ) -> dict[str, Any]:
        from .media.ffmpeg_tools import delivery_check as check_delivery

        return check_delivery(
            self.resolve(session_id, asset),
            platform,
            max_duration_s=max_duration_s,
            max_mb=max_mb,
            content=content,
            ffmpeg_bin=self.settings.ffmpeg,
            ffprobe_bin=self.settings.ffprobe,
        )

    def ffmpeg_export(
        self,
        session_id: str,
        asset: str,
        output: str,
        preset: str,
        fit: Literal["pad", "crop", "stretch"] = "pad",
        normalize: bool = True,
    ) -> dict[str, Any]:
        from .media.ffmpeg_tools import export_preset

        src = self.resolve(session_id, asset)
        return self._ffmpeg_tool(
            session_id,
            output,
            "mp4",
            "ffmpeg_export",
            lambda dest: export_preset(
                src,
                dest,
                preset,
                fit=fit,
                normalize=normalize,
                ffmpeg_bin=self.settings.ffmpeg,
                ffprobe_bin=self.settings.ffprobe,
            ),
        )

    def ffmpeg_proxy(
        self,
        session_id: str,
        asset: str,
        output: str,
        width: int | None = None,
        scale: float | None = None,
        quality: int = 30,
        fps: float | None = None,
        no_audio: bool = False,
        gop: int | None = None,
    ) -> dict[str, Any]:
        from .media.ffmpeg_tools import make_proxy

        src = self.resolve(session_id, asset)
        return self._ffmpeg_tool(
            session_id,
            output,
            "mp4",
            "ffmpeg_proxy",
            lambda dest: make_proxy(
                src,
                dest,
                width=width,
                scale=scale,
                quality=quality,
                fps=fps,
                no_audio=no_audio,
                gop=gop,
                ffmpeg_bin=self.settings.ffmpeg,
                ffprobe_bin=self.settings.ffprobe,
            ),
        )

    def background_clip(
        self,
        session_id: str,
        output: str,
        duration_s: float,
        width: int,
        height: int,
        fps: float = 30.0,
        color: str | None = None,
        gradient: list[str] | None = None,
        angle_deg: float = 0.0,
        transparent: bool = False,
    ) -> dict[str, Any]:
        """Generate a background asset (solid, gradient or transparent) - no input needed."""
        from .media.ffmpeg_tools import make_background

        pair = (gradient[0], gradient[1]) if gradient is not None else None
        return self._ffmpeg_tool(
            session_id,
            output,
            "mp4",
            "background_clip",
            lambda dest: make_background(
                dest,
                duration_s=duration_s,
                width=width,
                height=height,
                fps=fps,
                color=color,
                gradient=pair,
                angle_deg=angle_deg,
                transparent=transparent,
                ffmpeg_bin=self.settings.ffmpeg,
                ffprobe_bin=self.settings.ffprobe,
            ),
        )

    def still_clip(
        self,
        session_id: str,
        asset: str,
        output: str,
        duration_s: float,
        width: int | None = None,
        height: int | None = None,
        fps: float = 30.0,
        zoom: Literal["in", "out"] | None = None,
        zoom_amount: float = 1.3,
        pan: Literal["left", "right", "up", "down"] | None = None,
    ) -> dict[str, Any]:
        """Turn an image asset into a silent clip (optional Ken Burns zoom/pan)."""
        from .media.ffmpeg_tools import still_to_clip

        src = self.resolve(session_id, asset)
        return self._ffmpeg_tool(
            session_id,
            output,
            "mp4",
            "still_clip",
            lambda dest: still_to_clip(
                src,
                dest,
                duration_s=duration_s,
                width=width,
                height=height,
                fps=fps,
                zoom=zoom,
                zoom_amount=zoom_amount,
                pan=pan,
                ffmpeg_bin=self.settings.ffmpeg,
                ffprobe_bin=self.settings.ffprobe,
            ),
        )

    def sequence_clip(
        self,
        session_id: str,
        frames_dir: str,
        pattern: str,
        output: str,
        fps: float = 30.0,
    ) -> dict[str, Any]:
        """Assemble a numbered image sequence from a server folder into an asset.

        ``frames_dir`` is confined to ``VICP_IMPORT_ROOTS`` like ``asset_import(path=...)``.
        """
        from .media.ffmpeg_tools import sequence_to_video

        directory = Path(frames_dir).expanduser().resolve()
        if not any(directory.is_relative_to(root.expanduser().resolve()) for root in self.settings.import_roots):
            raise PermissionError("path is outside the server's VICP_IMPORT_ROOTS")
        return self._ffmpeg_tool(
            session_id,
            output,
            "mp4",
            "sequence_clip",
            lambda dest: sequence_to_video(
                directory, pattern, dest, fps=fps, ffmpeg_bin=self.settings.ffmpeg, ffprobe_bin=self.settings.ffprobe
            ),
        )

    def look_sheet(
        self,
        session_id: str,
        asset: str,
        output: str,
        times: list[float] | None = None,
        cols: int = 4,
        rows: int = 3,
        tile_w: int = 320,
        compare_asset: str | None = None,
    ) -> dict[str, Any]:
        """Contact sheet (optionally before/after against another asset) saved as a PNG asset."""
        from .media.ffmpeg_tools import look_frames

        src = self.resolve(session_id, asset)
        other = str(self.resolve(session_id, compare_asset)) if compare_asset else None
        return self._ffmpeg_tool(
            session_id,
            output,
            "png",
            "look_sheet",
            lambda dest: look_frames(
                src,
                dest,
                times=times,
                cols=cols,
                rows=rows,
                tile_w=tile_w,
                compare_path=other,
                ffmpeg_bin=self.settings.ffmpeg,
                ffprobe_bin=self.settings.ffprobe,
            ),
        )

    def grid_composite(
        self, session_id: str, assets: list[str], output: str, cols: int = 2, cell_w: int = 480, cell_h: int = 270
    ) -> dict[str, Any]:
        """Composite one frame of each asset into a labelled grid PNG asset."""
        from .media.ffmpeg_tools import grid_composite

        sources = [self.resolve(session_id, asset) for asset in assets]
        return self._ffmpeg_tool(
            session_id,
            output,
            "png",
            "grid_composite",
            lambda dest: grid_composite(
                sources,
                dest,
                cols=cols,
                cell_w=cell_w,
                cell_h=cell_h,
                ffmpeg_bin=self.settings.ffmpeg,
                ffprobe_bin=self.settings.ffprobe,
            ),
        )

    def waveform(
        self,
        session_id: str,
        asset: str,
        output: str,
        mode: Literal["waveform", "spectrum"] = "waveform",
        width: int = 1280,
        height: int = 720,
        at_s: float | None = None,
        window_s: float = 5.0,
    ) -> dict[str, Any]:
        """Waveform/spectrum video (or a PNG still at at_s) from an asset's audio."""
        from .media.ffmpeg_tools import waveform_video

        src = self.resolve(session_id, asset)
        default_ext = "png" if at_s is not None else "mp4"
        return self._ffmpeg_tool(
            session_id,
            output,
            default_ext,
            "waveform",
            lambda dest: waveform_video(
                src,
                dest,
                mode=mode,
                width=width,
                height=height,
                at_s=at_s,
                window_s=window_s,
                ffmpeg_bin=self.settings.ffmpeg,
                ffprobe_bin=self.settings.ffprobe,
            ),
        )

    def sphere_view(
        self, session_id: str, asset: str, output: str, yaw: float = 0.0, pitch: float = 0.0, h_fov: float = 90.0
    ) -> dict[str, Any]:
        """Flat rectilinear viewport from a 360 video asset."""
        from .media.ffmpeg_tools import sphere_view

        src = self.resolve(session_id, asset)
        return self._ffmpeg_tool(
            session_id,
            output,
            "mp4",
            "sphere_view",
            lambda dest: sphere_view(
                src,
                dest,
                yaw=yaw,
                pitch=pitch,
                h_fov=h_fov,
                ffmpeg_bin=self.settings.ffmpeg,
                ffprobe_bin=self.settings.ffprobe,
            ),
        )

    def stabilize(
        self, session_id: str, asset: str, output: str, shakiness: int = 5, accuracy: int = 9, smoothing: int = 10
    ) -> dict[str, Any]:
        """Two-pass stabilisation of a video asset."""
        from .media.ffmpeg_tools import stabilize_video

        src = self.resolve(session_id, asset)
        return self._ffmpeg_tool(
            session_id,
            output,
            "mp4",
            "stabilize",
            lambda dest: stabilize_video(
                src,
                dest,
                shakiness=shakiness,
                accuracy=accuracy,
                smoothing=smoothing,
                ffmpeg_bin=self.settings.ffmpeg,
                ffprobe_bin=self.settings.ffprobe,
            ),
        )

    def speed_ramp(self, session_id: str, asset: str, output: str, segments: list[list[float]]) -> dict[str, Any]:
        """Per-segment constant-speed ramp ([start_s, end_s, factor] rows)."""
        from .media.ffmpeg_tools import speed_ramp

        src = self.resolve(session_id, asset)
        parsed = [(float(row[0]), float(row[1]), float(row[2])) for row in segments]
        return self._ffmpeg_tool(
            session_id,
            output,
            "mp4",
            "speed_ramp",
            lambda dest: speed_ramp(
                src, dest, parsed, ffmpeg_bin=self.settings.ffmpeg, ffprobe_bin=self.settings.ffprobe
            ),
        )

    def loop(
        self,
        session_id: str,
        asset: str,
        output: str,
        times: int | None = None,
        duration_s: float | None = None,
        crossfade_s: float = 0.0,
        boomerang: bool = False,
    ) -> dict[str, Any]:
        """Repeat an asset (times or duration), with optional crossfade or boomerang."""
        from .media.ffmpeg_tools import loop_clip

        src = self.resolve(session_id, asset)
        return self._ffmpeg_tool(
            session_id,
            output,
            "mp4",
            "loop",
            lambda dest: loop_clip(
                src,
                dest,
                times=times,
                duration_s=duration_s,
                crossfade_s=crossfade_s,
                boomerang=boomerang,
                ffmpeg_bin=self.settings.ffmpeg,
                ffprobe_bin=self.settings.ffprobe,
            ),
        )

    def broll(
        self, session_id: str, main_asset: str, broll_asset: str, windows: list[list[float]], output: str
    ) -> dict[str, Any]:
        """Show a B-roll asset over the A-roll during each window."""
        from .media.ffmpeg_tools import broll_insert

        main = self.resolve(session_id, main_asset)
        broll = self.resolve(session_id, broll_asset)
        parsed = [(float(row[0]), float(row[1])) for row in windows]
        return self._ffmpeg_tool(
            session_id,
            output,
            "mp4",
            "broll",
            lambda dest: broll_insert(
                main, broll, parsed, dest, ffmpeg_bin=self.settings.ffmpeg, ffprobe_bin=self.settings.ffprobe
            ),
        )

    def tone_map(
        self, session_id: str, asset: str, output: str, algorithm: Literal["hable", "mobius", "reinhard"] = "hable"
    ) -> dict[str, Any]:
        """Tone-map an HDR asset to SDR BT.709 as a new session asset."""
        from .media.ffmpeg_tools import tone_map_to_sdr

        src = self.resolve(session_id, asset)
        return self._ffmpeg_tool(
            session_id,
            output,
            "mp4",
            "tone_map",
            lambda dest: tone_map_to_sdr(
                src, dest, algorithm=algorithm, ffmpeg_bin=self.settings.ffmpeg, ffprobe_bin=self.settings.ffprobe
            ),
        )

    def legalize(
        self, session_id: str, asset: str, output: str, standard: Literal["bt709", "ebu-r103"] = "bt709"
    ) -> dict[str, Any]:
        """Clamp an asset to broadcast-legal levels as a new session asset."""
        from .media.ffmpeg_tools import legalize_range

        src = self.resolve(session_id, asset)
        return self._ffmpeg_tool(
            session_id,
            output,
            "mp4",
            "legalize",
            lambda dest: legalize_range(
                src, dest, standard=standard, ffmpeg_bin=self.settings.ffmpeg, ffprobe_bin=self.settings.ffprobe
            ),
        )

    def measure_levels(self, session_id: str, asset: str) -> dict[str, Any]:
        """Min/max luma and chroma of an asset and whether any sample is out of legal range."""
        from .media.ffmpeg_tools import measure_levels as measure

        return measure(
            self.resolve(session_id, asset), ffmpeg_bin=self.settings.ffmpeg, ffprobe_bin=self.settings.ffprobe
        )

    def apply_grade(
        self,
        session_id: str,
        asset: str,
        output: str,
        exposure: float = 0.0,
        contrast: float = 1.0,
        saturation: float = 1.0,
        gamma: float = 1.0,
        brightness: float = 0.0,
        lut_asset: str | None = None,
    ) -> dict[str, Any]:
        """Primary colour correction (plus an optional session .cube LUT) as a new session asset."""
        from .media.ffmpeg_tools import apply_grade as grade

        src = self.resolve(session_id, asset)
        lut_path = str(self.resolve(session_id, lut_asset)) if lut_asset else None
        return self._ffmpeg_tool(
            session_id,
            output,
            "mp4",
            "apply_grade",
            lambda dest: grade(
                src,
                dest,
                exposure=exposure,
                contrast=contrast,
                saturation=saturation,
                gamma=gamma,
                brightness=brightness,
                lut_path=lut_path,
                ffmpeg_bin=self.settings.ffmpeg,
                ffprobe_bin=self.settings.ffprobe,
            ),
        )

    def audio_align(
        self,
        session_id: str,
        reference_asset: str,
        other_asset: str,
        max_offset_s: float = 10.0,
        windows: float = 0.0,
    ) -> dict[str, Any]:
        """Offset (seconds) of one audio asset relative to another by cross-correlation.

        ``windows`` (seconds > 0) aligns each window separately and returns the
        per-window offsets plus the fitted clock drift, for recordings whose
        clocks drift apart over a long take.
        """
        from .media.audio import align_audio, align_audio_windows, fit_drift

        reference = ffmpeg.decode_audio(self.settings.ffmpeg, self.resolve(session_id, reference_asset))
        other = ffmpeg.decode_audio(self.settings.ffmpeg, self.resolve(session_id, other_asset))
        if windows > 0:
            offsets = align_audio_windows(reference, other, window_s=windows, max_offset_s=max_offset_s)
            return {"windows": offsets, "drift": fit_drift(offsets)}
        return align_audio(reference, other, max_offset_s=max_offset_s)

    def metadata_write(
        self,
        session_id: str,
        asset: str,
        output: str,
        chapters_text: str = "",
        tags: dict[str, str] | None = None,
        clear_chapters: bool = False,
    ) -> dict[str, Any]:
        """Write chapters (``TIME TITLE`` lines) and title/artist/... tags onto a copy of an asset."""
        from .media.ffmpeg_tools import parse_chapters, write_metadata

        src = self.resolve(session_id, asset)
        chapters = parse_chapters(chapters_text) if chapters_text.strip() else None
        return self._ffmpeg_tool(
            session_id,
            output,
            Path(asset).suffix.lstrip(".") or "mp4",
            "metadata_write",
            lambda dest: write_metadata(
                src,
                dest,
                chapters=chapters,
                tags=tags,
                clear_chapters=clear_chapters,
                ffmpeg_bin=self.settings.ffmpeg,
                ffprobe_bin=self.settings.ffprobe,
            ),
        )

    # --- ffmpeg-skill doctor / review report / multicam ---
    def doctor(self) -> dict[str, Any]:
        """ffmpeg capability report for this machine (filters, encoders, extras)."""
        from .media.ffmpeg_tools import doctor as run_doctor

        return run_doctor(self.settings.ffmpeg, self.settings.ffprobe)

    def review_report(self, session_id: str, asset: str, output: str, platform: str | None = None) -> dict[str, Any]:
        """HTML delivery report (facts, loudness, optional platform rows) saved as a session asset."""
        from .media.ffmpeg_tools import review_report as build_report

        src = self.resolve(session_id, asset)
        html = build_report(
            src,
            platform=platform,
            title=f"vicp review - {asset}",
            ffmpeg_bin=self.settings.ffmpeg,
            ffprobe_bin=self.settings.ffprobe,
        )
        blob = self.assets.ingest_bytes(html.encode("utf-8"), "html")
        saved = self.store.link_asset(
            session_id, self.output_name(output, "html"), blob.sha256, {"source": "review_report", "asset": asset}
        )
        return {"ok": True, "asset": saved.name, "sha256": saved.sha256, "bytes": len(html)}

    def multicam_sync(
        self, session_id: str, assets: list[str], reference_index: int = 0, windows: float = 0.0
    ) -> list[dict[str, Any]]:
        """Align several session recordings by audio cross-correlation (offsets + confidence).

        ``windows`` (seconds > 0) also fits each camera's clock drift.
        """
        from .media.ffmpeg_tools import sync_cameras

        paths = [self.resolve(session_id, asset) for asset in assets]
        return sync_cameras(
            paths,
            reference_index=reference_index,
            windows=windows,
            ffmpeg_bin=self.settings.ffmpeg,
            ffprobe_bin=self.settings.ffprobe,
        )

    def multicam_cut(
        self,
        session_id: str,
        cameras: list[str],
        offsets: list[float],
        switch_list: list[list[float]],
        output: str,
        drifts: list[float] | None = None,
    ) -> dict[str, Any]:
        """Cut a multicam edit from (start_s, end_s, camera) rows into a session asset.

        ``drifts`` adds each camera's clock-drift slope from :meth:`multicam_sync`
        (pass its ``drift_intercept_s`` values as ``offsets``).
        """
        from .media.ffmpeg_tools import multicam_cut as cut_multicam

        paths = [self.resolve(session_id, camera) for camera in cameras]
        switches: list[tuple[float, float, int]] = []
        for row in switch_list:
            if not isinstance(row, (list, tuple)) or len(row) != 3:
                raise ValueError(f"switch row needs [start_s, end_s, camera], got {row!r}")
            values: list[float] = []
            for value in row:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(f"switch values must be numbers, got {row!r}")
                values.append(float(value))
            start_s, end_s, camera_f = values
            if not (math.isfinite(start_s) and math.isfinite(end_s)):
                raise ValueError(f"switch times must be finite, got {row!r}")
            if not camera_f.is_integer():
                raise ValueError(f"camera index must be an integer, got {row[2]!r}")
            if camera_f < 0:
                raise ValueError(f"camera index must be non-negative, got {row[2]!r}")
            switches.append((start_s, end_s, int(camera_f)))
        return self._ffmpeg_tool(
            session_id,
            output,
            "mp4",
            "multicam_cut",
            lambda dest: cut_multicam(
                paths,
                offsets,
                switches,
                dest,
                drifts=drifts,
                ffmpeg_bin=self.settings.ffmpeg,
                ffprobe_bin=self.settings.ffprobe,
            ),
        )
