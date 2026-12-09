"""The application service: every operation is implemented once here; MCP tools and the dashboard call it.

Heavy work is submitted to a job pool and returns a :class:`~vicp.db.Job`; fast lookups return directly.
Methods are synchronous unless they touch the job queues, and callers move CPU-bound ones off the event loop.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import importlib.util
import io
import json
import logging
import shutil
import subprocess
import threading
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal, cast

import psutil
from fontTools.ttLib import TTFont
from PIL import Image

from . import __version__, fonts, overrides, sandbox
from .assets import KINDS, AssetStore, check_name
from .cache import bind_store, cached, unbind_store
from .cache import stats as cache_stats
from .catalog import asset_refs, check_timeline, font_refs
from .config import PoolName, RuntimeConfig, Settings
from .db import Function, Job, JobStatus, JsonValue, NotFoundError, Session, SessionAsset, Store
from .engines import blender, speech
from .engines.models import Engine, ModelInfo, ModelManager
from .frame_inspect import crop_zoom, label_boxes
from .jobs import JobContext, JobManager, ModelCache
from .log import traced
from .media import audio, captions, ffmpeg, qc, render
from .media.compositor import Compositor
from .media.text import RAQM
from .previewer import Previewer, PreviewOptions
from .schemas import Effect, Layer, TextSource, Timeline
from .uploads import UploadStore
from .voices import Voice, check_consent, check_duration, check_extension, sample_duration, voice_dest

RUNTIME_KEY = "runtime"
logger = logging.getLogger(__name__)
# Function kind -> default output extension. ``None`` means "no file output"
# (frame/data kinds resolve their extension from the input at call time).
OUTPUT_EXT: dict[str, str | None] = {"frame": None, "audio": "wav", "image": "png", "data": None}
# Local renders are already on disk; do not re-enforce the upload cap when
# saving them back to the blob store (1 TiB effectively means no limit).
LOCAL_SAVE_MAX_BYTES = 1 << 40
# nvidia-smi spawns a process per health() call; cache the probe briefly.
_GPU_TTL_S = 10.0
# Shared-runtime refresh throttle: dashboard/operator writes land at most once a second.
_RUNTIME_REFRESH_S = 1.0
# Health dashboard scan budgets: the two list_jobs scans dominate latency (see db.py N+1 note).
_HEALTH_JOBS_SCAN = 500
_HEALTH_RUNNING_SCAN = 50
# Previewer cache: one interactive ring per (session, timeline version). An interactive
# server previews a handful of sessions at once; evicting one closes its compositor.
_PREVIEWER_CACHE_MAX = 4
# Same counters as Previewer.stats(), reported for sessions that never previewed.
_PREVIEW_STAT_KEYS = ("hits", "misses", "rendered", "prepared", "evictions", "prepared_scenes", "reused")


# -------------------------------------------------------------------------------------------- pure helpers


def png_bytes(img: Image.Image) -> bytes:
    """Encode a Pillow image as PNG bytes (previews, stills)."""
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def _transform_box(tl: Timeline, layer: Layer) -> tuple[int, int, int, int]:
    """A layer's canvas box from its static transform (anchor, x/y, scale, width/height)."""
    tr = layer.transform
    w = (tr.width if tr.width is not None else 1.0) * tl.width * tr.scale
    h = (tr.height if tr.height is not None else 1.0) * tl.height * tr.scale
    cx, cy = tr.x * tl.width, tr.y * tl.height
    ax, ay = tr.anchor
    return round(cx - w * ax), round(cy - h * ay), round(cx + w * (1 - ax)), round(cy + h * (1 - ay))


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


def resolve_import_path(path: str, import_roots: list[Path]) -> Path:
    """Resolve a server-side import path and confine it to VICP_IMPORT_ROOTS."""
    src = Path(path).expanduser().resolve()
    if not any(src.is_relative_to(root.expanduser().resolve()) for root in import_roots):
        raise PermissionError("path is outside the server's VICP_IMPORT_ROOTS")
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


class _PreviewEntry:
    """One cached session previewer plus the lock that serialises its ring.

    ``Previewer`` keeps an LRU and a prepared ring that are not thread-safe, so every
    call into one previewer holds its lock; the service's preview lock guards the cache.
    """

    __slots__ = ("lock", "previewer")

    def __init__(self, previewer: Previewer) -> None:
        self.previewer = previewer
        self.lock = threading.Lock()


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
        self._preview_lock = threading.RLock()
        self._previewers: OrderedDict[tuple[str, str], _PreviewEntry] = OrderedDict()
        self._override_lock = threading.Lock()  # one reader at a time: a store write never yields half JSON
        self._runtime = self._load_runtime()
        self._runtime_at = time.monotonic()
        self.started_at = time.time()

    # ------------------------------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        self.jobs.recover()
        await self.jobs.apply(self._runtime)

    async def stop(self) -> None:
        await self.jobs.shutdown()
        with self._preview_lock:
            for key in list(self._previewers):
                self._close_previewer(key)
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
        self._drop_previewers(session_id)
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
        ext = Path(name).suffix.lower().lstrip(".")
        if ext not in {"ttf", "otf", "ttc"}:
            raise ValueError(f"font asset {name!r} needs one of .ttf/.otf/.ttc")
        src = self.resolve(session_id, name)
        try:
            with TTFont(src, fontNumber=0, lazy=True) as font:
                font.getBestCmap()
        except Exception as exc:
            raise ValueError(f"font asset {name!r} is not a readable font: {exc}") from exc
        self.settings.fonts_dir.mkdir(parents=True, exist_ok=True)
        dest = self.settings.fonts_dir / Path(name).name
        shutil.copyfile(src, dest)
        fonts.refresh_fonts()
        return dest

    def save_output(self, session_id: str, name: str, path: Path, meta: dict[str, JsonValue]) -> SessionAsset:
        """Persist a locally rendered file to the blob store without upload limits."""
        blob = self.assets.ingest_file(path, LOCAL_SAVE_MAX_BYTES, Path(name).suffix)
        return self.store.link_asset(session_id, name, blob.sha256, meta)

    @staticmethod
    def output_name(name: str, default_ext: str) -> str:
        return check_name(name if Path(name).suffix else f"{name}.{default_ext}")

    # ------------------------------------------------------------------------------------------ overrides
    def override_store_path(self, session_id: str) -> Path:
        """Where a session's hand edits live: ``<uploads_dir>/<session_id>/overrides.json``.

        The same ``<directory>/overrides.json`` convention
        :func:`vicp.core.overrides.store_path` defines for any project directory: an editor
        writes the store there and every render of the session applies it.
        """
        return overrides.store_path(self.uploads.root / session_id)

    def _session_overrides(self, session_id: str) -> dict[str, Any]:
        """The session's stored hand edits, read under the override lock ({} when there is none)."""
        with self._override_lock:
            return overrides.read_store(self.override_store_path(session_id))

    def _with_overrides(self, session_id: str, tl: Timeline, enabled: bool = True) -> tuple[Timeline, list[str]]:
        """``tl`` with the session's stored hand edits applied, plus the overridden clip ids.

        ``enabled=False`` (or no store file, or no stored clip present in ``tl``) returns
        ``tl`` unchanged, so the default path is identical to a server without overrides.
        A store that cannot be applied is logged and skipped: a hand-edited file never
        fails a render.
        """
        if not enabled:
            return tl, []
        edits = self._session_overrides(session_id)
        known = {layer.id for layer in tl.layers}
        applied = sorted(
            clip for clip, clip_edits in edits.items() if clip in known and isinstance(clip_edits, dict) and clip_edits
        )
        if not applied:
            return tl, []
        try:
            return overrides.apply_overrides(tl, edits), applied
        except Exception:
            logger.warning("ignoring invalid overrides for session %s", session_id, exc_info=True)
            return tl, []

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
        return Timeline.model_validate(self.store.get_timeline(session_id, name))

    def render_frame(self, session_id: str, name: str, frame: int) -> Image.Image:
        return self._compose_frame(session_id, name, frame)

    def _compose_frame(
        self,
        session_id: str,
        name: str,
        frame: int,
        boxes: dict[str, tuple[int, int, int, int]] | None = None,
    ) -> Image.Image:
        tl, _applied = self._with_overrides(session_id, self.get_timeline(session_id, name))
        return self._draw_frame(session_id, tl, frame, boxes)

    def _draw_frame(
        self,
        session_id: str,
        tl: Timeline,
        frame: int,
        boxes: dict[str, tuple[int, int, int, int]] | None = None,
    ) -> Image.Image:
        """One composited frame of an already loaded (and override-applied) timeline."""
        mapping = self.asset_map(session_id, tl)
        comp = Compositor(tl, lambda ref: Path(mapping[ref]), self.settings.ffmpeg)
        try:
            return Image.fromarray(comp.frame(min(max(frame, 0), tl.duration_f - 1), boxes))
        finally:
            comp.close()

    def preview_frame(
        self,
        session_id: str,
        name: str,
        frame: int,
        width: int | None,
        *,
        apply_overrides: bool = True,
    ) -> bytes:
        """PNG preview of one frame.

        With ``preview_prefetch`` or ``preview_buffer_frames`` set, the frame is drawn
        through the session's cached :class:`~vicp.core.previewer.Previewer`, so repeated
        previews of the same timeline reuse its LRU, prepared ring and compositor buffer.
        With both at 0 it renders directly, exactly as before.

        When the session directory holds an override store, its hand edits are applied to
        the timeline before drawing (the previewer cache keys on the result, so a changed
        store starts a fresh ring); ``apply_overrides=False`` draws the stored timeline as-is.
        """
        tl, _applied = self._with_overrides(session_id, self.get_timeline(session_id, name), apply_overrides)
        if not self._preview_enabled():
            return self._encode_preview(self._draw_frame(session_id, tl, frame), width)
        with self._preview_lock:
            entry = self._preview_entry(session_id, tl)
            # Take the entry lock before dropping the cache lock: an eviction waits on it,
            # so the previewer can never be closed while this call is drawing through it.
            entry.lock.acquire()
        try:
            img = entry.previewer.seek(frame)
        finally:
            entry.lock.release()
        return self._encode_preview(img, width)

    def preview_stats(self, session_id: str) -> dict[str, int]:
        """Previewer counters for the session's current timeline (zeros when none).

        Same keys as :meth:`Previewer.stats`: ``hits`` growing between two identical
        previews proves the ring survived across calls.
        """
        with self._preview_lock:
            entries = [entry for key, entry in self._previewers.items() if key[0] == session_id]
            if not entries:
                return dict.fromkeys(_PREVIEW_STAT_KEYS, 0)
            entry = entries[-1]
            entry.lock.acquire()
        try:
            return entry.previewer.stats()
        finally:
            entry.lock.release()

    def _preview_enabled(self) -> bool:
        """Whether the preview settings ask for the previewer (both off keeps the direct path)."""
        return self.settings.preview_prefetch > 0 or self.settings.preview_buffer_frames > 0

    @staticmethod
    def _timeline_signature(tl: Timeline) -> str:
        """Content hash of a timeline: any change starts a fresh previewer."""
        return hashlib.sha256(tl.model_dump_json().encode()).hexdigest()

    def _preview_entry(self, session_id: str, tl: Timeline) -> _PreviewEntry:
        """The session's previewer for this timeline version, building it on a miss.

        Caller holds the preview lock. A newer timeline version drops the session's
        older previewers first, and the cache keeps at most ``_PREVIEWER_CACHE_MAX``.
        """
        key = (session_id, self._timeline_signature(tl))
        entry = self._previewers.get(key)
        if entry is not None:
            self._previewers.move_to_end(key)
            return entry
        for stale in [k for k in self._previewers if k[0] == session_id]:
            self._close_previewer(stale)
        mapping = self.asset_map(session_id, tl)
        comp = Compositor(
            tl,
            lambda ref: Path(mapping[ref]),
            self.settings.ffmpeg,
            buffer_frames=self.settings.preview_buffer_frames,
        )
        prefetch = self.settings.preview_prefetch
        options = PreviewOptions(
            prefetch=prefetch,
            buffer_frames=self.settings.preview_buffer_frames,
            # seek() prepares only the scene under the pointer; the depth is the ring
            # size so a whole window of that scene can be prepared (fframes prepares 4).
            prepared_scenes=prefetch,
        )
        entry = self._previewers[key] = _PreviewEntry(Previewer(comp, options))
        self._previewers.move_to_end(key)
        while len(self._previewers) > _PREVIEWER_CACHE_MAX:
            self._close_previewer(next(iter(self._previewers)))
        return entry

    def _close_previewer(self, key: tuple[str, str]) -> None:
        """Drop one cached previewer, waiting for an in-flight preview before closing it.

        Caller holds the preview lock; a preview holds its entry lock but never the
        preview lock, so this lock order cannot deadlock.
        """
        entry = self._previewers.pop(key)
        entry.lock.acquire()
        try:
            entry.previewer.compositor.close()
        finally:
            entry.lock.release()

    def _drop_previewers(self, session_id: str) -> None:
        """Close and forget every cached previewer of a session."""
        with self._preview_lock:
            for key in [k for k in self._previewers if k[0] == session_id]:
                self._close_previewer(key)

    def _encode_preview(self, img: Image.Image, width: int | None) -> bytes:
        """PNG at ``width`` (or ``preview_scale``); a cached preview image is copied before resizing."""
        target = width if width else round(img.width * self.settings.preview_scale)
        if target and target < img.width:
            img = img.copy()  # the previewer hands back its cached image: never resize it in place
            img.thumbnail((target, target * img.height // img.width))
        return png_bytes(img)

    def save_still(
        self,
        session_id: str,
        name: str,
        frame: int,
        output: str,
        *,
        crop: tuple[int, int, int, int] | None = None,
        zoom: float = 1.0,
        ids: bool = False,
    ) -> SessionAsset:
        """Save one frame as a PNG asset; ``crop``/``zoom`` inspect a region and ``ids`` labels the layers."""
        boxes: dict[str, tuple[int, int, int, int]] = {}
        img = self._compose_frame(session_id, name, frame, boxes if ids else None)
        img, origin = crop_zoom(img, crop, zoom)
        if ids:
            img = label_boxes(img, boxes.items(), origin)
        blob = self.assets.ingest_bytes(png_bytes(img), "png")
        return self.store.link_asset(
            session_id,
            self.output_name(output, "png"),
            blob.sha256,
            {"source": "still", "timeline": name, "frame": frame},
        )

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
        apply_overrides: bool = True,
    ) -> Job:
        """Render a stored timeline to a video job.

        When the session directory holds an override store, its hand edits are applied to
        the timeline before rendering and the overridden clip ids are recorded as
        ``overridden_clips`` in the job's params and result. ``apply_overrides=False``
        renders the stored timeline untouched.
        """
        # Local snapshots: the timeline object (with the stored hand edits) plus the runtime/settings
        # in force at submit time.
        base = self.get_timeline(session_id, timeline)
        timeline_obj, applied = self._with_overrides(session_id, base, apply_overrides)
        runtime, settings = self.runtime, self.settings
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
                return {**render.render(spec, out, ctx.progress), "overridden_clips": applied}
            finally:
                shutil.rmtree(work, ignore_errors=True)

        return self._job_to_asset(
            PoolName.RENDER,
            "render",
            session_id,
            out_name,
            {
                "timeline": timeline,
                "start_f": start_f,
                "end_f": end_f,
                "draft": draft,
                "overridden_clips": cast("JsonValue", applied),
            },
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
    ) -> Job:
        runtime = self.runtime
        model = model or runtime.tts_model
        speaker_wav = self._resolve_voice_wav(session_id, speaker_asset, voice_id)

        def make(ctx: JobContext, out: Path) -> dict[str, JsonValue]:
            ctx.progress(0.05, "loading model")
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

        The sample is validated (WAV/MP3/M4A, 3s-120s) and copied under
        ``uploads/voices``. Without ``UploadStore`` (sibling task) the source
        is resolved through the session :class:`~vicp.assets.AssetStore`.
        """
        check_consent(consent)
        check_name(name)
        src = self.resolve(session_id, sample_asset)
        ext = check_extension(src)
        check_duration(sample_duration(self.settings.ffprobe, src))
        dest = voice_dest(self.settings.uploads_dir, name, ext)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(NotFoundError):
            old = self.store.get_voice(name)
            old_path = Path(old.sample_path)
            if old_path != dest:
                old_path.unlink(missing_ok=True)
        shutil.copyfile(src, dest)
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
        return self.store.save_voice(voice)

    def voice_list(self) -> list[Voice]:
        """All enrolled voices, ordered by name."""
        return self.store.list_voices()

    def voice_delete(self, name: str) -> None:
        """Delete an enrolled voice and its sample file."""
        voice = self.store.get_voice(name)
        Path(voice.sample_path).unlink(missing_ok=True)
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

    def provider_generate(
        self,
        session_id: str,
        capability: str,
        payload: dict[str, JsonValue],
        provider: str | None = None,
        pool: PoolName = PoolName.TTS,
    ) -> Job:
        """Generate one asset through the cloud provider catalog as a job.

        ``provider`` pins a provider when it can serve the capability; otherwise routing
        picks one. The job's result is the serialised
        :class:`~vicp.core.provider_engine.GenerationResult` (provider, capability, ok,
        asset/audio URL, text, meta, dry_run, error); with no key and no transport that is
        a dry run describing the request - no network, same structured result.
        """
        from .provider_engine import generate  # lazy: the HTTP path is optional

        params: dict[str, JsonValue] = {"capability": capability, "provider": provider, "payload": payload}

        def work(ctx: JobContext) -> dict[str, JsonValue]:
            ctx.progress(0.05, f"generating {capability} with {provider or 'the routed provider'}")
            return cast("dict[str, JsonValue]", asdict(generate(capability, payload, user_pref=provider)))

        return self.jobs.submit(pool, f"{capability}_provider", params, work, session_id)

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

    def _timeline_boxes(
        self, session_id: str, t: float
    ) -> tuple[int, int, list[tuple[str, tuple[int, int, int, int]]]]:
        """Layer boxes of the session's first timeline at time ``t``, in timeline pixels."""
        names = self.store.list_timelines(session_id)
        if not names:
            raise ValueError("ids=True needs a saved timeline in the session to label")
        tl, _applied = self._with_overrides(session_id, self.get_timeline(session_id, names[0]))
        f = min(max(round(t * tl.fps), 0), tl.duration_f - 1)
        return (
            tl.width,
            tl.height,
            [(layer.id, _transform_box(tl, layer)) for layer in tl.layers if layer.start_f <= f < layer.end_f],
        )

    def inspect_frame(
        self,
        session_id: str,
        asset: str,
        t: float,
        width: int | None = None,
        *,
        crop: tuple[int, int, int, int] | None = None,
        zoom: float = 1.0,
        ids: bool = False,
    ) -> bytes:
        """PNG of one frame of ``asset`` at ``t``; ``crop``/``zoom`` inspect a region and ``ids`` labels layers.

        ``crop`` is ``(x, y, w, h)`` in pixels of the frame after the optional ``width`` scaling;
        ``zoom`` keeps its centre at native pixels. ``ids`` labels the layers of the session's
        first timeline at ``t`` (an asset alone carries no layer ids).
        """
        info = self.store.get_asset(session_id, asset) if not asset.startswith("sha256:") else None
        path = self.resolve(session_id, asset)
        kind = info.kind if info is not None else "video"
        data: bytes | None = None
        if kind == "image":
            img = Image.open(path).convert("RGBA")
            if width and width < img.width:
                img.thumbnail((width, width * img.height // img.width))
        else:
            data = ffmpeg.frame_png(self.settings.ffmpeg, path, t, width)
            img = Image.open(io.BytesIO(data)).convert("RGBA")
        if crop is None and zoom == 1.0 and not ids:
            return data if data is not None else png_bytes(img)
        labels: list[tuple[str, tuple[int, int, int, int]]] = []
        if ids:
            tl_w, tl_h, boxes = self._timeline_boxes(session_id, t)
            sx, sy = img.width / tl_w, img.height / tl_h
            labels = [
                (layer_id, (round(x0 * sx), round(y0 * sy), round(x1 * sx), round(y1 * sy)))
                for layer_id, (x0, y0, x1, y1) in boxes
            ]
        img, origin = crop_zoom(img, crop, zoom)
        if ids:
            img = label_boxes(img, labels, origin)
        return png_bytes(img)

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
        dest = self.settings.data_dir / "outputs" / output
        dest.parent.mkdir(parents=True, exist_ok=True)
        result = apply_lut(src, lut_path, dest)
        if not result.get("ok"):
            return result
        # The extension must be the real container suffix ("mp4"); passing a kind
        # name like "video" makes the asset store reject an otherwise good file.
        blob = self.assets.ingest_file(dest, 1 << 40, dest.suffix.lstrip(".") or "mp4")
        return {"ok": True, "asset": self.output_name(output, "mp4"), "sha256": blob.sha256, **result}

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
        dest = self.settings.data_dir / "outputs" / output
        dest.parent.mkdir(parents=True, exist_ok=True)
        result = enhance(src, dest, denoise=denoise, normalize_lufs=normalize_lufs)
        if not result.get("ok"):
            return result
        blob = self.assets.ingest_file(dest, 1 << 40, "audio")
        return {"ok": True, "asset": self.output_name(output, "wav"), "sha256": blob.sha256, **result}

    def enhance_image(
        self, session_id: str, asset: str, op: str, output: str | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        from .enhance import remove_background, restore_face, upscale

        src = self.resolve(session_id, asset)
        if op == "upscale":
            return upscale(str(src), scale=int(kwargs.get("scale", 2)), output=output)
        if op == "remove_bg":
            return remove_background(str(src), output=output, threshold=int(kwargs.get("threshold", 230)))
        if op == "restore_face":
            return restore_face(str(src), output=output)
        return {"ok": False, "error": f"unknown op: {op}"}

    # --- post-render finishing: reframe / silence cut / audio mix ---
    def finish_reframe(self, session_id: str, asset: str, dst_w: int, dst_h: int, output: str) -> dict[str, Any]:
        from .media.finish import apply_reframe
        from .reframe import plan_reframe

        src = self.resolve(session_id, asset)
        info = self.store.get_asset(session_id, asset) if not asset.startswith("sha256:") else None
        sw, sh = 1920, 1080
        if info is not None and info.meta.get("width"):
            sw, sh = int(info.meta["width"]), int(info.meta["height"])
        plan = plan_reframe(sw, sh, dst_w, dst_h)
        dest = self.settings.data_dir / "outputs" / output
        dest.parent.mkdir(parents=True, exist_ok=True)
        result = apply_reframe(src, dest, plan.ffmpeg_crop())
        if not result.get("ok"):
            return result
        # The extension must be the real container suffix ("mp4"); passing a kind
        # name like "video" makes the asset store reject an otherwise good file.
        blob = self.assets.ingest_file(dest, 1 << 40, dest.suffix.lstrip(".") or "mp4")
        return {"ok": True, "asset": self.output_name(output, "mp4"), "sha256": blob.sha256, **result}

    def finish_silence_cut(self, session_id: str, asset: str, output: str) -> dict[str, Any]:
        from .media.finish import apply_silence_cut
        from .silence_cutter import cut_plan, detect_silence

        src = self.resolve(session_id, asset)
        intervals = detect_silence(src)
        # Probe duration via ffprobe.
        import json as _json
        import shutil
        import subprocess

        ffprobe = shutil.which("ffprobe")
        duration = 0.0
        if ffprobe:
            try:
                out = subprocess.run(
                    [ffprobe, "-v", "error", "-show_format", "-of", "json", str(src)],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                duration = float((_json.loads(out.stdout or "{}").get("format", {}) or {}).get("duration", 0) or 0)
            except Exception:
                duration = 0.0
        ranges = cut_plan(intervals, duration)
        dest = self.settings.data_dir / "outputs" / output
        dest.parent.mkdir(parents=True, exist_ok=True)
        result = apply_silence_cut(src, dest, ranges)
        if not result.get("ok"):
            return result
        blob = self.assets.ingest_file(dest, 1 << 40, "video")
        return {"ok": True, "asset": self.output_name(output, "mp4"), "sha256": blob.sha256, "ranges": ranges, **result}

    def finish_audio_mix(
        self, session_id: str, video: str, tracks: list[dict[str, Any]], output: str
    ) -> dict[str, Any]:
        from .media.finish import apply_audio_mix

        src = self.resolve(session_id, video)
        resolved: list[tuple[str, float]] = []
        for t in tracks:
            resolved.append((str(self.resolve(session_id, str(t.get("asset", "")))), float(t.get("gain_db", 0.0))))
        dest = self.settings.data_dir / "outputs" / output
        dest.parent.mkdir(parents=True, exist_ok=True)
        result = apply_audio_mix(src, resolved, dest)
        if not result.get("ok"):
            return result
        # The extension must be the real container suffix ("mp4"); passing a kind
        # name like "video" makes the asset store reject an otherwise good file.
        blob = self.assets.ingest_file(dest, 1 << 40, dest.suffix.lstrip(".") or "mp4")
        return {"ok": True, "asset": self.output_name(output, "mp4"), "sha256": blob.sha256, **result}
