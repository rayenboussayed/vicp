"""The application service: every operation is implemented once here; MCP tools and the dashboard call it.

Heavy work is submitted to a job pool and returns a :class:`~vicp.db.Job`; fast lookups return directly.
Methods are synchronous unless they touch the job queues, and callers move CPU-bound ones off the event loop.
"""

from __future__ import annotations

import base64
import contextlib
import importlib.util
import io
import json
import shutil
import subprocess
import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any, Literal, cast

import psutil
from PIL import Image

from . import __version__, sandbox
from .assets import KINDS, AssetStore, check_name
from .catalog import asset_refs, check_timeline, font_refs
from .config import PoolName, RuntimeConfig, Settings
from .db import Function, Job, JobStatus, NotFoundError, Session, SessionAsset, Store
from .engines import blender, speech
from .engines.models import Engine, ModelInfo, ModelManager
from .jobs import JobContext, JobManager, ModelCache
from .media import audio, captions, ffmpeg, qc, render
from .media.compositor import Compositor
from .media.text import RAQM
from .schemas import Effect, TextSource, Timeline

RUNTIME_KEY = "runtime"
OUTPUT_EXT = {"frame": None, "audio": "wav", "image": "png", "data": None}
# Local renders are already on disk; do not re-enforce the upload cap when
# saving them back to the blob store (1 TiB effectively means no limit).
LOCAL_SAVE_MAX_BYTES = 1 << 40
# nvidia-smi spawns a process per health() call; cache the probe briefly.
_GPU_TTL_S = 10.0
_GPU_STATE: dict[str, Any] = {"at": 0.0, "gpus": []}


def png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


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
    """Style warnings that cost nothing to check before a render (see the catalog's style guide)."""
    warnings: list[str] = []
    if not any(layer.start_f == 0 for layer in tl.layers):
        warnings.append("frame 0 shows only the background: frame 0 is the poster, open on a composed frame")
    floor = 0.045 if tl.width >= tl.height else 0.032
    small = [layer.id for layer in tl.layers if isinstance(layer.source, TextSource) and layer.source.size < floor]
    if small:
        warnings.append(f"text below the legibility floor ({floor:.1%} of frame height): {', '.join(small)}")
    flashes = sorted(t.at_f for t in tl.transitions if t.type == "flash")
    if any(flashes[i + 3] - flashes[i] < tl.fps for i in range(len(flashes) - 3)):
        warnings.append("more than 3 flashes within one second (WCAG 2.3.1)")
    late = [layer.id for layer in tl.layers if layer.end_f > tl.duration_f]
    if late:
        warnings.append(f"layers run past the end and will be cut: {', '.join(late)}")
    return warnings


def _gpus() -> list[dict[str, Any]]:
    """Probe nvidia-smi, cached briefly: health() calls this per request."""
    now = time.monotonic()
    if now - _GPU_STATE["at"] < _GPU_TTL_S:
        return cast("list[dict[str, Any]]", _GPU_STATE["gpus"])
    smi = shutil.which("nvidia-smi")
    if not smi:
        _GPU_STATE.update(at=now, gpus=[])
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
        name, total, used, util = (x.strip() for x in line.split(","))
        gpus.append({"name": name, "memory_total_mb": int(total), "memory_used_mb": int(used), "util_pct": int(util)})
    _GPU_STATE.update(at=now, gpus=gpus)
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


class Service:
    def __init__(self, settings: Settings) -> None:
        settings.ensure_dirs()
        self.settings = settings
        self.store = Store(settings.db_path)
        self.assets = AssetStore(settings.blobs_dir, self.store)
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
        if time.monotonic() - self._runtime_at >= 1.0:
            fresh, self._runtime_at = self._load_runtime(), time.monotonic()
            if fresh != self._runtime:
                self._runtime = fresh
                await self.jobs.apply(fresh)
        return self._runtime

    async def update_runtime(self, changes: dict[str, Any]) -> RuntimeConfig:
        fresh = RuntimeConfig.model_validate({**self._load_runtime().model_dump(), **changes})
        self.store.set_setting(RUNTIME_KEY, fresh.model_dump(mode="json"))
        self._runtime, self._runtime_at = fresh, time.monotonic()
        await self.jobs.apply(fresh)
        return fresh

    def log(
        self,
        session_id: str | None,
        tool: str,
        params: dict[str, Any],
        status: str,
        result: Any,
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
        """Stream an HTTP body into the store: constant memory whatever the file size."""
        check_name(name)
        self.store.get_session(session_id)
        with self.assets.writer(self._ext(name), self.settings.max_upload_mb << 20) as w:
            async for chunk in chunks:
                w.write(chunk)
            blob = w.commit()
        return self.store.link_asset(session_id, name, blob.sha256, {"source": "upload"})

    def resolve(self, session_id: str, ref: str) -> Path:
        if ref.startswith("sha256:"):
            return self.assets.blob_path(self.store.get_blob(ref.removeprefix("sha256:")))
        asset = self.store.get_asset(session_id, ref)
        return self.assets.path(asset.sha256, asset.ext)

    def asset_map(self, session_id: str, tl: Timeline) -> dict[str, str]:
        mapping = {ref: str(self.resolve(session_id, ref)) for ref in sorted(asset_refs(tl))}
        for font in font_refs(tl):
            with contextlib.suppress(NotFoundError):
                mapping[font] = str(self.resolve(session_id, font))
        return mapping

    def save_output(self, session_id: str, name: str, path: Path, meta: dict[str, Any]) -> SessionAsset:
        """Persist a locally rendered file to the blob store without upload limits."""
        blob = self.assets.ingest_file(path, LOCAL_SAVE_MAX_BYTES, Path(name).suffix)
        return self.store.link_asset(session_id, name, blob.sha256, meta)

    @staticmethod
    def output_name(name: str, default_ext: str) -> str:
        return check_name(name if Path(name).suffix else f"{name}.{default_ext}")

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
        tl = self.get_timeline(session_id, name)
        mapping = self.asset_map(session_id, tl)
        comp = Compositor(tl, lambda ref: Path(mapping[ref]), self.settings.ffmpeg)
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

    # ------------------------------------------------------------------------------------------ jobs
    def _work_file(self, job_id: str, suffix: str) -> Path:
        return self.settings.work_dir / f"{job_id}{suffix}"

    def _job_to_asset(
        self,
        pool: PoolName,
        kind: str,
        session_id: str,
        output: str,
        params: dict[str, Any],
        make: Callable[[JobContext, Path], dict[str, Any]],
    ) -> Job:
        """Submit a job whose function writes one file that becomes the session asset ``output``."""

        def work(ctx: JobContext) -> dict[str, Any]:
            tmp = self._work_file(ctx.job_id, Path(output).suffix)
            try:
                info = make(ctx, tmp)
                asset = self.save_output(session_id, output, tmp, {"source": kind, **params})
                return {**info, "asset": asset.name, "sha256": asset.sha256}
            finally:
                tmp.unlink(missing_ok=True)

        return self.jobs.submit(pool, kind, {**params, "output": output}, work, session_id)

    def render(self, session_id: str, timeline: str, output: str, start_f: int = 0, end_f: int | None = None) -> Job:
        tl, rt, s = self.get_timeline(session_id, timeline), self.runtime, self.settings
        mapping, out_name = self.asset_map(session_id, tl), self.output_name(output, "mp4")

        def make(ctx: JobContext, out: Path) -> dict[str, Any]:
            work = s.work_dir / ctx.job_id
            try:
                spec = render.RenderSpec(
                    timeline_json=tl.model_dump_json(),
                    assets=mapping,
                    ffmpeg=s.ffmpeg,
                    ffprobe=s.ffprobe,
                    encoder=ffmpeg.pick_encoder(s.ffmpeg, rt.encoder),
                    crf=rt.crf,
                    preset=rt.preset,
                    workers=rt.render_workers,
                    work_dir=str(work),
                    loudness_lufs=rt.loudness_lufs,
                    start_f=start_f,
                    end_f=end_f,
                )
                return render.render(spec, out, ctx.progress)
            finally:
                shutil.rmtree(work, ignore_errors=True)

        return self._job_to_asset(
            PoolName.RENDER,
            "render",
            session_id,
            out_name,
            {"timeline": timeline, "start_f": start_f, "end_f": end_f},
            make,
        )

    def tts(
        self,
        session_id: str,
        text: str,
        output: str,
        model: str | None = None,
        speaker_asset: str | None = None,
        language: str | None = None,
        speaker: str | None = None,
    ) -> Job:
        rt = self.runtime
        model = model or rt.tts_model
        speaker_wav = self.resolve(session_id, speaker_asset) if speaker_asset else None

        def make(ctx: JobContext, out: Path) -> dict[str, Any]:
            ctx.progress(0.05, "loading model")
            info = speech.synthesize(
                self.models,
                self.cache,
                model=model,
                text=text,
                out=out,
                device=rt.device,
                limit=rt.concurrency[PoolName.TTS],
                auto_install=rt.auto_install_models,
                tos_agreed=rt.coqui_tos_agreed,
                speaker_wav=speaker_wav,
                language=language,
                speaker=speaker,
            )
            return {**info, "duration_s": float(ffmpeg.probe(self.settings.ffprobe, out)["format"]["duration"])}

        return self._job_to_asset(
            PoolName.TTS, "tts", session_id, self.output_name(output, "wav"), {"model": model, "chars": len(text)}, make
        )

    def stt(
        self, session_id: str, asset: str, output: str, model: str | None = None, language: str | None = None
    ) -> Job:
        rt, src = self.runtime, self.resolve(session_id, asset)
        model = model or rt.stt_model

        def make(ctx: JobContext, out: Path) -> dict[str, Any]:
            ctx.progress(0.05, "loading model")
            result = speech.transcribe(
                self.models,
                self.cache,
                model=model,
                audio=src,
                ffmpeg_bin=self.settings.ffmpeg,
                device=rt.device,
                limit=rt.concurrency[PoolName.STT],
                auto_install=rt.auto_install_models,
                language=language,
            )
            out.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            return result

        return self._job_to_asset(
            PoolName.STT, "stt", session_id, self.output_name(output, "json"), {"input": asset, "model": model}, make
        )

    def sfx(self, session_id: str, name: str, params: dict[str, Any], output: str | None = None) -> Job:
        audio.SFX.parse(name, params)  # fail now, not inside the job

        def make(_ctx: JobContext, out: Path) -> dict[str, Any]:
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
        for e in effects:
            audio.AUDIO_FX.parse(e.name, e.params)
        src = self.resolve(session_id, asset)

        def make(_ctx: JobContext, out: Path) -> dict[str, Any]:
            samples = audio.apply_effects(ffmpeg.decode_audio(self.settings.ffmpeg, src), effects)
            ffmpeg.write_wav(self.settings.ffmpeg, out, samples)
            return {"duration_s": round(len(samples) / audio.SR, 3)}

        return self._job_to_asset(
            PoolName.AUDIO,
            "audio_effects",
            session_id,
            self.output_name(output, "wav"),
            {"input": asset, "effects": [e.model_dump() for e in effects]},
            make,
        )

    def blender_render(self, session_id: str, scene: blender.BlenderScene, output: str) -> Job:
        mapping = {ref: str(self.resolve(session_id, ref)) for ref in scene.refs()}
        out_name = self.output_name(output, "png" if scene.frames == 1 else "mp4")
        s, rt = self.settings, self.runtime

        def make(ctx: JobContext, out: Path) -> dict[str, Any]:
            frames = s.work_dir / f"{ctx.job_id}-frames"
            try:
                ctx.progress(0.05, "rendering in Blender")
                info = blender.run(scene, mapping, frames, s.blender)
                if scene.frames == 1:
                    shutil.copyfile(frames / "frame_0001.png", out)
                else:
                    enc = ffmpeg.pick_encoder(s.ffmpeg, rt.encoder)
                    ffmpeg.run(
                        [
                            s.ffmpeg,
                            "-y",
                            "-v",
                            "error",
                            "-framerate",
                            str(scene.fps),
                            "-i",
                            str(frames / "frame_%04d.png"),
                            "-c:v",
                            enc,
                            *ffmpeg.encoder_args(enc, rt.crf, rt.preset),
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

        def work(ctx: JobContext) -> dict[str, Any]:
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
        self, session_id: str, name: str, params: dict[str, Any], input_asset: str | None, output: str | None
    ) -> Job:
        rt = self.runtime
        if not rt.eval_enabled:
            raise PermissionError("custom functions are disabled in the dashboard (eval_enabled)")
        fn = self.store.get_function(name)
        src = self.resolve(session_id, input_asset) if input_asset else None
        if fn.kind in ("frame", "audio") and src is None:
            raise ValueError(f"a {fn.kind} function needs input_asset")
        ext = OUTPUT_EXT[fn.kind] or ("png" if src and src.suffix.lstrip(".").lower() in KINDS["image"] else "mp4")
        out_name = self.output_name(output or name, ext) if fn.kind != "data" else None

        def work(ctx: JobContext) -> dict[str, Any]:
            tmp = self._work_file(ctx.job_id, f".{ext}") if out_name else None
            try:
                result = sandbox.execute(
                    fn.kind,
                    fn.source,
                    params,
                    input_path=src,
                    output_path=tmp,
                    ffmpeg=self.settings.ffmpeg,
                    timeout_s=rt.eval_timeout_s,
                    memory_mb=rt.eval_memory_mb,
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
    ) -> dict[str, Any]:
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
        vm, disk = psutil.virtual_memory(), psutil.disk_usage(str(self.settings.data_dir))
        counts = summarize_job_statuses(self.store.list_jobs(500))
        return {
            "version": __version__,
            "uptime_s": round(time.time() - self.started_at),
            "mcp_enabled": self.runtime.mcp_enabled,
            "cpu": {
                "count": psutil.cpu_count(),
                "percent": psutil.cpu_percent(interval=None),
                "load": [round(x, 2) for x in psutil.getloadavg()],
            },
            "ram": {"total_mb": vm.total >> 20, "used_mb": vm.used >> 20, "percent": vm.percent},
            "disk": {"total_gb": disk.total >> 30, "free_gb": disk.free >> 30, "percent": disk.percent},
            "gpus": _gpus(),
            "encoder": ffmpeg.pick_encoder(self.settings.ffmpeg, self.runtime.encoder),
            "engines": engine_availability(self.settings),
            "queues": self.jobs.stats(),
            "loaded_models": self.cache.loaded(),
            "jobs": counts,
            "running": [j for j in self.store.list_jobs(50) if j.status == JobStatus.RUNNING],
        }
