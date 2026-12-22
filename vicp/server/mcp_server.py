"""MCP tools. Each tool is a thin, typed adapter over :class:`~vicp.service.Service`.

Every call is checked against the dashboard's on/off switch, logged in the session's action history (inputs,
outputs, errors, duration) and turned into a clean tool error on failure. Heavy tools submit a job and wait up to
``wait_s`` seconds, streaming progress notifications; if the job is still running the caller gets its id and
polls ``job_status``.
"""

from __future__ import annotations

import asyncio
import functools
import json
import time
from collections.abc import Awaitable, Callable
from typing import Annotated, Any, Literal, ParamSpec, TypeVar

from mcp.server import MCPServer
from mcp.server.mcpserver import Context, Image
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, Field

from ..core import __version__
from ..core.batch import BatchRecipe
from ..core.catalog import STYLE_GUIDE, catalog
from ..core.contract import build_contract
from ..core.db import FINISHED, Function, Job, Session, SessionAsset
from ..core.engines.blender import BlenderScene
from ..core.graphics import GraphicsSpec, GraphicsTemplate, Position
from ..core.sandbox import FunctionKind
from ..core.schemas import Effect, Timeline, TransitionType
from ..core.service import Service
from ..core.voices import Voice

P = ParamSpec("P")
R = TypeVar("R")
SessionId = Annotated[str, Field(description="Session UUID from session_create", pattern=r"^[0-9a-f-]{36}$")]
AssetName = Annotated[str, Field(description="Asset name in the session, e.g. 'logo.png', or 'sha256:<hex>'")]
WaitS = Annotated[float, Field(ge=0, le=600, description="Seconds to wait for the job before returning its id")]
Section = Literal[
    "all",
    "effects",
    "audio_effects",
    "sfx",
    "transitions",
    "motions",
    "idles",
    "eases",
    "sources",
    "function_kinds",
    "style",
]

INSTRUCTIONS = f"""vicp renders videos from a JSON timeline. Start with session_create and pass its session_id to
every call. Read catalog once to learn the effects, sounds, transitions and motions. Heavy tools (render, tts,
stt, sfx, audio_effects, blender_render, function_run) run in queues; poll job_status when they return a running
job. Check your work with preview_frame, contact_sheet and quality_check before you call it done.

{STYLE_GUIDE}"""

# Action-log truncation budgets (audit: one named place instead of 200/2000/20000
# scattered through _jsonable/_summary). Values unchanged: previews keep the log
# readable while full params/results stay out of the hot path.
LOG_PREVIEW_CHARS = 200
LOG_VALUE_CHARS = 2000
LOG_SUMMARY_BYTES = 20_000
LOG_SUMMARY_PREVIEW_CHARS = 2000


def _jsonable(value: Any) -> Any:
    """Best-effort JSON projection for logging: models dump, images tag, long strings preview."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Image):
        return {"image": "png"}
    if isinstance(value, str) and len(value) > LOG_VALUE_CHARS:
        return value[:LOG_PREVIEW_CHARS] + f"... ({len(value)} chars)"
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: _jsonable(item_val) for key, item_val in value.items()}
    return value


def _summary(value: Any) -> Any:
    """Log-safe result projection: full data under the byte budget, else a truncated preview."""
    data = _jsonable(value)
    text = json.dumps(data, default=str)
    return data if len(text) <= LOG_SUMMARY_BYTES else {"truncated": True, "preview": text[:LOG_SUMMARY_PREVIEW_CHARS]}


def _confined_weights(svc: Service, weights: str | None) -> str | None:
    """Confine a model-weights path to VICP_IMPORT_ROOTS; URLs stay with the loader."""
    if weights is None or weights.startswith(("http://", "https://")):
        return weights
    return str(svc.confine_path(weights, must_exist=True))


def build_server(svc: Service) -> MCPServer:
    mcp = MCPServer("vicp", title="vicp video studio", version=__version__, instructions=INSTRUCTIONS)

    def tool(fn: Callable[P, Awaitable[R]]) -> Callable[P, Awaitable[R]]:
        # Thin adapter: refresh shared runtime (1 s throttle inside), enforce the
        # dashboard on/off switch, log inputs/outputs/errors with durations, and
        # map any exception to a clean ToolError. Tool signatures below are the
        # MCP schema — do not rename params or change defaults here.
        @functools.wraps(fn)
        async def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            await svc.refresh_runtime()
            if not svc.runtime.mcp_enabled:
                raise ToolError("the vicp MCP server is switched off in its dashboard")
            params = {k: _jsonable(v) for k, v in kwargs.items() if not isinstance(v, Context)}
            session_id = kwargs.get("session_id")
            sid = session_id if isinstance(session_id, str) else None
            started = time.perf_counter()
            try:
                result = await fn(*args, **kwargs)
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"
                svc.log(sid, fn.__name__, params, "error", None, message, (time.perf_counter() - started) * 1000)
                raise ToolError(message) from exc
            svc.log(sid, fn.__name__, params, "ok", _summary(result), None, (time.perf_counter() - started) * 1000)
            return result

        mcp.tool()(wrapper)
        return wrapper

    async def follow(job: Job, wait_s: float, ctx: Context) -> Job:
        # Poll the job row and stream progress; 0.2 s keeps waits responsive
        # without hammering the single-RLock store (5 waiters = ~25 qps).
        # Back off only if this ever shows up in profiles (see audit N5).
        deadline = time.monotonic() + wait_s
        while job.status not in FINISHED and time.monotonic() < deadline:
            await ctx.report_progress(job.progress, 1.0, job.message or job.status)
            await asyncio.sleep(0.2)
            job = svc.store.get_job(job.id)
        return job

    # ---------------------------------------------------------------------------------------------- sessions
    @tool
    async def session_create(title: Annotated[str, Field(max_length=200)] = "untitled") -> Session:
        """Start a working session. Every other call takes its session_id; everything is stored per session."""
        return svc.create_session(title)

    @tool
    async def session_info(session_id: SessionId) -> dict[str, Any]:
        """Assets, timelines, recent jobs and the action history of a session."""
        return _jsonable(svc.session_info(session_id))  # type: ignore[no-any-return]

    @tool
    async def session_list(limit: Annotated[int, Field(ge=1, le=200)] = 20) -> list[Session]:
        """Most recently used sessions first."""
        return svc.store.list_sessions(limit)

    # ---------------------------------------------------------------------------------------------- assets
    @tool
    async def asset_import(
        session_id: SessionId,
        name: Annotated[str, Field(description="Name with extension")],
        data_base64: str | None = None,
        path: Annotated[str | None, Field(description="File under VICP_IMPORT_ROOTS")] = None,
    ) -> SessionAsset:
        """Add a file to the session from base64 (up to 3 MiB) or a server path. Identical bytes are stored once
        (SHA-256). For big files use HTTP: PUT /api/sessions/{session_id}/assets/{name} with the raw body."""
        return await asyncio.to_thread(svc.import_asset, session_id, name, data_base64, path)

    @tool
    async def asset_list(session_id: SessionId) -> list[SessionAsset]:
        """Every asset of the session with its kind, size and SHA-256."""
        return svc.store.list_assets(session_id)

    @tool
    async def catalog_get(section: Section = "all") -> dict[str, Any]:
        """Effects, audio effects, sound effects (with parameter schemas), transitions, motions, idles, eases,
        sources, custom function kinds and the style guide."""
        return catalog(section)

    @tool
    async def plugin_list() -> dict[str, Any]:
        """Installed plugins under the data directory: manifests, dependency order and problems
        (duplicates, missing requirements, cycles). Manifests are validated, never executed."""
        return await asyncio.to_thread(svc.plugins)

    # ---------------------------------------------------------------------------------------------- decisions
    @tool
    async def decision_record(
        session_id: SessionId,
        stage: str,
        choice: str,
        confidence: Annotated[float, Field(ge=0, le=1)] = 1.0,
        alternatives: list[str] | None = None,
        reasoning: str = "",
    ) -> dict[str, Any]:
        """Record a creative/technical decision (stage, choice, alternatives, confidence, reasoning)."""
        return await asyncio.to_thread(
            svc.decision_record, session_id, stage, choice, confidence, alternatives, reasoning
        )

    @tool
    async def decision_list(session_id: SessionId, stage: str | None = None) -> list[dict[str, Any]]:
        """List recorded decisions for a session, optionally filtered to one stage."""
        return await asyncio.to_thread(svc.decision_list, session_id, stage)

    # ---------------------------------------------------------------------------------------------- storyboard gates
    @tool
    async def storyboard_gate_append(
        session_id: SessionId,
        scene_id: str,
        contact_sheet_path: str | None = None,
        takes: list[str] | None = None,
        prompts: list[str] | None = None,
        per_asset_cost: dict[str, float] | None = None,
        quality_scores: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Create or replace a scene's storyboard approval gate with its takes, prompts, costs and scores."""
        return await asyncio.to_thread(
            svc.storyboard_gate_append,
            session_id,
            scene_id,
            contact_sheet_path,
            takes,
            prompts,
            per_asset_cost,
            quality_scores,
        )

    @tool
    async def storyboard_gate_list(session_id: SessionId) -> list[dict[str, Any]]:
        """List a session's storyboard gates with their approval status."""
        return await asyncio.to_thread(svc.storyboard_gate_list, session_id)

    @tool
    async def storyboard_gate_approve(session_id: SessionId, scene_id: str, by: str = "user") -> dict[str, Any]:
        """Approve a scene's storyboard gate."""
        return await asyncio.to_thread(svc.storyboard_gate_approve, session_id, scene_id, by)

    @tool
    async def storyboard_gate_reject(session_id: SessionId, scene_id: str, reason: str = "") -> dict[str, Any]:
        """Reject a scene's storyboard gate with an optional reason."""
        return await asyncio.to_thread(svc.storyboard_gate_reject, session_id, scene_id, reason)

    @tool
    async def storyboard_gate_delete(session_id: SessionId, scene_id: str) -> bool:
        """Delete a scene's storyboard gate; true when it existed."""
        return await asyncio.to_thread(svc.storyboard_gate_delete, session_id, scene_id)

    # ---------------------------------------------------------------------------------------------- events
    @tool
    async def event_emit(session_id: SessionId, kind: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Append one board event (kind + payload) to a session's event log."""
        return await asyncio.to_thread(svc.event_emit, session_id, kind, payload)

    @tool
    async def event_list(session_id: SessionId, since: float | None = None) -> list[dict[str, Any]]:
        """List a session's board events, optionally only those at or after a timestamp (epoch seconds)."""
        return await asyncio.to_thread(svc.event_list, session_id, since)

    # ---------------------------------------------------------------------------------------------- timelines
    @tool
    async def timeline_save(session_id: SessionId, name: str, timeline: Timeline) -> dict[str, Any]:
        """Validate and store a timeline (integer frames, positions as fractions of the frame). Returns style
        warnings worth fixing before a render."""
        return await asyncio.to_thread(svc.save_timeline, session_id, name, timeline)

    @tool
    async def timeline_get(session_id: SessionId, name: str) -> Timeline:
        """Read a stored timeline back."""
        return svc.get_timeline(session_id, name)

    # ---------------------------------------------------------------------------------------------- documents
    @tool
    async def document_list(session_id: SessionId) -> list[str]:
        """List the named editor documents stored in a session (Canvas/Color/Corpus state)."""
        return await asyncio.to_thread(svc.list_documents, session_id)

    @tool
    async def document_get(session_id: SessionId, name: str) -> dict[str, Any]:
        """Fetch one named editor document from a session."""
        return await asyncio.to_thread(svc.get_document, session_id, name)

    @tool
    async def document_save(session_id: SessionId, name: str, body: dict[str, Any]) -> dict[str, Any]:
        """Store a named JSON editor document in a session."""
        return await asyncio.to_thread(svc.save_document, session_id, name, body)

    @tool
    async def document_delete(session_id: SessionId, name: str) -> dict[str, Any]:
        """Delete a named editor document from a session."""
        return await asyncio.to_thread(svc.delete_document, session_id, name)

    @tool
    async def artifact_types() -> list[str]:
        """List the canonical pipeline artifact types."""
        return await asyncio.to_thread(svc.artifact_types)

    @tool
    async def artifact_validate(artifact_type: str, data: dict[str, Any]) -> dict[str, Any]:
        """Validate a pipeline artifact against its canonical schema."""
        return await asyncio.to_thread(svc.artifact_validate, artifact_type, data)

    @tool
    async def bundle_export(
        session_id: SessionId, output: str, assets: list[str] | None = None, manifest: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Collect a session's assets (all, or the named ones) into a bundle folder with a manifest."""
        return await asyncio.to_thread(svc.bundle_export, session_id, output, assets, manifest)

    @tool
    async def version_snapshot(session_id: SessionId, version: str, summary: str = "") -> dict[str, Any]:
        """Snapshot a session's timelines and documents under a version label."""
        return await asyncio.to_thread(svc.version_snapshot, session_id, version, summary)

    @tool
    async def version_list(session_id: SessionId) -> list[dict[str, Any]]:
        """List a session's saved versions, oldest first."""
        return await asyncio.to_thread(svc.version_list, session_id)

    @tool
    async def version_restore(session_id: SessionId, version: str) -> dict[str, Any]:
        """Restore a session's timelines and documents from a saved version."""
        return await asyncio.to_thread(svc.version_restore, session_id, version)

    @tool
    async def font_install(session_id: SessionId, name: AssetName) -> dict[str, Any]:
        """Install a session font asset into the shared font directory so later lookups prefer it."""
        path = await asyncio.to_thread(svc.font_install, session_id, name)
        return {"path": str(path)}

    @tool
    async def graphics_template(
        session_id: SessionId,
        timeline: str,
        template: GraphicsTemplate,
        start_f: int,
        end_f: int,
        title: str = "",
        subtitle: str = "",
        name: str = "",
        position: Position = "center",
        brand: dict[str, str] | None = None,
        count_from: int = 5,
        progress_segments: int = 12,
    ) -> dict[str, Any]:
        """Add a motion-graphics template (title, lower-third, chapter, progress, countdown, bug, sticker, hook,
        meme) to a stored timeline as ordinary editable layers with keyframed motion. Returns the new layer ids."""
        spec = GraphicsSpec(
            template=template,
            start_f=start_f,
            end_f=end_f,
            title=title,
            subtitle=subtitle,
            name=name,
            position=position,
            brand=brand,
            count_from=count_from,
            progress_segments=progress_segments,
        )
        return await asyncio.to_thread(svc.graphics_add, session_id, timeline, spec)

    @tool
    async def audio_analyze(
        session_id: SessionId,
        asset: AssetName,
        kind: Literal[
            "summary", "tempo", "onsets", "chroma", "mel", "mfcc", "pitch", "spectral", "hpss", "segments"
        ] = "summary",
        n_mels: int = 64,
        n_mfcc: int = 13,
        n_segments: int = 8,
    ) -> dict[str, Any]:
        """Analyze an audio asset with librosa: tempo/beats, onsets, chroma, mel, MFCC, pitch, spectral
        features, harmonic/percussive split, segmentation, or a full summary. Needs the audio_analysis extra."""
        kwargs: dict[str, Any] = {}
        if kind == "mel":
            kwargs["n_mels"] = n_mels
        if kind == "mfcc":
            kwargs["n_mfcc"] = n_mfcc
        if kind == "segments":
            kwargs["n_segments"] = n_segments
        result = await asyncio.to_thread(svc.audio_analyze, session_id, asset, kind, **kwargs)
        return _jsonable(result)  # type: ignore[no-any-return]

    @tool
    async def math_render(
        session_id: SessionId, expression: str, output: str = "math.png", color: str = "#ffffff", font_size_px: int = 48
    ) -> dict[str, Any]:
        """Render a math expression (LaTeX/mathtext subset) to a PNG asset. Needs the math extra."""
        asset = await asyncio.to_thread(svc.math_render, session_id, expression, output, color, font_size_px)
        return _jsonable(asset)  # type: ignore[no-any-return]

    @tool
    async def shot_recipe_list(category: str | None = None, query: str | None = None) -> list[dict[str, Any]]:
        """List shot recipes (video-shotcraft catalogue) optionally filtered by category or query."""
        return await asyncio.to_thread(svc.shot_recipe_list, category, query)

    @tool
    async def shot_recipe_get(recipe_id: str) -> dict[str, Any] | None:
        """Fetch one shot recipe by id."""
        return await asyncio.to_thread(svc.shot_recipe_get, recipe_id)

    @tool
    async def shot_recipe_apply(session_id: SessionId, recipe_id: str, name: str) -> dict[str, Any]:
        """Create a session timeline from a shot recipe via its matching graphics template."""
        return await asyncio.to_thread(svc.shot_recipe_apply, session_id, recipe_id, name)

    @tool
    async def shot_sequence_apply(
        session_id: SessionId,
        name: str,
        recipe_ids: list[str] | None = None,
        total_frames: int = 900,
        arc: str = "promo-energy-arc",
        transition: TransitionType = "whip",
        slot_recipes: Annotated[
            list[str] | None, Field(description="Override the recipe of each arc slot (one id per slot)")
        ] = None,
    ) -> dict[str, Any]:
        """Create a session timeline arranging several shot recipes in sequence."""
        return await asyncio.to_thread(
            svc.shot_sequence_apply, session_id, name, recipe_ids, total_frames, arc, transition, slot_recipes
        )

    @tool
    async def scene_apply(session_id: SessionId, name: str, script: dict[str, Any]) -> dict[str, Any]:
        """Compile a Manim-style scene script (tracks + ordered play/wait/section/remove/add/source/mutate steps)."""
        return await asyncio.to_thread(svc.scene_apply, session_id, name, script)

    @tool
    async def media_probe(path: str, fps: int = 30) -> dict[str, Any]:
        """Duration of a media file in seconds and frames (fframes Duration::FromAudio/FromVideo)."""
        return await asyncio.to_thread(svc.media_probe, path, fps)

    @tool
    async def timeline_fit(session_id: SessionId, name: str) -> dict[str, Any]:
        """Extend a stored timeline to cover its last layer and audio end (fframes Duration::Auto)."""
        return await asyncio.to_thread(svc.timeline_fit, session_id, name)

    @tool
    async def blender_bridge_probe(host: str = "127.0.0.1", port: int = 9876) -> dict[str, Any]:
        """Probe a live Blender MCP bridge socket (local by default)."""
        return await asyncio.to_thread(svc.blender_bridge_probe, host, port)

    @tool
    async def blender_bridge_objects(host: str = "127.0.0.1", port: int = 9876) -> list[str]:
        """List object names in a live Blender session via its bridge socket."""
        return await asyncio.to_thread(svc.blender_bridge_objects, host, port)

    @tool
    async def blender_bridge_execute(code: str, host: str = "127.0.0.1", port: int = 9876) -> dict[str, Any]:
        """Execute Python inside a live Blender session via its bridge socket."""
        return await asyncio.to_thread(svc.blender_bridge_execute, code, host, port)

    @tool
    async def blender_bridge_snapshot(path: str, host: str = "127.0.0.1", port: int = 9876) -> dict[str, Any]:
        """Render a still from a live Blender session to ``path``."""
        return await asyncio.to_thread(svc.blender_bridge_snapshot, path, host, port)

    @tool
    async def preview_frame(
        session_id: SessionId,
        timeline: str,
        frame: Annotated[int, Field(ge=0)],
        width: Annotated[int | None, Field(ge=64, le=3840)] = 960,
    ) -> Image:
        """Draw one frame of a stored timeline without encoding anything: the fastest way to check a layout."""
        return Image(data=await asyncio.to_thread(svc.preview_frame, session_id, timeline, frame, width), format="png")

    @tool
    async def still_save(
        session_id: SessionId, timeline: str, frame: Annotated[int, Field(ge=0)], output: str = "still.png"
    ) -> SessionAsset:
        """Save one full-resolution frame as a PNG asset (thumbnails, plates, title cards)."""
        return await asyncio.to_thread(svc.save_still, session_id, timeline, frame, output)

    @tool
    async def render(
        session_id: SessionId,
        timeline: str,
        ctx: Context,
        output: str = "render.mp4",
        start_f: Annotated[int, Field(ge=0)] = 0,
        end_f: Annotated[int | None, Field(gt=0)] = None,
        draft: bool = False,
        wait_s: WaitS = 30,
    ) -> Job:
        """Render a stored timeline to H.264/AAC MP4 (parallel segments, GPU encoder when available, -14 LUFS).
        Use start_f/end_f to render a section; draft=True renders at half size with the fastest preset for previews."""
        return await follow(svc.render(session_id, timeline, output, start_f, end_f, draft=draft), wait_s, ctx)

    # ---------------------------------------------------------------------------------------------- jobs
    @tool
    async def job_status(job_id: str, ctx: Context, wait_s: WaitS = 0) -> Job:
        """Status, progress and result of a job; optionally wait for it to finish."""
        return await follow(svc.store.get_job(job_id), wait_s, ctx)

    @tool
    async def job_cancel(job_id: str) -> Job:
        """Cancel a queued or running job (render workers are stopped at once)."""
        return svc.jobs.cancel(job_id)

    # ---------------------------------------------------------------------------------------------- audio
    @tool
    async def tts(
        session_id: SessionId,
        text: Annotated[str, Field(min_length=1, max_length=5000)],
        ctx: Context,
        output: str = "voice.wav",
        model: str | None = None,
        speaker_asset: Annotated[AssetName | None, Field(description="Voice clip to clone (XTTS)")] = None,
        language: str | None = None,
        speaker: str | None = None,
        voice_id: Annotated[
            str | None, Field(description="Enrolled voice id (mutually exclusive with speaker_asset)")
        ] = None,
        sentence_timings: Annotated[
            bool, Field(description="Return per-sentence start/end seconds (synthesizes sentence by sentence)")
        ] = False,
        sentence_pause_s: Annotated[float, Field(ge=0, le=5, description="Silence between sentences")] = 0.25,
        wait_s: WaitS = 60,
    ) -> Job:
        """Speech from text with coqui-tts. Send one to three sentences per call; clone only a voice you have
        consent for. Models run one at a time unless the operator raises the TTS concurrency."""
        return await follow(
            svc.tts(
                session_id,
                text,
                output,
                model,
                speaker_asset,
                language,
                speaker,
                voice_id,
                sentence_timings,
                sentence_pause_s,
            ),
            wait_s,
            ctx,
        )

    # Enrolled cloning voices (Service.voice_*): enroll a session asset once with consent, then reuse
    # its id in tts instead of passing a sample asset every call.
    @tool
    async def voice_enroll(
        session_id: SessionId,
        name: Annotated[str, Field(description="Voice id (letters, digits, '.', '_' or '-', max 128)")],
        sample_asset: Annotated[AssetName, Field(description="Session audio asset (WAV/MP3/M4A, 3s-120s) to enroll")],
        consent: Annotated[bool, Field(description="Must be true: confirm consent to clone this voice")] = False,
        language: str | None = None,
        note: str = "",
    ) -> Voice:
        """Enroll a cloning voice from a session asset. Requires consent=true; the clip must be 3s-120s."""
        return await asyncio.to_thread(svc.voice_enroll, session_id, name, sample_asset, language, consent, note)

    @tool
    async def voice_list() -> list[Voice]:
        """Enrolled cloning voices, ordered by name."""
        return svc.voice_list()

    @tool
    async def voice_delete(name: str) -> dict[str, str]:
        """Delete an enrolled voice and its sample file."""
        await asyncio.to_thread(svc.voice_delete, name)
        return {"deleted": name}

    @tool
    async def stt(
        session_id: SessionId,
        asset: AssetName,
        ctx: Context,
        output: str = "words.json",
        model: str | None = None,
        language: str | None = None,
        wait_s: WaitS = 60,
    ) -> Job:
        """Transcribe with faster-whisper: word timings (for captions and snapping cuts to words) saved as JSON."""
        return await follow(svc.stt(session_id, asset, output, model, language), wait_s, ctx)

    @tool
    async def sfx(
        session_id: SessionId,
        name: str,
        ctx: Context,
        params: dict[str, Any] | None = None,
        output: str | None = None,
        wait_s: WaitS = 30,
    ) -> Job:
        """Synthesize a sound effect or music bed from the catalog (whoosh, pop, impact, riser, pad, ...)."""
        return await follow(svc.sfx(session_id, name, params or {}, output), wait_s, ctx)

    @tool
    async def audio_effects(
        session_id: SessionId,
        asset: AssetName,
        effects: list[Effect],
        ctx: Context,
        output: str = "processed.wav",
        wait_s: WaitS = 30,
    ) -> Job:
        """Apply a chain of audio effects (eq, compressor, reverb, pitch_shift, ...) to an audio asset."""
        return await follow(svc.audio_effects(session_id, asset, effects, output), wait_s, ctx)

    @tool
    async def captions_export(
        session_id: SessionId, words_asset: AssetName, format: Literal["srt", "vtt", "ass"], output: str | None = None
    ) -> SessionAsset:
        """Sidecar captions from stt word timings (ASS keeps mixed right-to-left lines in order)."""
        return await asyncio.to_thread(svc.captions_export, session_id, words_asset, format, output)

    # ---------------------------------------------------------------------------------------------- 3D
    @tool
    async def blender_render(
        session_id: SessionId, scene: BlenderScene, ctx: Context, output: str = "scene.mp4", wait_s: WaitS = 30
    ) -> Job:
        """Render a 3D scene with Blender (Cycles on GPU when present). frames=1 makes a PNG still or plate."""
        return await follow(svc.blender_render(session_id, scene, output), wait_s, ctx)

    # ---------------------------------------------------------------------------------------------- inspection
    @tool
    async def inspect_frame(
        session_id: SessionId,
        asset: AssetName,
        t: Annotated[float, Field(ge=0)] = 0.0,
        width: Annotated[int | None, Field(ge=64, le=3840)] = 960,
    ) -> Image:
        """Look at a video asset at time t (seconds), or at an image asset."""
        return Image(data=await asyncio.to_thread(svc.inspect_frame, session_id, asset, t, width), format="png")

    @tool
    async def contact_sheet(session_id: SessionId, asset: AssetName) -> Image:
        """Twelve evenly spaced frames of a video with frame numbers burned in."""
        return Image(data=await asyncio.to_thread(svc.contact_sheet, session_id, asset), format="png")

    @tool
    async def quality_check(
        session_id: SessionId, asset: AssetName, min_s: float = 0.0, max_s: float | None = None
    ) -> dict[str, Any]:
        """Measure a finished video: spec, length, loudness, true peak, black/freeze, flashes, pacing."""
        return await asyncio.to_thread(svc.quality_check, session_id, asset, min_s, max_s)

    # ---------------------------------------------------------------------------------------------- functions
    @tool
    async def function_create(
        name: Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{2,62}$")],
        kind: FunctionKind,
        description: Annotated[str, Field(min_length=10, max_length=2000)],
        source: str,
        replace: bool = False,
    ) -> Function:
        """Register a reusable Python function for an edge case the catalog lacks. It must define run() with the
        signature of its kind (see catalog_get('function_kinds')); imports are limited to math, numpy, scipy and
        Pillow drawing modules, and it runs in an isolated, resource-limited process."""
        return svc.create_function(name, kind, description, source, replace)

    @tool
    async def function_list() -> list[dict[str, str]]:
        """Custom functions stored by any session: name, kind and description."""
        return [
            {"name": func.name, "kind": func.kind, "description": func.description}
            for func in svc.store.list_functions()
        ]

    @tool
    async def function_get(name: str) -> Function:
        """A custom function with its source."""
        return svc.store.get_function(name)

    @tool
    async def function_delete(name: str) -> dict[str, str]:
        """Delete a custom function."""
        svc.store.delete_function(name)
        return {"deleted": name}

    @tool
    async def function_run(
        session_id: SessionId,
        name: str,
        ctx: Context,
        params: dict[str, Any] | None = None,
        input_asset: AssetName | None = None,
        output: str | None = None,
        wait_s: WaitS = 60,
    ) -> Job:
        """Run a custom function: frame and audio kinds process input_asset into a new asset, image kinds create
        a PNG, data kinds return JSON."""
        return await follow(svc.run_function(session_id, name, params or {}, input_asset, output), wait_s, ctx)

    # ---------------------------------------------------------------------------------------------- core features
    @tool
    async def film_parse(html: str) -> dict[str, Any]:
        """Parse a film.html (OpenFilm protocol subset) into tracks/clips/duration."""
        from ..core.film.parser import parse_film

        film = await asyncio.to_thread(parse_film, html)
        return _jsonable(  # type: ignore[no-any-return]
            {
                "width": film.width,
                "height": film.height,
                "tracks": len(film.tracks),
                "clips": sum(len(t.clips) for t in film.tracks),
                "duration": film.duration(),
            }
        )

    @tool
    async def text_segment(text: str, language: str = "en") -> list[str]:
        """Split text into sentences (pySBD, 23 languages) for script lines, per-sentence TTS and pacing."""
        return await asyncio.to_thread(svc.text_segment, text, language)

    @tool
    async def film_convert(html: str, session_id: str | None = None) -> Timeline:
        """Convert film.html (OpenFilm subset) into a vicp Timeline you can timeline_save and render."""
        return await asyncio.to_thread(svc.film_convert, html, session_id)

    @tool
    async def override_set(session_id: SessionId, clip_id: str, overrides: dict[str, Any]) -> dict[str, Any]:
        """Store hand edits for one clip/layer id (position, scale, rotation, opacity, text, enabled)."""
        return await asyncio.to_thread(svc.override_set, session_id, clip_id, overrides)

    @tool
    async def override_list(session_id: SessionId) -> dict[str, Any]:
        """Every stored override for a session, keyed by clip/layer id."""
        return await asyncio.to_thread(svc.override_list, session_id)

    @tool
    async def override_remove(session_id: SessionId, clip_id: str) -> None:
        """Drop the stored overrides of one clip/layer id."""
        return await asyncio.to_thread(svc.override_remove, session_id, clip_id)

    @tool
    async def film_export(session_id: SessionId, timeline: str) -> str:
        """Export a stored timeline as film.html text (durations survive; generators/roles are lossy)."""
        return await asyncio.to_thread(svc.film_export, session_id, timeline)

    @tool
    async def nle_export(session_id: SessionId, timeline: str, output: str = "timeline.xml") -> SessionAsset:
        """Export a stored timeline for an NLE as a session asset.

        FCP7 XML by default; OTIO JSON when ``output`` ends in .otio.
        Needs vicp[nle].
        """
        return await asyncio.to_thread(svc.nle_export, session_id, timeline, output)

    @tool
    async def nle_import(session_id: SessionId, asset: str, name: str = "imported") -> dict[str, Any]:
        """Import an OTIO JSON (.otio) asset back into a stored timeline as ``name``.

        The inverse of nle_export's OTIO output. Needs vicp[nle].
        """
        return await asyncio.to_thread(svc.nle_import, session_id, asset, name)

    @tool
    async def remotion_import(
        session_id: SessionId, composition: dict[str, Any], name: str = "remotion"
    ) -> dict[str, Any]:
        """Import a Remotion-style JSON composition (fps, size, sequences) as a stored timeline.

        Supports text/image/video/audio/solid/shape elements; unsupported element types raise.
        """
        return await asyncio.to_thread(svc.remotion_import, session_id, composition, name)

    @tool
    async def profile_list() -> list[dict[str, Any]]:
        """List platform output profiles (resolution, aspect, codec, loudness)."""
        from ..core.profiles import PROFILES

        items = [
            {"name": p.name, "width": p.width, "height": p.height, "aspect": p.aspect, "codec": p.codec}
            for p in PROFILES.values()
        ]
        return _jsonable(items)  # type: ignore[no-any-return]

    @tool
    async def qc_slideshow_risk(
        repetition: float = 0.0,
        decorative_visuals: float = 0.0,
        weak_motion: float = 0.0,
        shot_intent: float = 0.0,
        typography_overreliance: float = 0.0,
        unsupported_cinematic_claims: float = 0.0,
    ) -> dict[str, Any]:
        """Score slideshow risk (0..1) across 6 dimensions."""
        from ..core.qc import slideshow_risk_score

        r = await asyncio.to_thread(
            slideshow_risk_score,
            repetition=repetition,
            decorative_visuals=decorative_visuals,
            weak_motion=weak_motion,
            shot_intent=shot_intent,
            typography_overreliance=typography_overreliance,
            unsupported_cinematic_claims=unsupported_cinematic_claims,
        )
        return _jsonable({"score": r.score, "level": r.level, "dimensions": r.dimensions})  # type: ignore[no-any-return]

    @tool
    async def reference_analyze(path: str, topic: str = "") -> dict[str, Any]:
        """Analyze a reference media file and propose differentiated concepts."""
        from ..core.reference import analyze_reference, env_llm, propose_concepts

        analysis = await asyncio.to_thread(analyze_reference, str(svc.confine_path(path, must_exist=True)))
        concepts = await asyncio.to_thread(propose_concepts, analysis, topic, llm=env_llm()) if topic else []
        return _jsonable({"facts": analysis.facts, "concepts": concepts})  # type: ignore[no-any-return]

    @tool
    async def corpus_search(query: str, k: int = 10, index_json: str = "[]") -> dict[str, Any]:
        """Search a corpus index (JSON) by keyword."""
        from ..core.corpus.search import CorpusIndex

        idx = await asyncio.to_thread(CorpusIndex.from_json, index_json)
        hits = await asyncio.to_thread(idx.search, query, k)
        return _jsonable({"hits": [{"source": c.source, "url": c.url, "tags": c.tags} for c in hits]})  # type: ignore[no-any-return]

    @tool
    async def media_profile_list() -> list[str]:
        """List platform output profiles (resolution, aspect, codec, crf, caption format)."""
        from ..core.media_profiles import list_profiles

        return _jsonable(list_profiles())  # type: ignore[no-any-return]

    @tool
    async def media_profile_inspect(name: str) -> dict[str, Any]:
        """Inspect a platform output profile and its ffmpeg output args."""
        from ..core.media_profiles import get_profile

        p = await asyncio.to_thread(get_profile, name)
        if p is None:
            raise ToolError("unknown profile")
        return _jsonable(  # type: ignore[no-any-return]
            {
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
        )

    @tool
    async def qc_precompose_gate(
        promise_type: str = "motion_led",
        motion_ratio: float = 0.0,
        has_source: bool = False,
        has_avatar: bool = False,
        has_screen: bool = False,
    ) -> dict[str, Any]:
        """Run the pre-compose validation gate (delivery promise + slideshow risk)."""
        from ..core.delivery_promise import PROMISES, PromiseType
        from ..core.precompose import precompose_gate

        try:
            promise = PROMISES[PromiseType(promise_type)]
        except (KeyError, ValueError):
            raise ToolError("unknown promise_type") from None
        r = await asyncio.to_thread(
            precompose_gate,
            promise=promise,
            motion_ratio=motion_ratio,
            has_source=has_source,
            has_avatar=has_avatar,
            has_screen=has_screen,
        )
        return _jsonable({"ok": r.ok, "blockers": r.blockers, "warnings": r.warnings})  # type: ignore[no-any-return]

    @tool
    async def silence_detect(path: str, noise_db: float = -35.0, min_silence_s: float = 0.5) -> list[dict[str, Any]]:
        """Detect silence intervals in a media file."""
        from ..core.silence_cutter import detect_silence

        source = svc.confine_path(path, must_exist=True)
        result: list[dict[str, Any]] = _jsonable(
            await asyncio.to_thread(detect_silence, str(source), noise_db=noise_db, min_silence_s=min_silence_s)
        )
        return result

    @tool
    async def reframe_plan(src_w: int, src_h: int, dst_w: int, dst_h: int) -> dict[str, Any]:
        """Plan an auto-reframe crop from raw source dimensions to a destination aspect."""
        from ..core.reframe import plan_reframe

        p = await asyncio.to_thread(plan_reframe, src_w, src_h, dst_w, dst_h)
        return _jsonable(  # type: ignore[no-any-return]
            {
                "crop_w": p.crop_w,
                "crop_h": p.crop_h,
                "crop_x": p.crop_x,
                "crop_y": p.crop_y,
                "ffmpeg_crop": p.ffmpeg_crop(),
            }
        )

    @tool
    async def enhance_upscale(
        path: str, scale: int = 2, output: str | None = None, weights: str | None = None
    ) -> dict[str, Any]:
        """Upscale an image (spandrel/Real-ESRGAN if available, else Lanczos)."""
        from ..core.enhance import upscale

        source = svc.confine_path(path, must_exist=True)
        dest = str(svc.confine_path(output)) if output else None
        model = _confined_weights(svc, weights)
        return _jsonable(await asyncio.to_thread(upscale, str(source), scale, dest, model))  # type: ignore[no-any-return]

    @tool
    async def enhance_remove_bg(path: str, output: str | None = None, threshold: int = 230) -> dict[str, Any]:
        """Remove image background (rembg if available, else luminance keying)."""
        from ..core.enhance import remove_background

        source = svc.confine_path(path, must_exist=True)
        dest = str(svc.confine_path(output)) if output else None
        return _jsonable(await asyncio.to_thread(remove_background, str(source), dest, threshold))  # type: ignore[no-any-return]

    @tool
    async def enhance_restore_face(path: str, output: str | None = None, weights: str | None = None) -> dict[str, Any]:
        """Restore/enhance a face (GFPGAN if available and weights given, else unsharp)."""
        from ..core.enhance import restore_face

        source = svc.confine_path(path, must_exist=True)
        dest = str(svc.confine_path(output)) if output else None
        model = _confined_weights(svc, weights)
        return _jsonable(await asyncio.to_thread(restore_face, str(source), dest, model))  # type: ignore[no-any-return]

    @tool
    async def color_grade(session_id: SessionId, asset: AssetName, lut_path: str, output: str) -> dict[str, Any]:
        """Apply a .cube LUT to a video asset."""
        return _jsonable(await asyncio.to_thread(svc.color_grade, session_id, asset, lut_path, output))  # type: ignore[no-any-return]

    @tool
    async def silence_cut(session_id: SessionId, asset: AssetName) -> dict[str, Any]:
        """Detect silence intervals and propose a cut plan."""
        return _jsonable(await asyncio.to_thread(svc.silence_cut, session_id, asset))  # type: ignore[no-any-return]

    @tool
    async def reframe(session_id: SessionId, asset: AssetName, dst_w: int, dst_h: int) -> dict[str, Any]:
        """Plan an auto-reframe crop for a session asset to a destination aspect."""
        return _jsonable(await asyncio.to_thread(svc.reframe, session_id, asset, dst_w, dst_h))  # type: ignore[no-any-return]

    @tool
    async def audio_enhance(
        session_id: SessionId, asset: AssetName, output: str, denoise: bool = True, normalize_lufs: float = -16.0
    ) -> dict[str, Any]:
        """Enhance audio (denoise + loudness normalize)."""
        return _jsonable(await asyncio.to_thread(svc.audio_enhance, session_id, asset, output, denoise, normalize_lufs))  # type: ignore[no-any-return]

    @tool
    async def enhance_image(
        session_id: SessionId,
        asset: AssetName,
        op: str,
        output: str | None = None,
        scale: int = 2,
        threshold: int = 230,
    ) -> dict[str, Any]:
        """Enhance an image: upscale | remove_bg | restore_face."""
        return _jsonable(  # type: ignore[no-any-return]
            await asyncio.to_thread(svc.enhance_image, session_id, asset, op, output, scale=scale, threshold=threshold)
        )

    @tool
    async def color_histogram(path: str, bins: int = 256) -> dict[str, Any]:
        """Compute luminance + RGB histograms for an image."""
        from ..core.color_scopes import histogram

        h = await asyncio.to_thread(histogram, str(svc.confine_path(path, must_exist=True)), bins)
        return _jsonable({"bins": h.bins, "red": h.red, "green": h.green, "blue": h.blue})  # type: ignore[no-any-return]

    @tool
    async def color_apply_curve(path: str, output: str, points: list[tuple[float, float]]) -> dict[str, Any]:
        """Apply a tone curve to an image and save it."""
        from ..core.color_scopes import apply_curve

        source = svc.confine_path(path, must_exist=True)
        dest = svc.confine_path(output)
        return _jsonable(await asyncio.to_thread(apply_curve, str(source), str(dest), points))  # type: ignore[no-any-return]

    @tool
    async def finish_reframe(
        session_id: SessionId, asset: AssetName, dst_w: int, dst_h: int, output: str
    ) -> dict[str, Any]:
        """Apply an auto-reframe crop to a video and save the result."""
        return _jsonable(await asyncio.to_thread(svc.finish_reframe, session_id, asset, dst_w, dst_h, output))  # type: ignore[no-any-return]

    @tool
    async def finish_silence_cut(session_id: SessionId, asset: AssetName, output: str) -> dict[str, Any]:
        """Cut silence from a video and save the trimmed result."""
        return _jsonable(await asyncio.to_thread(svc.finish_silence_cut, session_id, asset, output))  # type: ignore[no-any-return]

    @tool
    async def finish_audio_mix(
        session_id: SessionId, video: AssetName, tracks: list[dict[str, Any]], output: str
    ) -> dict[str, Any]:
        """Replace a video's audio with a mix of tracks [{"asset": name, "gain_db": dB}]."""
        return _jsonable(await asyncio.to_thread(svc.finish_audio_mix, session_id, video, tracks, output))  # type: ignore[no-any-return]

    @tool
    async def ffmpeg_cut(
        session_id: SessionId, asset: AssetName, ranges: list[list[float]], output: str
    ) -> dict[str, Any]:
        """Frame-accurate multi-range cut of a video asset; ranges are [start_s, end_s] pairs, saved as a new asset."""
        return _jsonable(await asyncio.to_thread(svc.ffmpeg_cut, session_id, asset, ranges, output))  # type: ignore[no-any-return]

    @tool
    async def ffmpeg_concat(
        session_id: SessionId,
        assets: list[AssetName],
        output: str,
        transition: Literal["none", "fade"] = "none",
        transition_duration_s: float = 0.5,
        width: int | None = None,
        height: int | None = None,
        fps: float | None = None,
    ) -> dict[str, Any]:
        """Join video assets, normalizing size/fps/audio; optional fade crossfade between clips."""
        return _jsonable(  # type: ignore[no-any-return]
            await asyncio.to_thread(
                svc.ffmpeg_concat, session_id, assets, output, transition, transition_duration_s, width, height, fps
            )
        )

    @tool
    async def ffmpeg_cropdetect(
        session_id: SessionId,
        asset: AssetName,
        start_s: float = 0.0,
        duration_s: float = 1.0,
        black_threshold: int = 24,
    ) -> dict[str, Any]:
        """Measure black letterbox/pillarbox bars and return the crop rectangle that removes them."""
        return _jsonable(  # type: ignore[no-any-return]
            await asyncio.to_thread(svc.ffmpeg_cropdetect, session_id, asset, start_s, duration_s, black_threshold)
        )

    @tool
    async def ffmpeg_deinterlace(
        session_id: SessionId,
        asset: AssetName,
        output: str,
        mode: Literal["frame", "field"] = "frame",
        parity: Literal["auto", "tff", "bff", "0", "1"] | None = None,
    ) -> dict[str, Any]:
        """Deinterlace a video asset with yadif."""
        return _jsonable(await asyncio.to_thread(svc.ffmpeg_deinterlace, session_id, asset, output, mode, parity))  # type: ignore[no-any-return]

    @tool
    async def ffmpeg_denoise(
        session_id: SessionId, asset: AssetName, output: str, strength: Literal["low", "medium", "high"] = "medium"
    ) -> dict[str, Any]:
        """Reduce video noise/grain (hqdn3d) at a named strength."""
        return _jsonable(await asyncio.to_thread(svc.ffmpeg_denoise, session_id, asset, output, strength))  # type: ignore[no-any-return]

    @tool
    async def ffmpeg_redact(
        session_id: SessionId,
        asset: AssetName,
        output: str,
        x: int,
        y: int,
        width: int,
        height: int,
        mode: Literal["blur", "pixelate", "delogo"] = "blur",
        pixel_size: int = 8,
    ) -> dict[str, Any]:
        """Blur, pixelate, or interpolate away an exact pixel rectangle for the whole clip."""
        return _jsonable(  # type: ignore[no-any-return]
            await asyncio.to_thread(svc.ffmpeg_redact, session_id, asset, output, x, y, width, height, mode, pixel_size)
        )

    @tool
    async def ffmpeg_straighten(
        session_id: SessionId, asset: AssetName, output: str, degrees: float, fit: Literal["crop", "pad"] = "crop"
    ) -> dict[str, Any]:
        """Rotate by an arbitrary angle for horizon correction (crop to frame, or pad)."""
        return _jsonable(await asyncio.to_thread(svc.ffmpeg_straighten, session_id, asset, output, degrees, fit))  # type: ignore[no-any-return]

    @tool
    async def ffmpeg_reverse(
        session_id: SessionId, asset: AssetName, output: str, audio: bool = True
    ) -> dict[str, Any]:
        """Reverse playback of a video asset (and its audio unless audio=False)."""
        return _jsonable(await asyncio.to_thread(svc.ffmpeg_reverse, session_id, asset, output, audio))  # type: ignore[no-any-return]

    @tool
    async def ffmpeg_pad(
        session_id: SessionId, asset: AssetName, output: str, start_s: float = 0.0, end_s: float = 0.0
    ) -> dict[str, Any]:
        """Add black/silent padding at the start and/or end of a video asset."""
        return _jsonable(await asyncio.to_thread(svc.ffmpeg_pad, session_id, asset, output, start_s, end_s))  # type: ignore[no-any-return]

    @tool
    async def ffmpeg_freeze(
        session_id: SessionId,
        asset: AssetName,
        output: str,
        at_s: float = 0.0,
        hold_s: float = 1.0,
        mode: Literal["insert", "extend"] = "insert",
    ) -> dict[str, Any]:
        """Hold one frame for hold_s seconds, inserted at at_s or extending the last frame."""
        return _jsonable(await asyncio.to_thread(svc.ffmpeg_freeze, session_id, asset, output, at_s, hold_s, mode))  # type: ignore[no-any-return]

    @tool
    async def delivery_check(
        session_id: SessionId,
        asset: AssetName,
        platform: str,
        max_duration_s: float | None = None,
        max_mb: float | None = None,
        content: bool = False,
    ) -> dict[str, Any]:
        """Measure a finished asset against a platform delivery spec (rows: pass/warn/fail per gate)."""
        return _jsonable(  # type: ignore[no-any-return]
            await asyncio.to_thread(svc.delivery_check, session_id, asset, platform, max_duration_s, max_mb, content)
        )

    @tool
    async def ffmpeg_export(
        session_id: SessionId,
        asset: AssetName,
        output: str,
        preset: str,
        fit: Literal["pad", "crop", "stretch"] = "pad",
        normalize: bool = True,
    ) -> dict[str, Any]:
        """Encode a delivery preset (youtube/reels/tiktok/shorts/x/linkedin/facebook/h265/prores/copy)."""
        return _jsonable(await asyncio.to_thread(svc.ffmpeg_export, session_id, asset, output, preset, fit, normalize))  # type: ignore[no-any-return]

    @tool
    async def ffmpeg_proxy(
        session_id: SessionId,
        asset: AssetName,
        output: str,
        width: int | None = None,
        scale: float | None = None,
        quality: int = 30,
        fps: float | None = None,
        no_audio: bool = False,
        gop: int | None = None,
    ) -> dict[str, Any]:
        """Make a small low-bitrate proxy of a video asset for analysis/preview.

        ``gop`` sets the keyframe interval; ``gop=1`` makes an all-intra,
        fast-seeking copy (bigger file).
        """
        return _jsonable(  # type: ignore[no-any-return]
            await asyncio.to_thread(
                svc.ffmpeg_proxy, session_id, asset, output, width, scale, quality, fps, no_audio, gop
            )
        )

    @tool
    async def background_clip(
        session_id: SessionId,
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
        """Generate a background asset: solid color, two-color gradient (list of two colors), or transparent."""
        return _jsonable(  # type: ignore[no-any-return]
            await asyncio.to_thread(
                svc.background_clip,
                session_id,
                output,
                duration_s,
                width,
                height,
                fps,
                color,
                gradient,
                angle_deg,
                transparent,
            )
        )

    @tool
    async def still_clip(
        session_id: SessionId,
        asset: AssetName,
        output: str,
        duration_s: float,
        width: int | None = None,
        height: int | None = None,
        fps: float = 30.0,
        zoom: Literal["in", "out"] | None = None,
        zoom_amount: float = 1.3,
        pan: Literal["left", "right", "up", "down"] | None = None,
    ) -> dict[str, Any]:
        """Turn an image asset into a silent clip; optional Ken Burns zoom/pan."""
        return _jsonable(  # type: ignore[no-any-return]
            await asyncio.to_thread(
                svc.still_clip, session_id, asset, output, duration_s, width, height, fps, zoom, zoom_amount, pan
            )
        )

    @tool
    async def sequence_clip(
        session_id: SessionId,
        frames_dir: str,
        pattern: str,
        output: str,
        fps: float = 30.0,
    ) -> dict[str, Any]:
        """Assemble a numbered PNG sequence (e.g. 'frame_%04d.png' or '*.png') from a folder into a video asset."""
        return _jsonable(  # type: ignore[no-any-return]
            await asyncio.to_thread(svc.sequence_clip, session_id, frames_dir, pattern, output, fps)
        )

    @tool
    async def tone_map(
        session_id: SessionId,
        asset: AssetName,
        output: str,
        algorithm: Literal["hable", "mobius", "reinhard"] = "hable",
    ) -> dict[str, Any]:
        """Tone-map an HDR asset to SDR BT.709 (zscale + tonemap) as a new asset."""
        return _jsonable(await asyncio.to_thread(svc.tone_map, session_id, asset, output, algorithm))  # type: ignore[no-any-return]

    @tool
    async def legalize(
        session_id: SessionId, asset: AssetName, output: str, standard: Literal["bt709", "ebu-r103"] = "bt709"
    ) -> dict[str, Any]:
        """Clamp an asset to broadcast-legal levels (BT.709 or EBU R103) as a new asset."""
        return _jsonable(await asyncio.to_thread(svc.legalize, session_id, asset, output, standard))  # type: ignore[no-any-return]

    @tool
    async def measure_levels(session_id: SessionId, asset: AssetName) -> dict[str, Any]:
        """Min/max luma and chroma of an asset, and whether any sample is outside legal range."""
        return _jsonable(await asyncio.to_thread(svc.measure_levels, session_id, asset))  # type: ignore[no-any-return]

    @tool
    async def apply_grade(
        session_id: SessionId,
        asset: AssetName,
        output: str,
        exposure: float = 0.0,
        contrast: float = 1.0,
        saturation: float = 1.0,
        gamma: float = 1.0,
        brightness: float = 0.0,
        lut_asset: AssetName | None = None,
    ) -> dict[str, Any]:
        """Primary colour correction (exposure/contrast/saturation/gamma/brightness) + optional .cube LUT."""
        return _jsonable(  # type: ignore[no-any-return]
            await asyncio.to_thread(
                svc.apply_grade, session_id, asset, output, exposure, contrast, saturation, gamma, brightness, lut_asset
            )
        )

    @tool
    async def look_sheet(
        session_id: SessionId,
        asset: AssetName,
        output: str,
        times: list[float] | None = None,
        cols: int = 4,
        rows: int = 3,
        tile_w: int = 320,
        compare_asset: AssetName | None = None,
    ) -> dict[str, Any]:
        """Contact sheet PNG (optionally before/after against another asset)."""
        return _jsonable(  # type: ignore[no-any-return]
            await asyncio.to_thread(svc.look_sheet, session_id, asset, output, times, cols, rows, tile_w, compare_asset)
        )

    @tool
    async def grid_composite(
        session_id: SessionId,
        assets: list[AssetName],
        output: str,
        cols: int = 2,
        cell_w: int = 480,
        cell_h: int = 270,
    ) -> dict[str, Any]:
        """Composite one frame of each asset into a labelled grid PNG."""
        return _jsonable(  # type: ignore[no-any-return]
            await asyncio.to_thread(svc.grid_composite, session_id, assets, output, cols, cell_w, cell_h)
        )

    @tool
    async def waveform(
        session_id: SessionId,
        asset: AssetName,
        output: str,
        mode: Literal["waveform", "spectrum"] = "waveform",
        width: int = 1280,
        height: int = 720,
        at_s: float | None = None,
        window_s: float = 5.0,
    ) -> dict[str, Any]:
        """Waveform/spectrum video (or a PNG still at at_s) from an asset's audio."""
        return _jsonable(  # type: ignore[no-any-return]
            await asyncio.to_thread(svc.waveform, session_id, asset, output, mode, width, height, at_s, window_s)
        )

    @tool
    async def sphere_view(
        session_id: SessionId,
        asset: AssetName,
        output: str,
        yaw: float = 0.0,
        pitch: float = 0.0,
        h_fov: float = 90.0,
    ) -> dict[str, Any]:
        """Flat rectilinear viewport from a 360/equirectangular video asset."""
        return _jsonable(  # type: ignore[no-any-return]
            await asyncio.to_thread(svc.sphere_view, session_id, asset, output, yaw, pitch, h_fov)
        )

    @tool
    async def stabilize(
        session_id: SessionId,
        asset: AssetName,
        output: str,
        shakiness: int = 5,
        accuracy: int = 9,
        smoothing: int = 10,
    ) -> dict[str, Any]:
        """Two-pass motion stabilisation (vidstab) of a video asset."""
        return _jsonable(  # type: ignore[no-any-return]
            await asyncio.to_thread(svc.stabilize, session_id, asset, output, shakiness, accuracy, smoothing)
        )

    @tool
    async def speed_ramp(
        session_id: SessionId, asset: AssetName, output: str, segments: list[list[float]]
    ) -> dict[str, Any]:
        """Per-segment speed ramp: rows of [start_s, end_s, factor] (2 = faster, 0.5 = slower)."""
        return _jsonable(  # type: ignore[no-any-return]
            await asyncio.to_thread(svc.speed_ramp, session_id, asset, output, segments)
        )

    @tool
    async def loop_clip(
        session_id: SessionId,
        asset: AssetName,
        output: str,
        times: int | None = None,
        duration_s: float | None = None,
        crossfade_s: float = 0.0,
        boomerang: bool = False,
    ) -> dict[str, Any]:
        """Repeat an asset times or to duration_s; optional crossfade or boomerang."""
        return _jsonable(  # type: ignore[no-any-return]
            await asyncio.to_thread(svc.loop, session_id, asset, output, times, duration_s, crossfade_s, boomerang)
        )

    @tool
    async def broll(
        session_id: SessionId,
        main_asset: AssetName,
        broll_asset: AssetName,
        windows: list[list[float]],
        output: str,
    ) -> dict[str, Any]:
        """Show a B-roll asset over the A-roll during each [start_s, end_s] window."""
        return _jsonable(  # type: ignore[no-any-return]
            await asyncio.to_thread(svc.broll, session_id, main_asset, broll_asset, windows, output)
        )

    @tool
    async def audio_align(
        session_id: SessionId,
        reference_asset: AssetName,
        other_asset: AssetName,
        max_offset_s: float = 10.0,
        windows: Annotated[
            float, Field(ge=0, le=600, description="Window size in seconds for drift analysis (0 = one global offset)")
        ] = 0.0,
    ) -> dict[str, Any]:
        """Offset (seconds) between two audio assets by cross-correlation, with confidence (sync/multicam)."""
        return _jsonable(  # type: ignore[no-any-return]
            await asyncio.to_thread(svc.audio_align, session_id, reference_asset, other_asset, max_offset_s, windows)
        )

    @tool
    async def metadata_write(
        session_id: SessionId,
        asset: AssetName,
        output: str,
        chapters_text: str = "",
        tags: dict[str, str] | None = None,
        clear_chapters: bool = False,
    ) -> dict[str, Any]:
        """Write chapters ('TIME TITLE' lines) and title/artist tags, streams copied."""
        return _jsonable(  # type: ignore[no-any-return]
            await asyncio.to_thread(svc.metadata_write, session_id, asset, output, chapters_text, tags, clear_chapters)
        )

    @tool
    async def analysis_scenes(path: str, threshold: float = 0.3) -> dict[str, Any]:
        """Detect scene boundaries in a video."""
        from ..core.scene_detect import detect_scenes

        r = await asyncio.to_thread(detect_scenes, str(svc.confine_path(path, must_exist=True)), threshold)
        return _jsonable({"count": r.count, "scenes": [{"start": s.start_s, "end": s.end_s} for s in r.scenes]})  # type: ignore[no-any-return]

    @tool
    async def analysis_audio(path: str, silence_db: float = -35.0, min_silence_s: float = 0.5) -> dict[str, Any]:
        """Measure loudness, true peak, clipping and silence ratio."""
        from ..core.audio_analysis import analyze_audio

        source = svc.confine_path(path, must_exist=True)
        r = await asyncio.to_thread(analyze_audio, str(source), silence_db=silence_db, min_silence_s=min_silence_s)
        return _jsonable(  # type: ignore[no-any-return]
            {
                "ok": r.ok,
                "lufs": r.lufs,
                "true_peak_db": r.true_peak_db,
                "lra": r.lra,
                "clipping": r.clipping,
                "silence_ratio": r.silence_ratio,
                "errors": r.errors,
            }
        )

    @tool
    async def stock_search_plan(query: str, media_type: str = "video") -> dict[str, Any]:
        """Build canonical free-archive search URLs for a query (no network, no keys)."""
        from ..core.stock_search import plan_search

        results = await asyncio.to_thread(plan_search, query, media_type)
        return _jsonable({"queries": [{"source": r.source, "url": r.url, "media_type": r.media_type} for r in results]})  # type: ignore[no-any-return]

    @tool
    async def analysis_pacing(shot_durations: list[float]) -> dict[str, Any]:
        """Summarise shot lengths, cuts per minute and rhythm (slow/medium/fast)."""
        from ..core.pacing import analyze_pacing

        r = await asyncio.to_thread(analyze_pacing, shot_durations)
        return _jsonable(  # type: ignore[no-any-return]
            {
                "shots": r.shots,
                "total_s": r.total_s,
                "avg_shot_s": r.avg_shot_s,
                "min_shot_s": r.min_shot_s,
                "max_shot_s": r.max_shot_s,
                "cuts_per_minute": r.cuts_per_minute,
                "rhythm": r.rhythm,
                "issues": r.issues,
            }
        )

    @tool
    async def analysis_transcript_stats(text: str) -> dict[str, Any]:
        """Word and sentence counts, average word length and reading time (150 wpm) for a transcript."""
        return await asyncio.to_thread(svc.analysis_transcript_stats, text)

    @tool
    async def analysis_frame_plan(duration: float, n: int) -> list[float]:
        """Plan n evenly spaced sample timestamps (seconds) across a duration: first at 0, last at duration."""
        return await asyncio.to_thread(svc.analysis_frame_plan, duration, n)

    @tool
    async def composition_validate(composition: dict[str, Any]) -> dict[str, Any]:
        """Validate a HyperFrames-style composition (width/height, layers, audio gains) before render."""
        return await asyncio.to_thread(svc.composition_validate, composition)

    @tool
    async def paste_video_plan(
        ref_analysis: dict[str, Any], topic: str, target_duration_s: float = 60.0
    ) -> dict[str, Any]:
        """Plan a differentiated video from a reference analysis: keeps, changes, look, cost."""
        return await asyncio.to_thread(svc.paste_video_plan, ref_analysis, topic, target_duration_s)

    @tool
    async def paste_video_cost(target_duration_s: float, provider_cost_per_s: float) -> float:
        """Estimate production cost for a target duration at a per-second provider rate."""
        return await asyncio.to_thread(svc.paste_video_cost, target_duration_s, provider_cost_per_s)

    @tool
    async def video_analysis_brief(session_id: SessionId, asset: str) -> dict[str, Any]:
        """Structured reference-video analysis (probed media facts) for a session asset."""
        return await asyncio.to_thread(svc.video_analysis_brief, session_id, asset)

    @tool
    async def scene3d_simulate(
        scene: dict[str, Any], t: float = 0.0, width: int = 1920, height: int = 1080
    ) -> dict[str, Any]:
        """Collision report for a 3D scene at time t: solved body states and impact events."""
        return await asyncio.to_thread(svc.scene3d_simulate, scene, t, width, height)

    @tool
    async def source_media_probe(session_id: SessionId, asset: str) -> dict[str, Any]:
        """Probe a session asset: duration, size, format, stream details and display size."""
        return await asyncio.to_thread(svc.source_media_probe, session_id, asset)

    @tool
    async def source_media_implications(facts: dict[str, Any]) -> list[str]:
        """Derive planning notes from probe facts (orientation, missing streams, clip length)."""
        return await asyncio.to_thread(svc.source_media_implications, facts)

    @tool
    async def contract_check(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Check tool descriptions against the BaseTool contract (name, execute, schemas, dependencies)."""
        return await asyncio.to_thread(svc.contract_check, tools)

    @tool
    async def backlot_simulate(project: str, stages: list[str]) -> dict[str, Any]:
        """Simulate a production run: per-stage cost and duration plus the totals."""
        return await asyncio.to_thread(svc.backlot_simulate, project, stages)

    @tool
    async def avatar_engines() -> list[dict[str, Any]]:
        """List local avatar backends: availability, capabilities and how to install the ML ones."""
        return await asyncio.to_thread(svc.avatar_engines)

    @tool
    async def avatar_render(
        session_id: SessionId,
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
        return await asyncio.to_thread(
            svc.avatar_render,
            session_id,
            image_asset,
            audio_asset,
            output,
            backend,
            fps,
            width,
            height,
            max_open,
            mouth_x,
            mouth_y,
            mouth_width,
            mouth_height,
        )

    @tool
    async def timeline_summary(timeline: Timeline) -> dict[str, Any]:
        """Summarise a timeline: layers, audio and duration (no rendering)."""
        from ..core.timeline_edit import summary

        return _jsonable(await asyncio.to_thread(summary, timeline))  # type: ignore[no-any-return]

    @tool
    async def timeline_trim(timeline: Timeline, layer_id: str, start_f: int, end_f: int) -> dict[str, Any]:
        """Trim a layer's frame range and return the updated timeline summary."""
        from ..core.timeline_edit import summary, trim

        updated = await asyncio.to_thread(trim, timeline, layer_id, start_f, end_f)
        return _jsonable(await asyncio.to_thread(summary, updated))  # type: ignore[no-any-return]

    @tool
    async def analysis_image_metrics(path: str) -> dict[str, Any]:
        """Compute sharpness, brightness, contrast, colorfulness and exposure issues for an image."""
        from ..core.image_metrics import analyze_image

        m = await asyncio.to_thread(analyze_image, str(svc.confine_path(path, must_exist=True)))
        return _jsonable(  # type: ignore[no-any-return]
            {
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
        )

    @tool
    async def analysis_beats(path: str) -> dict[str, Any]:
        """Estimate tempo (BPM) and beat positions from a WAV file."""
        from ..core.beats import detect_beats

        g = await asyncio.to_thread(detect_beats, str(svc.confine_path(path, must_exist=True)))
        return _jsonable({"bpm": g.bpm, "beats_s": g.beats_s, "confidence": g.confidence})  # type: ignore[no-any-return]

    @tool
    async def analysis_subtitle_sync(cues: list[dict[str, Any]]) -> dict[str, Any]:
        """Check subtitle timing: overlaps, too-short cues, fast reading, gaps."""
        from ..core.subtitle_sync import Cue, check_sync

        parsed = [Cue(float(c.get("start_s", 0)), float(c.get("end_s", 0)), str(c.get("text", ""))) for c in cues]
        r = await asyncio.to_thread(check_sync, parsed)
        return _jsonable(  # type: ignore[no-any-return]
            {
                "cues": r.cues,
                "ok": r.ok,
                "overlaps": r.overlaps,
                "too_short": r.too_short,
                "too_fast": r.too_fast,
                "gaps": r.gaps,
            }
        )

    @tool
    async def transcript_parse(text: str) -> dict[str, Any]:
        """Parse SRT/VTT text into cues and timed words."""
        from ..core.transcript import parse_transcript, to_words

        cues = await asyncio.to_thread(parse_transcript, text)
        return _jsonable(  # type: ignore[no-any-return]
            {
                "cues": [{"start_s": c.start_s, "end_s": c.end_s, "text": c.text} for c in cues],
                "words": [{"w": w.w, "start_s": w.start_s, "end_s": w.end_s} for w in to_words(cues)],
            }
        )

    @tool
    async def character_bundle(
        design: dict[str, Any],
        rig: dict[str, Any],
        poses: dict[str, Any],
        actions: dict[str, Any],
    ) -> dict[str, Any]:
        """Validate and bundle character design, rig, poses and action timeline artifacts."""
        from ..core.character import (
            Action,
            ActionTimeline,
            CharacterDesign,
            Pose,
            PoseLibrary,
            RigPart,
            RigPlan,
            build_character_bundle,
        )

        d = CharacterDesign(**design)
        r = RigPlan(
            character_id=rig.get("character_id", d.id),
            parts=[RigPart(**p) for p in rig.get("parts", [])],
            constraints=rig.get("constraints", {}),
        )
        p = PoseLibrary(
            character_id=poses.get("character_id", d.id),
            poses=[Pose(**item) for item in poses.get("poses", [])],
        )
        t = ActionTimeline(
            character_id=actions.get("character_id", d.id),
            actions=[Action(**item) for item in actions.get("actions", [])],
        )
        return _jsonable(await asyncio.to_thread(build_character_bundle, d, r, p, t))  # type: ignore[no-any-return]

    @tool
    async def provider_contracts() -> dict[str, Any]:
        """List provider contracts (models, pricing, capabilities, key requirements)."""
        from ..core.provider_contracts import CONTRACTS, to_dict

        return _jsonable({"providers": [to_dict(c) for c in CONTRACTS.values()]})  # type: ignore[no-any-return]

    @tool
    async def gpu_info() -> dict[str, Any]:
        """Detect the local GPU and which local video/image models can run."""
        from ..core.gpu import summary

        return _jsonable(await asyncio.to_thread(summary))  # type: ignore[no-any-return]

    @tool
    async def avatar_bundle(scenes: list[dict[str, Any]]) -> dict[str, Any]:
        """Validate avatar + lip-sync scenes and return a bundle."""
        from ..core.avatar import Avatar, AvatarScene, LipSyncPlan, build_avatar_bundle

        parsed = [
            AvatarScene(
                avatar=Avatar(**s.get("avatar", {})),
                lip_sync=LipSyncPlan(**s.get("lip_sync", {})),
                background=s.get("background"),
                captions=bool(s.get("captions", True)),
            )
            for s in scenes
        ]
        return _jsonable(await asyncio.to_thread(build_avatar_bundle, parsed))  # type: ignore[no-any-return]

    @tool
    async def stock_search_live(query: str, limit: int = 10) -> dict[str, Any]:
        """Search NASA and Wikimedia Commons for free media (no API key)."""
        from ..core.stock_fetch import nasa_search, wikimedia_search

        hits = await asyncio.to_thread(nasa_search, query, limit)
        hits += await asyncio.to_thread(wikimedia_search, query, limit)
        return _jsonable(  # type: ignore[no-any-return]
            {
                "hits": [
                    {"source": h.source, "title": h.title, "url": h.url, "thumb": h.thumb, "license": h.license}
                    for h in hits
                ]
            }
        )

    @tool
    async def stock_download(
        session_id: SessionId, url: str, name: AssetName, max_bytes: int = 209715200
    ) -> SessionAsset:
        """Download a public stock URL into the session as an asset.

        SSRF-checked (public hosts only, redirects re-validated) and hard-capped:
        ``max_bytes`` is clamped to the server's upload ceiling, and the file
        lands in the session's uploads - callers name an asset, never a path.
        """
        return await asyncio.to_thread(svc.stock_download, session_id, url, name, max_bytes)

    # ---------------------------------------------------------------------------------------------- server
    @tool
    async def contract(tool: str | None = None) -> dict[str, Any]:
        """Machine-readable contract of every MCP tool: description, input and output schemas.
        Pass a tool name to filter (its entry is the only one returned)."""
        specs = [
            {
                "name": spec.name,
                "description": spec.description,
                "input_schema": spec.input_schema,
                "output_schema": spec.output_schema,
            }
            for spec in await mcp.list_tools()
        ]
        return build_contract(specs, tool=tool)

    @tool
    async def server_status() -> dict[str, Any]:
        """Health, hardware, the chosen encoder, engine availability, queue lengths and loaded models."""
        return _jsonable(await asyncio.to_thread(svc.health))  # type: ignore[no-any-return]

    @tool
    async def doctor() -> dict[str, Any]:
        """ffmpeg capability report for this machine (filters, encoders, optional extras)."""
        return _jsonable(await asyncio.to_thread(svc.doctor))  # type: ignore[no-any-return]

    @tool
    async def review_report(
        session_id: SessionId, asset: AssetName, output: str, platform: str | None = None
    ) -> dict[str, Any]:
        """HTML delivery report (facts, loudness, optional platform compliance) saved as an asset."""
        return _jsonable(await asyncio.to_thread(svc.review_report, session_id, asset, output, platform))  # type: ignore[no-any-return]

    @tool
    async def multicam_sync(
        session_id: SessionId,
        assets: list[AssetName],
        reference_index: int = 0,
        windows: Annotated[
            float, Field(ge=0, le=600, description="Window size in seconds for drift fitting (0 = one global offset)")
        ] = 0.0,
    ) -> list[dict[str, Any]]:
        """Align several recordings by audio cross-correlation: offsets and confidence per camera."""
        synced: list[dict[str, Any]] = _jsonable(
            await asyncio.to_thread(svc.multicam_sync, session_id, assets, reference_index, windows)
        )
        return synced

    @tool
    async def multicam_cut(
        session_id: SessionId,
        cameras: list[AssetName],
        offsets: list[float],
        switch_list: list[list[float]],
        output: str,
        drifts: Annotated[
            list[float] | None, Field(description="Per-camera clock-drift slopes from multicam_sync windows")
        ] = None,
    ) -> dict[str, Any]:
        """Cut a multicam edit from [start_s, end_s, camera] rows (times in the shared timeline)."""
        cut: dict[str, Any] = _jsonable(
            await asyncio.to_thread(svc.multicam_cut, session_id, cameras, offsets, switch_list, output, drifts)
        )
        return cut

    @tool
    async def batch_process(
        session_id: SessionId,
        recipe: BatchRecipe,
        ctx: Context,
        output: str = "batch-report.json",
        dry_run: bool = False,
        force: bool = False,
        wait_s: WaitS = 60,
    ) -> dict[str, Any]:
        """Apply a recipe (glob + ordered ffmpeg steps) to every matching session asset, each step's output
        feeding the next. A content-hash cache skips unchanged inputs; dry_run returns the plan; force ignores
        the cache. Returns the plan or the finished job, and saves a JSON report asset."""
        # Submit on the event loop (the job manager needs a running loop); the work itself runs in the job.
        result = svc.batch_process(session_id, recipe, output, dry_run=dry_run, force=force)
        if isinstance(result, dict):
            return {"dry_run": True, **result}
        job = await follow(result, wait_s, ctx)
        return {"job": job.model_dump(mode="json")}

    @mcp.prompt()
    def explainer_video(topic: str, length_s: int = 45, aspect: Literal["16:9", "9:16"] = "9:16") -> str:
        """A workflow for a fast animated explainer video on a topic."""
        return (
            f"Make a {length_s} s {aspect} animated explainer about: {topic}.\n"
            "1. session_create. 2. Write a script of short spoken lines with a hook in the first 2 seconds. "
            "3. tts each line, stt the result for word timings. 4. Plan a big visual change every 0.2-0.6 s. "
            "5. timeline_save, then preview_frame on frame 0 and on key frames. 6. render, quality_check, "
            f"contact_sheet; fix and repeat until every gate passes.\n\n{STYLE_GUIDE}"
        )

    return mcp
