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
from dataclasses import asdict, fields
from typing import Annotated, Any, Literal, ParamSpec, TypeVar

from mcp import ClientSession
from mcp.server import MCPServer
from mcp.server.mcpserver import Context, Image
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, Field

from ..core import __version__
from ..core.actions import EFFECTS, ActionDescriptor, ActionRegistry
from ..core.catalog import STYLE_GUIDE, catalog
from ..core.db import FINISHED, Function, Job, Session, SessionAsset
from ..core.engines.blender import BlenderScene
from ..core.per_action_approval import ApprovalThreshold, decide
from ..core.sandbox import FunctionKind
from ..core.schemas import Effect, Timeline
from ..core.service import Service
from ..core.voices import Voice
from .mcp_client import ConnectorConfig, McpConnector, config_from_descriptor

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

# Per-action approval (OpenMontage #31): a model-backed call whose worst-case list price is
# above this must carry the person's yes. The engines here run locally, so today these are
# caps for a paid-provider route, not bills.
APPROVAL_THRESHOLD = ApprovalThreshold(threshold_usd=0.50, require_approval_above=True)
TTS_CALL_USD = 0.03  # highest TTS list price in vicp/core/providers/adapters.py (elevenlabs, cartesia)
SFX_CALL_USD = 0.05  # highest music list price there (suno)
IMAGE_CALL_USD = 0.04  # highest image list price there (openai_gpt_image, fal_flux_pro, nano_banana, bfl_flux)
VIDEO_CALL_USD = 0.12  # highest video list price there (veo)
MUSIC_CALL_USD = 0.05  # highest music list price there (suno)
# lipsync_render bounds its ffmpeg decode so a stuck process cannot hold the MCP call open forever.
DECODE_TIMEOUT_S = 60.0


def _confirmed(
    action: str,
    cost_usd: float,
    confirmed: bool,
    threshold: ApprovalThreshold | None = None,
) -> None:
    """Refuse a spend/send action until the person has confirmed it (OpenFilm ``_confirmed``).

    ``cost_usd`` is the worst-case list price of the call, not a bill. An action at or below
    the threshold (``threshold`` or :data:`APPROVAL_THRESHOLD`, 0.50 USD) runs unasked; above
    it the caller must pass ``confirmed=True`` after asking the person.

    Raises:
        RuntimeError: when the cost exceeds the threshold and ``confirmed`` is false.
    """
    limit = threshold or APPROVAL_THRESHOLD
    allowed, reason = decide(cost_usd, limit, approved=confirmed)
    if not allowed:
        raise RuntimeError(
            f"{action} would cost ${cost_usd:.2f}, over the ${limit.threshold_usd:.2f} approval threshold "
            f"({reason}): ask the person first, then call it again with confirmed=True"
        )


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


# ---------------------------------------------------------------------------------------------- actions
# Process-local action registry behind actions_list/actions_invoke. The built-in entries are
# safe read-only actions registered on every call (registration replaces by name); in-process
# callers may register more through action_registry().
_ACTION_REGISTRY = ActionRegistry()


def action_registry() -> ActionRegistry:
    """The process-local action registry the MCP action tools read and runtime callers extend."""
    return _ACTION_REGISTRY


def _register_builtin_actions(svc: Service) -> None:
    """Register the built-in read-only actions (idempotent by name) against this service."""
    registry = action_registry()
    library_root = svc.settings.data_dir / "projects"

    def list_pipelines(_arguments: dict[str, Any]) -> dict[str, Any]:
        from ..core.project_scaffold import available_pipelines, load_pipeline

        items: list[dict[str, Any]] = []
        for name in available_pipelines():
            manifest = load_pipeline(name)
            items.append(
                {
                    "name": manifest.name,
                    "description": manifest.description,
                    "stages": [stage.name for stage in manifest.stages],
                    "render_runtime": manifest.render_runtime,
                }
            )
        return {"pipelines": items, "count": len(items)}

    def list_projects(arguments: dict[str, Any]) -> dict[str, Any]:
        from ..core.project_scaffold import list_projects as scan_projects

        root = str(arguments.get("root") or library_root)
        rows = scan_projects(root)
        return {"root": root, "count": len(rows), "projects": rows}

    if registry.get("list-pipelines") is None:
        registry.register(
            ActionDescriptor(
                name="list-pipelines",
                summary="List the pipeline manifests in pipeline_defs with their stages.",
                input_schema={"type": "object", "properties": {}},
                effects=frozenset({"read"}),
                handler=list_pipelines,
            )
        )
    if registry.get("list-projects") is None:
        registry.register(
            ActionDescriptor(
                name="list-projects",
                summary="List vicp projects under the library directory (or a given root).",
                input_schema={"type": "object", "properties": {"root": {"type": "string"}}},
                effects=frozenset({"read"}),
                handler=list_projects,
            )
        )


# ---------------------------------------------------------------------------------------------- connectors
# Test seam: when set, connector_call builds its session with this factory instead of connecting to a
# real MCP server (tests inject a fake session). None in production.
_CONNECTOR_SESSION_FACTORY: Callable[[ConnectorConfig], ClientSession] | None = None


def _connector_config_from_json(text: str) -> ConnectorConfig | None:
    """A :class:`ConnectorConfig` from a JSON object string, or None when ``text`` is not one."""
    try:
        raw = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(raw, dict):
        return None
    known = {item.name for item in fields(ConnectorConfig)}
    values: dict[str, Any] = {key: value for key, value in raw.items() if key in known}
    if not str(values.get("name", "")).strip():
        values["name"] = "connector"
    return ConnectorConfig(**values)


async def _resolve_connector_config(connector: str, directory: str) -> ConnectorConfig | None:
    """The config for ``connector``: plugins loaded from ``directory`` first, then a JSON config, then
    the plugin runtime registry."""
    from ..core.plugin_runtime import find_connector, shared_registry

    if directory.strip():
        await asyncio.to_thread(shared_registry().load, directory)
    parsed = _connector_config_from_json(connector)
    if parsed is not None:
        return parsed
    descriptor = find_connector(shared_registry(), connector)
    return config_from_descriptor(descriptor) if descriptor is not None else None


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
    async def preview_stats(session_id: SessionId) -> dict[str, int]:
        """Previewer counters for the session's current timeline: hits, misses, rendered, prepared, evictions,
        prepared_scenes and reused (all zero when the session never previewed)."""
        return await asyncio.to_thread(svc.preview_stats, session_id)

    @tool
    async def still_save(
        session_id: SessionId,
        timeline: str,
        frame: Annotated[int, Field(ge=0)],
        output: str = "still.png",
        crop: Annotated[
            tuple[int, int, int, int] | None, Field(description="x, y, width, height in pixels, clamped to the frame")
        ] = None,
        zoom: Annotated[float, Field(ge=1.0, description="Centre zoom factor applied after crop")] = 1.0,
        ids: Annotated[bool, Field(description="Draw the layer ids over the frame")] = False,
    ) -> SessionAsset:
        """Save one full-resolution frame as a PNG asset (thumbnails, plates, title cards)."""
        return await asyncio.to_thread(
            svc.save_still, session_id, timeline, frame, output, crop=crop, zoom=zoom, ids=ids
        )

    @tool
    async def render(
        session_id: SessionId,
        timeline: str,
        ctx: Context,
        output: str = "render.mp4",
        start_f: Annotated[int, Field(ge=0)] = 0,
        end_f: Annotated[int | None, Field(gt=0)] = None,
        draft: Annotated[
            bool, Field(description="Half size, fastest preset, no loudness pass - a quick preview")
        ] = False,
        wait_s: WaitS = 30,
    ) -> Job:
        """Render a stored timeline to H.264/AAC MP4 (parallel segments, GPU encoder when available, -14 LUFS).
        Use start_f/end_f to render a section, draft for a quick half-size preview."""
        return await follow(svc.render(session_id, timeline, output, start_f, end_f, draft), wait_s, ctx)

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
        provider: Annotated[
            str | None, Field(description="Cloud provider to generate with instead of the local engine")
        ] = None,
        confirmed: Annotated[bool, Field(description="The person agreed to the cost of this call")] = False,
        wait_s: WaitS = 60,
    ) -> Job:
        """Speech from text with coqui-tts. Send one to three sentences per call; clone only a voice you have
        consent for. Models run one at a time unless the operator raises the TTS concurrency.

        Name a ``provider`` (elevenlabs, openai, heygen, dashscope ...) to generate through the provider
        catalog instead: the job's result carries the GenerationResult - provider, ok, audio_url, meta,
        dry_run and error - and a dry run is returned when that provider has no key configured."""
        _confirmed("tts", TTS_CALL_USD, confirmed)
        if provider is not None:
            return await follow(svc.provider_generate(session_id, "tts", {"text": text}, provider), wait_s, ctx)
        return await follow(
            svc.tts(session_id, text, output, model, speaker_asset, language, speaker, voice_id), wait_s, ctx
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
        provider: Annotated[
            str | None, Field(description="Cloud provider to generate with instead of the local synth")
        ] = None,
        confirmed: Annotated[bool, Field(description="The person agreed to the cost of this call")] = False,
        wait_s: WaitS = 30,
    ) -> Job:
        """Synthesize a sound effect or music bed from the catalog (whoosh, pop, impact, riser, pad, ...).

        Name a ``provider`` (elevenlabs, ...) to generate through the provider catalog instead: the job's
        result carries the GenerationResult - provider, ok, audio_url, meta, dry_run and error - and a dry
        run is returned when that provider has no key configured."""
        _confirmed("sfx", SFX_CALL_USD, confirmed)
        if provider is not None:
            prompt = name if not params else f"{name} ({json.dumps(params, sort_keys=True)})"
            return await follow(svc.provider_generate(session_id, "sfx", {"text": prompt}, provider), wait_s, ctx)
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
        crop: Annotated[
            tuple[int, int, int, int] | None, Field(description="x, y, width, height in pixels, clamped to the frame")
        ] = None,
        zoom: Annotated[float, Field(ge=1.0, description="Centre zoom factor applied after crop")] = 1.0,
        ids: Annotated[bool, Field(description="Draw the session timeline's layer ids over the frame")] = False,
    ) -> Image:
        """Look at a video asset at time t (seconds), or an image; crop/zoom for detail, ids to label layers."""
        return Image(
            data=await asyncio.to_thread(svc.inspect_frame, session_id, asset, t, width, crop=crop, zoom=zoom, ids=ids),
            format="png",
        )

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
        from ..core.reference import analyze_reference, propose_concepts

        brief = await asyncio.to_thread(analyze_reference, path)
        concepts = propose_concepts(brief, n=3) if topic else []
        return _jsonable({**brief, "concepts": concepts})  # type: ignore[no-any-return]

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

        return _jsonable(await asyncio.to_thread(detect_silence, path, noise_db=noise_db, min_silence_s=min_silence_s))  # type: ignore[no-any-return]

    @tool
    async def reframe_plan(
        src_w: int,
        src_h: int,
        dst_w: int,
        dst_h: int,
        face_detections: list[list[dict[str, float]]] | None = None,
    ) -> dict[str, Any]:
        """Plan an auto-reframe crop for a source to a destination aspect.

        ``face_detections`` holds one list per frame of ``{"x", "y", "w", "h"}``
        face boxes in source pixels; the crop then follows the primary face and
        the response adds the per-frame ``frames`` crops.
        """
        from ..core.face_tracking import detections_to_boxes
        from ..core.reframe import plan_reframe

        boxes = None
        if face_detections is not None:
            try:
                boxes = detections_to_boxes(face_detections)
            except ValueError as exc:
                raise ToolError(str(exc)) from None
        p = await asyncio.to_thread(plan_reframe, src_w, src_h, dst_w, dst_h, face_detections=boxes)
        result: dict[str, Any] = {
            "crop_w": p.crop_w,
            "crop_h": p.crop_h,
            "crop_x": p.crop_x,
            "crop_y": p.crop_y,
            "ffmpeg_crop": p.ffmpeg_crop(),
        }
        if face_detections is not None:
            result["frames"] = [list(f) for f in p.frames or []]
        return result

    @tool
    async def enhance_upscale(path: str, scale: int = 2, output: str | None = None) -> dict[str, Any]:
        """Upscale an image (Real-ESRGAN if available, else Lanczos)."""
        from ..core.enhance import upscale

        return _jsonable(await asyncio.to_thread(upscale, path, scale, output))  # type: ignore[no-any-return]

    @tool
    async def enhance_remove_bg(path: str, output: str | None = None, threshold: int = 230) -> dict[str, Any]:
        """Remove image background (rembg if available, else luminance keying)."""
        from ..core.enhance import remove_background

        return _jsonable(await asyncio.to_thread(remove_background, path, output, threshold))  # type: ignore[no-any-return]

    @tool
    async def enhance_restore_face(path: str, output: str | None = None) -> dict[str, Any]:
        """Restore/enhance a face (CodeFormer/GFPGAN if available, else unsharp)."""
        from ..core.enhance import restore_face

        return _jsonable(await asyncio.to_thread(restore_face, path, output))  # type: ignore[no-any-return]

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
        """Plan an auto-reframe crop for a source to a destination aspect."""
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

        h = await asyncio.to_thread(histogram, path, bins)
        return _jsonable({"bins": h.bins, "red": h.red, "green": h.green, "blue": h.blue})  # type: ignore[no-any-return]

    @tool
    async def color_apply_curve(path: str, output: str, points: list[tuple[float, float]]) -> dict[str, Any]:
        """Apply a tone curve to an image and save it."""
        from ..core.color_scopes import apply_curve

        return _jsonable(await asyncio.to_thread(apply_curve, path, output, points))  # type: ignore[no-any-return]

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
    async def analysis_scenes(path: str, threshold: float = 0.3) -> dict[str, Any]:
        """Detect scene boundaries in a video."""
        from ..core.scene_detect import detect_scenes

        r = await asyncio.to_thread(detect_scenes, path, threshold)
        return _jsonable({"count": r.count, "scenes": [{"start": s.start_s, "end": s.end_s} for s in r.scenes]})  # type: ignore[no-any-return]

    @tool
    async def analysis_audio(path: str, silence_db: float = -35.0, min_silence_s: float = 0.5) -> dict[str, Any]:
        """Measure loudness, true peak, clipping and silence ratio."""
        from ..core.audio_analysis import analyze_audio

        r = await asyncio.to_thread(analyze_audio, path, silence_db=silence_db, min_silence_s=min_silence_s)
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
    async def timeline_overrides_apply(timeline: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
        """Apply hand edits (text, transform, fade, volume, split_at) on top of a timeline and report the
        resulting layer count, the changed layer ids and the override keys this schema cannot honour."""
        from ..core.overrides import apply_overrides, unsupported_overrides
        from ..core.schemas import Timeline

        def run() -> dict[str, Any]:
            tl = Timeline.model_validate(timeline)
            edits = {key: value for key, value in overrides.items() if isinstance(value, dict)}
            updated = apply_overrides(tl, edits)
            before = {layer.id: layer for layer in tl.layers}
            after = {layer.id: layer for layer in updated.layers}
            return {
                "layers": len(updated.layers),
                "changed": sorted(layer_id for layer_id, layer in after.items() if before.get(layer_id) != layer),
                "unsupported": unsupported_overrides(edits),
            }

        return _jsonable(await asyncio.to_thread(run))  # type: ignore[no-any-return]

    @tool
    async def analysis_image_metrics(path: str) -> dict[str, Any]:
        """Compute sharpness, brightness, contrast, colorfulness and exposure issues for an image."""
        from ..core.image_metrics import analyze_image

        m = await asyncio.to_thread(analyze_image, path)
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

        g = await asyncio.to_thread(detect_beats, path)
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
        """Search six free archives (NASA, Wikimedia, Openverse, Internet Archive, LOC, Met); no API key."""
        from ..core.stock_fetch import search_all

        hits = await asyncio.to_thread(search_all, query, limit)
        return _jsonable(  # type: ignore[no-any-return]
            {
                "hits": [
                    {"source": h.source, "title": h.title, "url": h.url, "thumb": h.thumb, "license": h.license}
                    for h in hits
                ]
            }
        )

    @tool
    async def stock_download(url: str, dest: str, max_bytes: int = 209715200) -> dict[str, Any]:
        """Download a stock media URL to disk with a hard size cap."""
        from ..core.stock_fetch import download

        return _jsonable(await asyncio.to_thread(download, url, dest, max_bytes))  # type: ignore[no-any-return]

    @tool
    async def storyboard_generate(topic: str, lines: list[str], words_per_second: float = 2.5) -> dict[str, Any]:
        """Turn script lines into shot cards with shot types, durations and prompts."""
        from ..core.storyboard import generate_storyboard, to_dict

        board = await asyncio.to_thread(generate_storyboard, topic, lines, words_per_second)
        return _jsonable(to_dict(board))  # type: ignore[no-any-return]

    @tool
    async def library_typography() -> dict[str, Any]:
        """List kinetic-typography presets."""
        from ..core.typography import ANIMATIONS

        return _jsonable({"animations": [a.__dict__ for a in ANIMATIONS.values()]})  # type: ignore[no-any-return]

    @tool
    async def library_transitions() -> dict[str, Any]:
        """List transition presets."""
        from ..core.transition_lib import TRANSITIONS

        return _jsonable({"transitions": [t.__dict__ for t in TRANSITIONS.values()]})  # type: ignore[no-any-return]

    @tool
    async def library_templates() -> dict[str, Any]:
        """List timeline templates (intro, outro, lower third, end card, title card)."""
        from ..core.templates import TEMPLATES

        return _jsonable({"templates": [t.__dict__ for t in TEMPLATES.values()]})  # type: ignore[no-any-return]

    @tool
    async def library_sound_packs() -> dict[str, Any]:
        """List procedural sound-design packs."""
        from ..core.sound_design import PACKS

        return _jsonable({"packs": {name: [c.__dict__ for c in cues] for name, cues in PACKS.items()}})  # type: ignore[no-any-return]

    @tool
    async def library_logo_reveals() -> dict[str, Any]:
        """List logo/intro reveal presets."""
        from ..core.logo_anim import REVEALS

        return _jsonable({"reveals": [r.__dict__ for r in REVEALS.values()]})  # type: ignore[no-any-return]

    @tool
    async def library_caption_styles() -> dict[str, Any]:
        """List caption style presets (clean, karaoke, tiktok, ...)."""
        from ..core.caption_styles import STYLES

        return _jsonable({"styles": [s.__dict__ for s in STYLES.values()]})  # type: ignore[no-any-return]

    @tool
    async def library_palettes() -> dict[str, Any]:
        """List color palettes as CSS variables."""
        from ..core.palettes import PALETTES, to_css_vars

        return _jsonable({"palettes": {name: to_css_vars(p) for name, p in PALETTES.items()}})  # type: ignore[no-any-return]

    @tool
    async def library_layouts() -> dict[str, Any]:
        """List scene composition layouts."""
        from ..core.layouts import LAYOUTS

        return _jsonable(  # type: ignore[no-any-return]
            {
                "layouts": [
                    {
                        "name": lay.name,
                        "description": lay.description,
                        "boxes": {k: b.__dict__ for k, b in lay.boxes.items()},
                    }
                    for lay in LAYOUTS.values()
                ]
            }
        )

    @tool
    async def library_routes() -> dict[str, Any]:
        """List provider routing chains with fallbacks."""
        from ..core.routing import ROUTES

        return _jsonable({"routes": [r.__dict__ for r in ROUTES.values()]})  # type: ignore[no-any-return]

    @tool
    async def bundle_build(entries: list[dict[str, Any]], manifest: dict[str, Any], out_zip: str) -> dict[str, Any]:
        """Build a zip export bundle (media + manifest.json)."""
        from ..core.bundle import BundleEntry, build_bundle

        parsed = [BundleEntry(**e) for e in entries]
        return _jsonable(await asyncio.to_thread(build_bundle, parsed, manifest, out_zip))  # type: ignore[no-any-return]

    @tool
    async def audio_ducking_plan(
        voice_segments: list[tuple[float, float]],
        music_gain_db: float,
        total_s: float,
        depth_db: float = -12.0,
        hold_s: float = 0.0,
    ) -> dict[str, Any]:
        """Plan music ducking under voice with an attack/hold/release envelope."""
        from ..core.ducking import DuckConfig, ffmpeg_sidechain_filter, plan_ducking

        cfg = DuckConfig(depth_db=depth_db, hold_s=hold_s)
        return _jsonable(  # type: ignore[no-any-return]
            {
                "points": plan_ducking(voice_segments, music_gain_db, cfg, total_s),
                "filter": ffmpeg_sidechain_filter(cfg),
            }
        )

    @tool
    async def thumbnails_plan(
        duration_s: float, scenes: list[tuple[float, float]] | None = None, n: int = 5
    ) -> dict[str, Any]:
        """Plan thumbnail/poster frame candidates and pick the best poster time."""
        from ..core.thumbnails import plan_thumbnail

        plan = await asyncio.to_thread(plan_thumbnail, duration_s, scenes, n)
        return _jsonable(  # type: ignore[no-any-return]
            {"candidates": plan.candidate_times, "chosen_s": plan.chosen_s, "score": plan.score, "reason": plan.reason}
        )

    @tool
    async def publish_chapters(cues: list[tuple[float, float, str]], min_gap_s: float = 30.0) -> dict[str, Any]:
        """Build chapter markers from transcript cues and YouTube timestamps."""
        from ..core.chapters import build_chapters, youtube_timestamps

        chapters = await asyncio.to_thread(build_chapters, cues, min_gap_s)
        return _jsonable(  # type: ignore[no-any-return]
            {
                "chapters": [{"start_s": c.start_s, "title": c.title} for c in chapters],
                "youtube": youtube_timestamps(chapters),
            }
        )

    @tool
    async def publish_metadata(
        topic: str, summary: str, platform: str = "youtube", max_tags: int = 8
    ) -> dict[str, Any]:
        """Generate publish metadata (title, description, tags, hashtags) with platform limits."""
        from ..core.metadata import build_metadata, to_dict, validate_metadata

        meta = await asyncio.to_thread(build_metadata, topic, summary, platform, max_tags)
        return _jsonable({"metadata": to_dict(meta), "errors": validate_metadata(meta, platform)})  # type: ignore[no-any-return]

    @tool
    async def publish_loudness(name: str = "youtube") -> dict[str, Any]:
        """Return a loudness profile and its ffmpeg loudnorm filter."""
        from ..core.loudness import get_profile, loudnorm_filter

        p = get_profile(name)
        if p is None:
            return {"error": "unknown profile"}
        return _jsonable(  # type: ignore[no-any-return]
            {
                "name": p.name,
                "target_lufs": p.target_lufs,
                "true_peak_db": p.true_peak_db,
                "lra": p.lra,
                "filter": loudnorm_filter(p),
            }
        )

    @tool
    async def watermark_args(
        image_path: str,
        position: str = "bottom_right",
        opacity: float = 1.0,
        scale: float = 0.15,
        margin_px: int = 24,
        width: int = 1920,
        height: int = 1080,
    ) -> dict[str, Any]:
        """Build ffmpeg watermark overlay args for a logo image."""
        from ..core.watermark import Watermark, ffmpeg_args, validate

        wm = Watermark(
            image_path=image_path,
            position=position,  # type: ignore[arg-type]
            opacity=opacity,
            scale=scale,
            margin_px=margin_px,
        )
        return _jsonable(  # type: ignore[no-any-return]
            {"errors": validate(wm), "args": ffmpeg_args(wm, width, height)}
        )

    @tool
    async def publish_localize(source_lang: str, target_langs: list[str], dub: bool = True) -> dict[str, Any]:
        """Plan a localization/dub run for a source language into target languages."""
        from ..core.localize import plan_localization

        plan = await asyncio.to_thread(plan_localization, source_lang, target_langs, dub=dub)
        return _jsonable(plan.__dict__)  # type: ignore[no-any-return]

    @tool
    async def publish_render_report(
        path: str, expected_duration_s: float | None = None, has_subtitles: bool = False
    ) -> dict[str, Any]:
        """Build a post-render verification report (ffprobe facts, loudness, subtitles)."""
        from ..core.render_report import build_report, to_dict

        report = await asyncio.to_thread(
            build_report, path, expected_duration_s=expected_duration_s, has_subtitles=has_subtitles
        )
        return _jsonable(to_dict(report))  # type: ignore[no-any-return]

    @tool
    async def publish_log_entry(platform: str, title: str, url: str = "", status: str = "queued") -> dict[str, Any]:
        """Append an entry to the publish log."""
        from pathlib import Path

        from ..core.publish_log import PublishEntry, PublishLog

        log = PublishLog(Path("/tmp/vicp-publish.json"))  # noqa: S108
        entry = PublishEntry(platform=platform, title=title, url=url, status=status)
        await asyncio.to_thread(log.append, entry)
        return _jsonable({"count": log.count(), "entries": log.read()})  # type: ignore[no-any-return]

    @tool
    async def version_diff(old_files: list[str], new_files: list[str]) -> dict[str, Any]:
        """Diff two project version file lists."""
        from ..core.version_diff import diff_versions, summarize

        diff = await asyncio.to_thread(diff_versions, old_files, new_files)
        return _jsonable(  # type: ignore[no-any-return]
            {
                "added": diff.added,
                "removed": diff.removed,
                "changed": diff.changed,
                "unchanged": diff.unchanged,
                "summary": summarize(diff),
            }
        )

    @tool
    async def version_list(root: str = "/tmp/vicp-versions") -> dict[str, Any]:  # noqa: S108
        """List stored project versions, newest first."""
        from pathlib import Path

        from ..core.version_history import VersionStore, list_versions

        versions = await asyncio.to_thread(list_versions, VersionStore(Path(root)))
        return {"versions": versions, "count": len(versions)}

    @tool
    async def version_restore(version_id: str, root: str = "/tmp/vicp-versions") -> dict[str, Any]:  # noqa: S108
        """Restore a stored version as a new version (history is never deleted)."""
        from pathlib import Path

        from ..core.version_history import VersionStore, restore_version

        try:
            restored = await asyncio.to_thread(restore_version, VersionStore(Path(root)), version_id)
        except KeyError:
            return {"ok": False, "error": "unknown version"}
        return {"ok": True, "version": restored}

    @tool
    async def version_merge(base: dict[str, Any], ours: dict[str, Any], theirs: dict[str, Any]) -> dict[str, Any]:
        """3-way merge JSON-like dicts; conflicting keys keep ours and are reported."""
        from ..core.version_history import merge3

        merged, conflicts = await asyncio.to_thread(merge3, base, ours, theirs)
        return {"merged": merged, "conflicts": conflicts}

    @tool
    async def storyboard_shot_list(text: str) -> dict[str, Any]:
        """Parse a markdown shot list into structured shots."""
        from ..core.shot_list import parse_shot_list, to_markdown, total_duration

        shots = await asyncio.to_thread(parse_shot_list, text)
        return _jsonable(  # type: ignore[no-any-return]
            {
                "shots": [s.__dict__ for s in shots],
                "markdown": to_markdown(shots),
                "total_duration": total_duration(shots),
            }
        )

    @tool
    async def film_html_parse(html: str) -> dict[str, Any]:
        """Parse a film.html (OpenFilm format) into width/height/duration/clips."""
        from ..core.film_html import parse_film_html

        return _jsonable(await asyncio.to_thread(parse_film_html, html))  # type: ignore[no-any-return]

    @tool
    async def film_html_overrides(html: str) -> dict[str, Any]:
        """Extract the overrides JSON block from a film.html."""
        from ..core.film_html import extract_overrides

        return _jsonable(await asyncio.to_thread(extract_overrides, html))  # type: ignore[no-any-return]

    @tool
    async def film_html_export(timeline: dict[str, Any], title: str = "film") -> dict[str, Any]:
        """Render a validated timeline to a minimal film.html document (clips, tracks, audio, overrides)."""
        from ..core.film_html import timeline_to_film_html
        from ..core.schemas import Timeline

        html = await asyncio.to_thread(lambda: timeline_to_film_html(Timeline.model_validate(timeline), title))
        return {"html": html, "chars": len(html)}

    @tool
    async def film_overrides_apply(html: str, overrides: dict[str, Any]) -> dict[str, Any]:
        """Merge an overrides document into a film.html and return the resulting overrides block."""
        from ..core.film_html import apply_overrides, extract_overrides

        def run() -> dict[str, Any]:
            updated = apply_overrides(html, overrides)
            return {"overrides": extract_overrides(updated), "chars": len(updated)}

        return _jsonable(await asyncio.to_thread(run))  # type: ignore[no-any-return]

    @tool
    async def score_provider(
        provider: str, dims: dict[str, float], weights: dict[str, float] | None = None
    ) -> dict[str, Any]:
        """Score a provider on 7 dimensions."""
        from ..core.scoring import ScoreWeights, explain
        from ..core.scoring import score_provider as _score

        w = ScoreWeights(**weights) if weights else None
        sc = await asyncio.to_thread(_score, provider, dims, w)
        return _jsonable({"provider": sc.provider, "total": sc.total, "explanation": explain(sc)})  # type: ignore[no-any-return]

    @tool
    async def select_provider(capability: str, available: list[str], user_pref: str | None = None) -> dict[str, Any]:
        """Select best provider for a capability with fallback chains."""
        from ..core.selectors import select

        return _jsonable({"selected": await asyncio.to_thread(select, capability, available, user_pref=user_pref)})  # type: ignore[no-any-return]

    @tool
    async def budget_mode_decide(
        mode: str, spent_usd: float, budget_usd: float, action_cost_usd: float
    ) -> dict[str, Any]:
        """Decide whether an action is allowed under a budget mode (observe/warn/cap)."""
        from ..core.budget_modes import decide, mode_from_str

        d = await asyncio.to_thread(decide, mode_from_str(mode), spent_usd, budget_usd, action_cost_usd)
        return _jsonable(d.__dict__)  # type: ignore[no-any-return]

    @tool
    async def slideshow_risk(dims: dict[str, float]) -> dict[str, Any]:
        """Score slideshow risk across 6 dimensions and return verdict."""
        from ..core.slideshow_risk import score, to_dict

        return _jsonable(await asyncio.to_thread(lambda: to_dict(score(dims))))  # type: ignore[no-any-return]

    @tool
    async def cost_log_entry(provider: str, capability: str, amount_usd: float, note: str = "") -> dict[str, Any]:
        """Append a cost entry to the cost log."""
        from pathlib import Path

        from ..core.cost_log import CostEntry, CostLog

        log = CostLog(Path("/tmp/vicp-costlog.json"))  # noqa: S108
        entry = CostEntry(provider=provider, capability=capability, amount_usd=amount_usd, note=note)
        await asyncio.to_thread(log.append, entry)
        return _jsonable({"total_usd": log.total_usd(), "by_provider": log.by_provider()})  # type: ignore[no-any-return]

    @tool
    async def runtime_lock(runtime: str, locked_by: str = "system") -> dict[str, Any]:
        """Lock a render runtime choice (swaps are rejected once locked)."""
        from pathlib import Path

        from ..core.runtime_lock import RuntimeLockStore

        store = RuntimeLockStore(Path("/tmp/vicp-runtime.json"))  # noqa: S108
        lock = await asyncio.to_thread(store.lock, runtime, locked_by)
        return _jsonable(lock.__dict__)  # type: ignore[no-any-return]

    @tool
    async def platform_profile_list() -> dict[str, Any]:
        """List available platform render profiles (OpenMontage #38)."""
        from ..core.profile_list import list_profiles

        return _jsonable({"profiles": await asyncio.to_thread(list_profiles)})  # type: ignore[no-any-return]

    @tool
    async def profile_get(name: str) -> dict[str, Any]:
        """Get a platform render profile by name."""
        from ..core.profile_list import get_profile

        p = await asyncio.to_thread(get_profile, name)
        return _jsonable({"profile": (p.__dict__ if p else None)})  # type: ignore[no-any-return]

    @tool
    async def env_parse(text: str, required: list[str] | None = None) -> dict[str, Any]:
        """Parse .env text and validate required keys."""
        from ..core.env_keys import parse_env, validate_required

        env = await asyncio.to_thread(parse_env, text)
        missing = await asyncio.to_thread(validate_required, env, required or [])
        return _jsonable({"env": env, "missing": missing})  # type: ignore[no-any-return]

    @tool
    async def editor_state(
        duration_f: int = 300, action: str = "play", frame: int = 0, rate: float = 1.0
    ) -> dict[str, Any]:
        """Transport/selection state of an editor session (play, pause, seek, rate, select, undo, redo)."""
        from ..core.editor_state import (
            new_state,
            pause,
            play,
            redo,
            seek,
            select,
            set_rate,
            to_dict,
            undo,
        )

        state = new_state(duration_f)
        label: str | None = None
        match action:
            case "play":
                state = play(state)
            case "pause":
                state = pause(state)
            case "seek":
                state = seek(state, frame)
            case "rate":
                state = set_rate(state, rate)
            case "select":
                state = select(state, layer_ids=[f"layer_{frame}"])
            case "undo":
                state, label = undo(state)
            case "redo":
                state, label = redo(state)
        return _jsonable({**to_dict(state), "undo_label": label})  # type: ignore[no-any-return]

    @tool
    async def editor_state_transport(duration_f: int, action: str, frame: int = 0, rate: float = 1.0) -> dict[str, Any]:
        """Transport state after one action (play, pause, seek, rate) on a timeline of duration_f frames."""
        from ..core.editor_state import new_state, pause, play, seek, set_rate, to_dict

        state = new_state(duration_f)
        match action:
            case "play":
                state = play(state)
            case "pause":
                state = pause(state)
            case "seek":
                state = seek(state, frame)
            case "rate":
                state = set_rate(state, rate)
            case _:
                raise ValueError(f"unknown transport action {action!r} (play, pause, seek, rate)")
        return _jsonable(to_dict(state))  # type: ignore[no-any-return]

    @tool
    async def chroma_key_filter(
        color: tuple[int, int, int] = (0, 255, 0), similarity: float = 0.1, blend: float = 0.1, despill: float = 0.5
    ) -> dict[str, Any]:
        """Build the ffmpeg chroma-key + despill filter for green/blue screen footage."""
        from ..core.chroma_key import ffmpeg_filter, plan, to_dict

        p = await asyncio.to_thread(plan, color, similarity, blend, despill)
        return _jsonable({"filter": ffmpeg_filter(p), "plan": to_dict(p)})  # type: ignore[no-any-return]

    @tool
    async def beauty_filter(
        smoothing: float = 0.4, sharpen: float = 0.2, brightness: float = 0.0, warmth: float = 0.0
    ) -> dict[str, Any]:
        """Build a beauty/skin-smoothing ffmpeg filter chain."""
        from ..core.beauty import ffmpeg_filter, plan

        p = await asyncio.to_thread(plan, smoothing, sharpen, brightness, warmth)
        return _jsonable({"filter": ffmpeg_filter(p)})  # type: ignore[no-any-return]

    @tool
    async def proxy_plan(source_width: int, source_height: int, preset: str = "half") -> dict[str, Any]:
        """Plan a proxy render (resolution, codec) for an editor source."""
        from ..core.proxy_media import plan as proxy_plan_spec
        from ..core.proxy_media import to_dict

        spec = await asyncio.to_thread(proxy_plan_spec, source_width, source_height, preset)
        return _jsonable(to_dict(spec))  # type: ignore[no-any-return]

    @tool
    async def proxy_media_plan(source_width: int, source_height: int, preset: str = "half") -> dict[str, Any]:
        """Plan a proxy encode for a source frame: target size, codec, encoder, ffmpeg args and validation."""
        from ..core.proxy_media import ENCODERS, ffmpeg_args, to_dict, validate
        from ..core.proxy_media import plan as proxy_plan_spec

        def run() -> dict[str, Any]:
            spec = proxy_plan_spec(source_width, source_height, preset)
            return {
                **to_dict(spec),
                "encoder": ENCODERS.get(spec.codec, spec.codec),
                "ffmpeg_args": ffmpeg_args(spec, "source.mp4", "proxy.mp4"),
                "errors": validate(spec),
            }

        return _jsonable(await asyncio.to_thread(run))  # type: ignore[no-any-return]

    @tool
    async def multicam_plan(
        angles: list[dict[str, Any]], duration_s: float, switch_every_s: float = 8.0
    ) -> dict[str, Any]:
        """Plan a multicam angle switch timeline."""
        from ..core.multicam import Angle, plan_switches, to_dict, validate

        parsed = [
            Angle(
                name=str(a.get("name", "")),
                offset_s=float(a.get("offset_s", 0.0)),
                duration_s=float(a.get("duration_s", duration_s)),
            )
            for a in angles
        ]
        plan = await asyncio.to_thread(plan_switches, parsed, duration_s, switch_every_s)
        return _jsonable({**to_dict(plan), "errors": validate(plan)})  # type: ignore[no-any-return]

    @tool
    async def face_tracks(detections: list[list[dict[str, float]]]) -> dict[str, Any]:
        """Track face boxes across frames with greedy IoU association."""
        from ..core.face_tracking import Box, to_dict, track_faces

        boxes = [
            [
                Box(
                    x=d.get("x", 0.0),
                    y=d.get("y", 0.0),
                    w=d.get("w", 0.0),
                    h=d.get("h", 0.0),
                    score=d.get("score", 1.0),
                )
                for d in frame
            ]
            for frame in detections
        ]
        tracks = await asyncio.to_thread(track_faces, boxes)
        return _jsonable({"tracks": to_dict(tracks)})  # type: ignore[no-any-return]

    @tool
    async def plugin_discover(directory: str) -> dict[str, Any]:
        """Discover plugin manifests (plugin.json) under a directory."""
        from ..core.plugin_manifest import discover, to_dict

        found = await asyncio.to_thread(discover, directory)
        return _jsonable({"plugins": [to_dict(m) for m in found]})  # type: ignore[no-any-return]

    @tool
    async def plugin_runtime_load(directory: str, sandboxed: bool = True) -> dict[str, Any]:
        """Load plugins under a directory into the process-local runtime registry."""
        from ..core.plugin_runtime import registry_state, shared_registry

        registry = shared_registry()
        loaded = await asyncio.to_thread(registry.load, directory, sandboxed)
        payload: dict[str, Any] = _jsonable(
            {"directory": directory, "loaded": [plugin.manifest.name for plugin in loaded], **registry_state(registry)}
        )
        return payload

    @tool
    async def plugin_runtime_list() -> dict[str, Any]:
        """List the plugins loaded in the process-local runtime registry, with their errors."""
        from ..core.plugin_runtime import registry_state, shared_registry

        return _jsonable(registry_state(shared_registry()))  # type: ignore[no-any-return]

    @tool
    async def plugin_runtime_unload(name: str) -> dict[str, Any]:
        """Unload an entry or a whole plugin from the process-local runtime registry."""
        from ..core.plugin_runtime import registry_state, shared_registry

        registry = shared_registry()
        removed = await asyncio.to_thread(registry.unload, name)
        payload: dict[str, Any] = _jsonable({"name": name, "removed": removed, **registry_state(registry)})
        return payload

    @tool
    async def plugin_services() -> dict[str, Any]:
        """List the services loaded plugins declare: name, plugin, models, endpoint and whether the key is set."""
        from ..core.plugin_runtime import services_state, shared_registry

        return _jsonable({"services": services_state(shared_registry())})  # type: ignore[no-any-return]

    @tool
    async def plugin_connectors() -> dict[str, Any]:
        """List the connectors loaded plugins declare, with their target and operations."""
        from ..core.plugin_runtime import connectors_state, shared_registry

        return _jsonable({"connectors": connectors_state(shared_registry())})  # type: ignore[no-any-return]

    @tool
    async def connector_call(
        connector: str,
        tool: str,
        arguments: dict[str, Any] | None = None,
        directory: str = "",
    ) -> dict[str, Any]:
        """Call one tool of an MCP connector declared by a plugin.

        The connector is discovered in the plugin runtime (plugins under ``directory`` are loaded
        first when it is given) or described by ``connector`` itself as a ConnectorConfig JSON
        object (``{"name", "transport", "command", "args", "url", "timeout_s"}``). Its tools are
        listed to validate ``tool`` before the call, and the tool's result is returned. With no
        connector configured nothing is started: a dry run says how to configure one.
        """
        config = await _resolve_connector_config(connector, directory)
        if config is None:
            from ..core.plugin_runtime import connectors_state, shared_registry

            return {
                "dry_run": True,
                "connector": connector,
                "tool": tool,
                "arguments": dict(arguments or {}),
                "reason": f"no connector named {connector!r} is configured",
                "available_connectors": [item["name"] for item in connectors_state(shared_registry())],
                "how_to_configure": [
                    "Load the plugin that declares it: plugin_runtime_load(directory='/path/to/plugins').",
                    "Or pass a ConnectorConfig JSON object as `connector`, for example "
                    '{"name": "local", "transport": "stdio", "command": "npx", "args": ["-y", "some-mcp-server"]} '
                    'or {"name": "remote", "transport": "http", "url": "https://example.com/mcp"}.',
                    "Then call connector_call again with the connector name and a tool it exposes.",
                ],
            }
        client = McpConnector(config)
        factory = _CONNECTOR_SESSION_FACTORY
        if factory is not None:
            client.session = factory(config)
        else:
            await client.connect()
        try:
            names = [item.name for item in await client.list_tools()]
            if tool not in names:
                raise ToolError(
                    f"unknown tool {tool!r} on connector {config.name!r}; available: {', '.join(names) or 'none'}"
                )
            return await client.call_tool(tool, dict(arguments or {}))
        finally:
            await client.close()

    @tool
    async def plugin_service_find(name: str) -> dict[str, Any]:
        """Find one declared service by name and report its models and whether its key is configured."""
        from ..core.plugin_runtime import find_service, service_entry, shared_registry

        descriptor = find_service(shared_registry(), name)
        if descriptor is None:
            raise ToolError(f"unknown plugin service {name!r}")
        return _jsonable(service_entry(descriptor))  # type: ignore[no-any-return]

    @tool
    async def plugin_tools() -> dict[str, Any]:
        """List the tools loaded plugins expose, with the plugin that declares each and its runtime kind.

        A plugin entry exposes a tool in one of two ways: a ``TOOLS`` mapping of tool name to
        callable (``TOOLS = {"greet": greet}``) or a callable named ``tool_<name>``
        (``def tool_greet(...)``, listed under its full attribute name). The registry is read
        when this tool runs, so the answer follows plugin load/unload at once. An MCP server's
        own tool list is fixed when it is built, which is why plugin tools are reached through
        ``plugin_tool_call`` instead of being registered one by one.
        """
        from ..core.plugin_runtime import plugin_tools_state, shared_registry

        found = plugin_tools_state(shared_registry())
        return {"tools": found, "count": len(found)}

    @tool
    async def plugin_skills() -> dict[str, Any]:
        """List the agent skills loaded plugins declare, with the plugin that provides each.

        A plugin entry declares skills with a ``SKILLS`` list of objects
        (``{"name", "description", "requires"}``) or a ``skills`` attribute;
        SKILL.md-style documents are read with ``skills_from_directory``. The
        registry is read when this tool runs, so the answer follows plugin
        load/unload at once, and skills are deduplicated by provider and name.
        """
        from ..core.agent_skills import register_plugin_skills, to_dict
        from ..core.plugin_runtime import shared_registry

        registered = await asyncio.to_thread(register_plugin_skills, shared_registry())
        found = [to_dict(skill) for skill in registered]
        return {"skills": found, "count": len(found)}

    @tool
    async def plugin_tool_call(name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Call a plugin tool by name, passing ``arguments`` as keyword arguments, and return its JSON result.

        The tool is looked up in the registry on every call (see ``plugin_tools``), so tools of
        a plugin loaded after this server started are callable without a restart: dispatch is
        dynamic even though the MCP tool list is static. Arguments are validated against the
        tool's signature; an unknown name fails with the list of available names. An object
        result is returned as-is, any other JSON value under ``result``.
        """
        from ..core.plugin_runtime import call_plugin_tool, shared_registry

        result = await asyncio.to_thread(call_plugin_tool, shared_registry(), name, arguments)
        value = _jsonable(result)
        return value if isinstance(value, dict) else {"result": value}

    @tool
    async def actions_list(effect: str | None = None) -> dict[str, Any]:
        """List the actions this server can run: name, summary, effects and input schema.

        Built-ins are safe read-only actions (``list-pipelines``, ``list-projects``); actions
        registered in this process at runtime appear too. Pass ``effect`` to keep only actions
        that have it (read, write, spend or send).
        """
        _register_builtin_actions(svc)
        if effect is not None and effect not in EFFECTS:
            raise ToolError(f"unknown effect {effect!r}; expected one of: {', '.join(sorted(EFFECTS))}")
        descriptors = [
            {
                "name": descriptor.name,
                "summary": descriptor.summary,
                "effects": sorted(descriptor.effects),
                "input_schema": descriptor.input_schema,
            }
            for descriptor in _ACTION_REGISTRY.list(effect)
        ]
        return {"actions": descriptors, "count": len(descriptors)}

    @tool
    async def actions_invoke(name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Run one action from ``actions_list`` with ``arguments`` and return its result.

        Arguments are validated against the action's input schema first; a spend or send action
        also needs ``confirmed=True`` in ``arguments``. An object result is returned as-is, any
        other JSON value under ``result``.
        """
        _register_builtin_actions(svc)
        try:
            result = _ACTION_REGISTRY.invoke(name, dict(arguments or {}))
        except (KeyError, ValueError, PermissionError) as exc:
            raise ToolError(str(exc.args[0] if exc.args else exc)) from None
        value = _jsonable(result)
        return value if isinstance(value, dict) else {"result": value}

    @tool
    async def editor_commands(query: str = "") -> dict[str, Any]:
        """List or search the editor command palette registry."""
        from ..core.editor_commands import COMMANDS, search, to_dict

        hits = await asyncio.to_thread(search, query) if query else COMMANDS
        return _jsonable({"commands": [to_dict(c) for c in hits]})  # type: ignore[no-any-return]

    @tool
    async def editor_command_search(query: str) -> dict[str, Any]:
        """Search the editor command palette by id, label or category (case-insensitive)."""
        from ..core.editor_commands import search, to_dict

        hits = await asyncio.to_thread(search, query)
        return _jsonable({"commands": [to_dict(c) for c in hits]})  # type: ignore[no-any-return]

    @tool
    async def interchange_edl(timeline: dict[str, Any], title: str = "vicp", reel: str = "AX") -> dict[str, Any]:
        """Export a timeline as a CMX3600 EDL (Final Cut / Premiere / Resolve compatible)."""
        from ..core.interchange import to_edl, validate_export
        from ..core.schemas import Timeline

        text = await asyncio.to_thread(lambda: to_edl(Timeline.model_validate(timeline), title=title, reel=reel))
        return _jsonable({"edl": text, "errors": validate_export(text)})  # type: ignore[no-any-return]

    @tool
    async def interchange_fcpxml(timeline: dict[str, Any], project_name: str = "vicp") -> dict[str, Any]:
        """Export a timeline as FCPXML 1.10 for Final Cut Pro."""
        from ..core.interchange import to_fcpxml, validate_export
        from ..core.schemas import Timeline

        text = await asyncio.to_thread(lambda: to_fcpxml(Timeline.model_validate(timeline), project_name=project_name))
        return _jsonable({"fcpxml": text, "errors": validate_export(text)})  # type: ignore[no-any-return]

    @tool
    async def waveform_peaks(samples: list[float], buckets: int = 100) -> dict[str, Any]:
        """Compute waveform min/max peaks (and an SVG) for the editor timeline."""
        from ..core.waveform import from_samples, to_dict, to_svg

        peaks = await asyncio.to_thread(from_samples, samples, buckets)
        return _jsonable({"peaks": to_dict(peaks), "svg": to_svg(peaks)})  # type: ignore[no-any-return]

    @tool
    async def keyframes_evaluate(
        keyframes: list[dict[str, Any]],
        property_name: str = "x",
        t: float = 0.0,
        duration_s: float | None = None,
        fps: int = 30,
    ) -> dict[str, Any]:
        """Interpolate a keyframe track at time t (optionally sampling every frame)."""
        from ..core.keyframes import Keyframe, animate, interpolate, track, validate

        kfs = [
            Keyframe(t=float(k.get("t", 0.0)), value=float(k.get("value", 0.0)), easing=str(k.get("easing", "linear")))
            for k in keyframes
        ]
        tr = await asyncio.to_thread(track, property_name, kfs)
        result: dict[str, Any] = {"value": interpolate(tr, t), "errors": validate(tr)}
        if duration_s is not None:
            result["frames"] = animate(tr, duration_s, fps)
        return _jsonable(result)  # type: ignore[no-any-return]

    @tool
    async def autosave_snapshot(payload: dict[str, Any], label: str = "", keep: int = 10) -> dict[str, Any]:
        """Save a rotating autosave snapshot of editor state and report the latest one."""
        from pathlib import Path

        from ..core.autosave import Autosaver

        saver = Autosaver(Path("/tmp/vicp-autosave"), keep=keep)  # noqa: S108
        snap = await asyncio.to_thread(saver.save, payload, label)
        return _jsonable({"path": snap.path, "size_bytes": snap.size_bytes, "count": len(saver.list())})  # type: ignore[no-any-return]

    @tool
    async def stage_skill_parse(text: str) -> dict[str, Any]:
        """Parse a Markdown stage skill into its stage id, title, instructions, tools and success criteria."""
        from ..core.stage_skills import parse_skill, validate_skill

        skill = await asyncio.to_thread(parse_skill, text)
        return _jsonable(  # type: ignore[no-any-return]
            {
                "stage": skill.stage,
                "title": skill.title,
                "instructions": skill.instructions,
                "tools": skill.tools,
                "success_criteria": skill.success_criteria,
                "errors": validate_skill(skill),
            }
        )

    @tool
    async def backlot_state(project: str, stages: list[dict[str, Any]]) -> dict[str, Any]:
        """Derive a backlot board state (stage statuses, total cost and duration) from stage entries."""
        from ..core.backlot_board import derive_state, to_dict

        state = await asyncio.to_thread(derive_state, project, stages)
        return _jsonable(to_dict(state))  # type: ignore[no-any-return]

    @tool
    async def checkpoint_status(stage: str, path: str = "") -> dict[str, Any]:
        """List a stage's checkpoints from a JSON checkpoint store (a scratch store when path is empty)."""
        from pathlib import Path

        from ..core.checkpoint import CheckpointStore

        store = CheckpointStore(Path(path or "/tmp/vicp-checkpoints"))  # noqa: S108
        items = await asyncio.to_thread(store.list)
        return _jsonable(  # type: ignore[no-any-return]
            {
                "stage": stage,
                "found": any(cp.stage == stage for cp in items),
                "checkpoints": [
                    {
                        "stage": cp.stage,
                        "status": cp.status.value,
                        "approved": cp.approved,
                        "data": cp.data,
                        "updated_at": cp.updated_at,
                    }
                    for cp in items
                ],
            }
        )

    @tool
    async def creative_gate_hold(name: str, reason: str) -> dict[str, Any]:
        """Hold a creative gate waiting for a chat reply and return its state."""
        from ..core.creative_gates import CreativeGate, hold, to_dict

        gate = await asyncio.to_thread(hold, CreativeGate(name=name, waiting=False, reason="", answer=None), reason)
        return _jsonable(to_dict(gate))  # type: ignore[no-any-return]

    @tool
    async def replay_build(project: str, events: list[dict[str, Any]]) -> dict[str, Any]:
        """Build a scrubbable replay timeline (time-sorted frames) from production events."""
        from ..core.replay_run import build_replay, to_dict

        run = await asyncio.to_thread(build_replay, project, events)
        return _jsonable(  # type: ignore[no-any-return]
            {
                **to_dict(run),
                "count": len(run.frames),
                "start_s": run.frames[0].timestamp_s if run.frames else 0.0,
                "end_s": run.frames[-1].timestamp_s if run.frames else 0.0,
            }
        )

    @tool
    async def library_scan(root: str) -> dict[str, Any]:
        """Scan a library root for productions and list them most recently updated first."""
        from ..core.library_view import scan_library, sort_by_recent, to_dict

        entries = await asyncio.to_thread(scan_library, root)
        recent = await asyncio.to_thread(sort_by_recent, entries)
        return _jsonable({"count": len(recent), "entries": to_dict(recent)})  # type: ignore[no-any-return]

    @tool
    async def character_design(
        character_id: str,
        name: str,
        palette: list[str] | None = None,
        style: str = "",
        silhouette: str = "",
        proportions: dict[str, float] | None = None,
        notes: str = "",
    ) -> dict[str, Any]:
        """Build and validate a character design (identity, palette, style, silhouette, proportions)."""
        from ..core.character_design import CharacterDesign, to_dict, validate

        design = CharacterDesign(
            id=character_id,
            name=name,
            palette=palette or [],
            style=style,
            silhouette=silhouette,
            proportions=proportions or {},
            notes=notes,
        )
        errors = await asyncio.to_thread(validate, design)
        return _jsonable({**to_dict(design), "errors": errors})  # type: ignore[no-any-return]

    @tool
    async def rig_plan(
        character_id: str, parts: list[dict[str, Any]], views: list[str] | None = None
    ) -> dict[str, Any]:
        """Build and validate a rig plan (named parts with pivots, parents, constraints; views)."""
        from ..core.rig_plan import from_dict, to_dict, validate

        rig = from_dict({"character_id": character_id, "parts": parts, "views": views or []})
        errors = await asyncio.to_thread(validate, rig)
        return _jsonable({**to_dict(rig), "errors": errors})  # type: ignore[no-any-return]

    @tool
    async def pose_library(character_id: str, poses: list[dict[str, Any]]) -> dict[str, Any]:
        """Build and validate a character pose library (named poses with joint positions)."""
        from ..core.pose_library import from_dict, to_dict, validate

        lib = from_dict({"character_id": character_id, "poses": poses})
        errors = await asyncio.to_thread(validate, lib)
        return _jsonable({**to_dict(lib), "errors": errors})  # type: ignore[no-any-return]

    @tool
    async def action_timeline(character_id: str, poses: list[dict[str, Any]], fps: int = 30) -> dict[str, Any]:
        """Build and validate an action timeline (pose segments with frame ranges) and report its duration."""
        from ..core.action_timeline import from_dict, to_dict, total_duration_f, validate

        timeline = from_dict({"character_id": character_id, "actions": poses, "fps": fps})
        errors = await asyncio.to_thread(validate, timeline)
        result = {**to_dict(timeline), "total_duration_f": total_duration_f(timeline), "errors": errors}
        return _jsonable(result)  # type: ignore[no-any-return]

    @tool
    async def duration_resolve(
        kind: str = "seconds",
        value: float = 0.0,
        fps: float = 30.0,
        audio_s: float | None = None,
        video_s: float | None = None,
        scene_total_s: float | None = None,
    ) -> dict[str, Any]:
        """Resolve a duration kind (seconds/frames/from_audio/from_video/auto) to seconds and frames."""
        from ..core.duration import auto, frames, from_audio, from_video, resolve, to_frames
        from ..core.duration import seconds as seconds_d

        # ``value`` is given in the unit of ``kind``; the constructors store seconds.
        match kind:
            case "frames":
                d = frames(value, fps)
            case "from_audio":
                d = from_audio(value)
            case "from_video":
                d = from_video(value)
            case "auto":
                d = auto()
            case _:
                d = seconds_d(value)
        seconds = await asyncio.to_thread(
            resolve, d, fps=fps, audio_s=audio_s, video_s=video_s, scene_total_s=scene_total_s
        )
        return {"seconds": seconds, "frames": to_frames(d, fps)}

    @tool
    async def frame_protocol_parse(html: str) -> dict[str, Any]:
        """Parse the window.film page protocol out of film.html."""
        from ..core.frame_protocol import parse_page_protocol

        page = await asyncio.to_thread(parse_page_protocol, html)
        return {"width": page.width, "height": page.height, "duration_s": page.duration_s, "ready": page.ready}

    @tool
    async def parity_compound_flatten(
        outer: dict[str, Any], nested: list[dict[str, Any]] | None = None
    ) -> dict[str, Any]:
        """Flatten nested compound timelines into an outer timeline."""
        from ..core.compound import NestedLayer, flatten
        from ..core.schemas import Timeline

        outer_tl = Timeline.model_validate(outer)
        layers = [
            NestedLayer(
                outer_id=str(n.get("outer_id", "n")),
                inner_timeline=Timeline.model_validate(n.get("inner_timeline", {})),
                at_f=int(n.get("at_f", 0)),
                duration_f=n.get("duration_f"),
                speed=float(n.get("speed", 1.0)),
            )
            for n in (nested or [])
        ]
        flat = await asyncio.to_thread(flatten, outer_tl, layers)
        return _jsonable({"timeline": flat.model_dump()})  # type: ignore[no-any-return]

    @tool
    async def parity_css_placement(
        x: float = 0.0,
        y: float = 0.0,
        w: float = 1.0,
        h: float = 1.0,
        frame_w: int = 1920,
        frame_h: int = 1080,
        rotate: float = 0.0,
        z: float = 0.0,
        rx: float = 0.0,
        ry: float = 0.0,
        opacity: float = 1.0,
    ) -> dict[str, Any]:
        """Map normalised clip placement to a CSS style string with 3D transform."""
        from ..core.css_transform import placement, to_style, validate

        p = placement(x, y, w, h, frame_w=frame_w, frame_h=frame_h, rotate=rotate, z=z, rx=rx, ry=ry, opacity=opacity)
        return {"style": to_style(p), "errors": validate(p)}

    @tool
    async def parity_svg_render_cached(nodes: list[dict[str, Any]]) -> dict[str, Any]:
        """Render an SVG node spec twice through the static-subtree LRU cache and report stats."""
        from ..core.svg_scene import RenderStats, SubtreeCache, SvgNode

        def build(spec: dict[str, Any]) -> SvgNode:
            return SvgNode(
                tag=str(spec.get("tag", "g")),
                attrs={str(k): str(v) for k, v in dict(spec.get("attrs", {})).items()},
                text=spec.get("text"),
                children=[build(c) for c in spec.get("children", [])],
            )

        def run() -> dict[str, Any]:
            tree = [build(n) for n in nodes]
            cache = SubtreeCache()
            stats = RenderStats(frames=0, nodes=0, cache_hits=0, cache_misses=0)
            first = "".join(cache.render(n, stats) for n in tree)
            second = "".join(cache.render(n, stats) for n in tree)
            return {"svg": second, "stable": first == second, "stats": stats.__dict__}

        return _jsonable(await asyncio.to_thread(run))  # type: ignore[no-any-return]

    @tool
    async def spectrum_svg(samples: list[float], rate: int = 44100, bands: int = 32) -> dict[str, Any]:
        """Draw the first spectrum frame of a PCM slice as SVG bars (log-spaced bands, normalised per
        frame), with the frame's bars, band centres, RMS and timestamp as data."""
        from ..core.spectrum import SpectrumFrame, frames, to_dict, to_svg

        rendered = await asyncio.to_thread(frames, samples, rate, 30, bands)
        frame = rendered[0] if rendered else SpectrumFrame(bars=[], freqs=[], rms=0.0, timestamp_s=0.0)
        return {"svg": to_svg(frame), "frame": to_dict(frame)}

    @tool
    async def lottie_render(data: dict[str, Any], frame: int = 0) -> dict[str, Any]:
        """Render one frame of a Lottie animation to SVG (shape, solid and null layers; keyframes are
        linear, mattes and effects are not evaluated)."""
        from ..core.lottie import duration_s, parse_lottie, render_frame
        from ..core.svg_scene import render

        def run() -> dict[str, Any]:
            anim = parse_lottie(data)
            return {
                "svg": render(render_frame(anim, frame)),
                "width": anim.width,
                "height": anim.height,
                "fps": anim.fps,
                "duration_s": duration_s(anim),
                "layers": len(anim.layers),
            }

        return await asyncio.to_thread(run)

    @tool
    async def batch_render_execute(jobs: list[dict[str, Any]], workers: int = 1, retries: int = 0) -> dict[str, Any]:
        """Validate and exercise a render batch: plan every job, run it through the worker pool and
        retry policy with a simulated renderer and report results.

        This MCP tool does NOT render media - nothing is written to disk and each simulated job just
        echoes its output path. It is for checking a batch plan (ids, frame ranges, duplicates) and the
        executor's bookkeeping before rendering; real rendering stays local."""
        from ..core.batch_render import RenderJob, execute, plan_batch, summarize

        def simulate(job: RenderJob) -> str:
            return job.output_path

        def run() -> dict[str, Any]:
            plan = plan_batch(jobs)
            results = execute(plan, simulate, workers=workers, retries=retries)
            return {
                "plan": {
                    "jobs": [
                        {
                            "id": job.id,
                            "timeline_path": job.timeline_path,
                            "output_path": job.output_path,
                            "start_f": job.start_f,
                            "end_f": job.end_f,
                            "profile": job.profile,
                        }
                        for job in plan.jobs
                    ],
                    "total_frames": plan.total_frames,
                    "estimated_seconds": plan.estimated_seconds,
                },
                "results": [
                    {
                        "job_id": r.job_id,
                        "ok": r.ok,
                        "output": r.output,
                        "error": r.error,
                        "frames": r.frames,
                        "elapsed_s": r.elapsed_s,
                    }
                    for r in results
                ],
                "summary": summarize(results),
            }

        return await asyncio.to_thread(run)

    @tool
    async def scene_render_info(lengths_s: list[float], overlap_s: float = 0.0, t: float = 0.0) -> dict[str, Any]:
        """Lay scene lengths on a seconds timeline (overlapping adjacent scenes for cross-fades) and
        describe the scene covering time t: name, index, span, local time and progress."""
        from ..core.scene_graph import get_scene_info, plan_scenes, to_dict, validate

        def run() -> dict[str, Any]:
            plan = plan_scenes(lengths_s, overlap_s=overlap_s)
            return {"scene": get_scene_info(plan, t), **to_dict(plan), "errors": validate(plan)}

        return await asyncio.to_thread(run)

    @tool
    async def audio_dsp_shelf(gain_db: float, hz: float = 1000.0) -> dict[str, Any]:
        """Filter a short generated sine at hz through the shelf EQ (low shelf cornered at hz, with
        gain_db) and report level statistics - peaks, RMS and the RMS change - instead of samples."""
        import numpy as np

        from ..core.audio_dsp import shelf_eq

        rate = 48000
        duration_s = 0.5

        def run() -> dict[str, Any]:
            times = np.arange(round(duration_s * rate)) / rate
            sine = 0.5 * np.sin(2 * np.pi * hz * times)
            filtered = shelf_eq(sine, rate, low_gain_db=gain_db, low_hz=hz)
            in_rms = float(np.sqrt(np.mean(sine**2)))
            out_rms = float(np.sqrt(np.mean(filtered**2)))
            return {
                "rate": rate,
                "duration_s": duration_s,
                "hz": hz,
                "gain_db": gain_db,
                "samples": int(sine.size),
                "in_peak": float(np.max(np.abs(sine))),
                "out_peak": float(np.max(np.abs(filtered))),
                "in_rms": in_rms,
                "out_rms": out_rms,
                "rms_delta_db": 20.0 * float(np.log10(max(out_rms, 1e-12) / max(in_rms, 1e-12))),
            }

        return await asyncio.to_thread(run)

    @tool
    async def provider_request(
        provider: str, capability: str, payload: dict[str, Any], api_key: str | None = None
    ) -> dict[str, Any]:
        """Build a provider request for one provider/capability pair: payload copy and auth header
        names. The key goes into the header only - it is never returned."""
        from ..core.provider_client import build_request

        req = await asyncio.to_thread(build_request, provider, capability, payload, api_key=api_key)
        return {
            "provider": req.provider,
            "capability": req.capability,
            "payload": req.payload,
            "headers": dict.fromkeys(req.headers, "<redacted>"),
        }

    @tool
    async def image_generate(
        prompt: Annotated[str, Field(min_length=1, max_length=4000)],
        provider: Annotated[
            str | None, Field(description="Cloud provider to generate with (the best available is routed when omitted)")
        ] = None,
        confirmed: Annotated[bool, Field(description="The person agreed to the cost of this call")] = False,
    ) -> dict[str, Any]:
        """Generate one image through the provider catalog from a text prompt.

        The result is the GenerationResult - provider, ok, asset_url, meta, dry_run and error. With no key
        configured for the routed provider nothing is sent: a dry run describes the request (method, URL,
        payload) instead, so there is never a placeholder image."""
        _confirmed("image_generate", IMAGE_CALL_USD, confirmed)
        from ..core.provider_engine import generate

        result = await asyncio.to_thread(generate, "image_gen", {"prompt": prompt}, user_pref=provider)
        return _jsonable(asdict(result))  # type: ignore[no-any-return]

    @tool
    async def video_generate(
        prompt: Annotated[str, Field(min_length=1, max_length=4000)],
        provider: Annotated[
            str | None, Field(description="Cloud provider to generate with (the best available is routed when omitted)")
        ] = None,
        confirmed: Annotated[bool, Field(description="The person agreed to the cost of this call")] = False,
    ) -> dict[str, Any]:
        """Generate one video through the provider catalog from a text prompt.

        The result is the GenerationResult - provider, ok, asset_url, meta, dry_run and error. With no key
        configured for the routed provider nothing is sent: a dry run describes the request (method, URL,
        payload) instead, so there is never a placeholder video."""
        _confirmed("video_generate", VIDEO_CALL_USD, confirmed)
        from ..core.provider_engine import generate

        result = await asyncio.to_thread(generate, "video_gen", {"prompt": prompt}, user_pref=provider)
        return _jsonable(asdict(result))  # type: ignore[no-any-return]

    @tool
    async def music_generate(
        prompt: Annotated[str, Field(min_length=1, max_length=4000)],
        provider: Annotated[
            str | None, Field(description="Cloud provider to generate with (the best available is routed when omitted)")
        ] = None,
        confirmed: Annotated[bool, Field(description="The person agreed to the cost of this call")] = False,
    ) -> dict[str, Any]:
        """Generate one music track through the provider catalog from a text prompt.

        The result is the GenerationResult - provider, ok, audio_url, meta, dry_run and error. With no key
        configured for the routed provider nothing is sent: a dry run describes the request (method, URL,
        payload) instead, so there is never a placeholder track."""
        _confirmed("music_generate", MUSIC_CALL_USD, confirmed)
        from ..core.provider_engine import generate

        result = await asyncio.to_thread(generate, "music", {"prompt": prompt}, user_pref=provider)
        return _jsonable(asdict(result))  # type: ignore[no-any-return]

    @tool
    async def provider_engine_status() -> dict[str, Any]:
        """What can generate right now: providers with a key configured (names only, never the keys) and
        the keyless local engines available on this device."""
        from ..core.provider_engine import engine_status

        return _jsonable(await asyncio.to_thread(engine_status))  # type: ignore[no-any-return]

    @tool
    async def determinism_compare(hashes_a: list[str], hashes_b: list[str]) -> dict[str, Any]:
        """Compare two runs by frame digest, index by index, without decoding any files.

        ``compare_runs`` digests image files first; here each list is already one run's frame hashes
        in frame order (e.g. the sha256 values from digest_frames), so the same report is computed
        directly: pairs are compared by index and indices present in only one run are missing."""
        from ..core.determinism import DeterminismReport, to_dict

        def run() -> dict[str, Any]:
            pairs = list(zip(hashes_a, hashes_b, strict=False))
            mismatches = [(index, first, second) for index, (first, second) in enumerate(pairs) if first != second]
            missing = list(range(len(pairs), max(len(hashes_a), len(hashes_b))))
            report = DeterminismReport(
                ok=not mismatches and not missing, checked=len(pairs), mismatches=mismatches, missing=missing
            )
            return to_dict(report)

        return await asyncio.to_thread(run)

    @tool
    async def film_import(html: str, fps: int = 30) -> dict[str, Any]:
        """Import a film.html into a Timeline and summarise it: layer count, frame size, duration and
        the import errors worth fixing."""
        from ..core.film_html import film_to_timeline as import_film
        from ..core.film_html import validate_timeline_import

        def run() -> dict[str, Any]:
            tl = import_film(html, fps=fps)
            return {
                "layers": len(tl.layers),
                "duration_f": tl.duration_f,
                "width": tl.width,
                "height": tl.height,
                "errors": validate_timeline_import(tl),
            }

        return await asyncio.to_thread(run)

    # ---------------------------------------------------------------------------------------------- local engines
    @tool
    async def screen_record(
        out: str,
        method: str = "ffmpeg_x11grab",
        duration_s: Annotated[float, Field(gt=0, le=600)] = 5.0,
        confirmed: Annotated[bool, Field(description="The person agreed to start a real screen capture")] = False,
    ) -> dict[str, Any]:
        """Record the screen (or a region of it) for duration_s seconds into out.

        The capture plan is validated and checked against this host first; a capture is a real
        side effect, so without confirmed=True nothing starts. The ffmpeg run is bounded by
        duration_s + 30 s and its result {ok, out, duration_s, error} is returned as-is.
        """
        from ..core.screen_recorder import plan as capture_plan
        from ..core.screen_recorder import record, record_available

        capture = await asyncio.to_thread(capture_plan, method)
        ok, reason = await asyncio.to_thread(record_available, capture)
        if not ok:
            return {"ok": False, "out": out, "duration_s": duration_s, "error": reason}
        if not confirmed:
            raise RuntimeError(
                f"screen_record starts a real {method} capture: ask the person first, "
                "then call it again with confirmed=True"
            )
        return await asyncio.to_thread(
            record, capture, out, duration_s, timeout_s=duration_s + 30.0, ffmpeg=svc.settings.ffmpeg
        )

    @tool
    async def lipsync_render(
        portrait: str,
        audio: str,
        out_dir: str,
        fps: Annotated[int, Field(ge=1, le=120)] = 30,
    ) -> dict[str, Any]:
        """Animate a still portrait's mouth over the audio envelope and save the PNG sequence.

        Decodes the audio with ffmpeg (bounded), derives one mouth state per frame, renders
        frame_00000.png... into out_dir and returns {frames, output, ffmpeg_args} - the last
        being the command that muxes the frames back with the audio. When the portrait or the
        audio file is missing it returns a dry-run plan instead: nothing is decoded, rendered
        or faked.
        """
        from pathlib import Path

        from ..core.avatar import LipSyncPlan
        from ..core.lipsync_render import ffmpeg_args, mouth_states, render
        from ..core.media.ffmpeg import SR, decode_audio

        missing = [label for label, path in (("portrait", portrait), ("audio", audio)) if not Path(path).is_file()]
        if missing:
            return {
                "dry_run": True,
                "reason": f"missing {', '.join(missing)}: nothing was decoded or rendered",
                "plan": {"portrait": portrait, "audio": audio, "out_dir": out_dir, "fps": fps},
            }
        samples = await asyncio.wait_for(
            asyncio.to_thread(decode_audio, svc.settings.ffmpeg, Path(audio), sr=SR),
            timeout=DECODE_TIMEOUT_S,
        )
        states = await asyncio.to_thread(mouth_states, samples, SR, fps)
        if not states:
            raise RuntimeError(f"no audio samples decoded from {audio}")
        lip = LipSyncPlan(
            avatar_id=Path(portrait).stem or "portrait", audio_asset=Path(audio).name, start_f=0, end_f=len(states)
        )
        rendered = await asyncio.to_thread(render, lip, portrait, samples, SR, out_dir, fps=fps)
        return {
            "frames": rendered.frames,
            "output": rendered.output,
            "ffmpeg_args": ffmpeg_args(rendered, audio, str(Path(out_dir) / "lipsync.mp4")),
        }

    @tool
    async def local_video_generate(
        prompt: str,
        out_dir: str,
        model: str = "ltx-video",
        confirmed: Annotated[bool, Field(description="The person agreed to run local generation")] = False,
    ) -> dict[str, Any]:
        """Plan a local text-to-video run (ltx-video, cogvideo, wan, hunyuan-video) and report whether it can run.

        This server never builds a diffusion pipeline, so it always returns the dry-run dict:
        the validated plan, the availability probe and its install hint. Nothing runs, no
        weights are downloaded and no frames are written - even with confirmed=True and
        torch+diffusers installed. A real run needs a caller-built pipeline in-process.
        """
        from ..core.local_video_gen import available, generate
        from ..core.local_video_gen import plan as plan_local

        request = await asyncio.to_thread(plan_local, prompt, model=model)
        ok, hint = await asyncio.to_thread(available)
        result = await asyncio.to_thread(generate, request, out_dir)
        return {
            **result,
            "available": ok,
            "hint": hint,
            "confirmed": confirmed,
            "note": (
                "always a dry run from the MCP server: it never builds a diffusion pipeline, so nothing runs, "
                "no weights are downloaded and no frames are written"
            ),
        }

    # ---------------------------------------------------------------------------------------------- server
    @tool
    async def server_status() -> dict[str, Any]:
        """Health, hardware, the chosen encoder, engine availability, queue lengths and loaded models."""
        return _jsonable(await asyncio.to_thread(svc.health))  # type: ignore[no-any-return]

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
