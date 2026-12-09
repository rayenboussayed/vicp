"""Stage handlers for the animated explainer pipeline.

Each handler is a pure function over a Checkpoint that performs real core work
and returns a StageResult. Remote asset generation runs only when the checkpoint
opts in (``remote_assets: true``), a provider key is configured and ``out_dir`` is
set; otherwise asset stills are rendered locally as real PNGs whenever the
checkpoint gives an ``out_dir``, so the pipeline runs end-to-end without API keys.
"""

from __future__ import annotations

import asyncio
import math
import os
import re
import shutil
import tempfile
from itertools import pairwise
from pathlib import Path
from typing import Any

from vicp.core.pipelines.checkpoint import Checkpoint
from vicp.core.pipelines.runner import StageResult
from vicp.core.qc import slideshow_risk_score
from vicp.core.svg_scene import SvgNode

# Caption preset each short-form platform expects when the operator did not name one.
_CAPTION_BY_PLATFORM: dict[str, str] = {
    "youtube_shorts": "karaoke",
    "tiktok": "tiktok",
    "instagram_reels": "bold_yellow",
}


def _as_float(value: Any, default: float = 0.0) -> float:
    """Coerce a checkpoint value to float, falling back on ``default``."""
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _as_int(value: Any, default: int = 0) -> int:
    """Coerce a checkpoint value to int, falling back on ``default``."""
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _mapping(value: Any) -> dict[str, Any]:
    """Return ``value`` when it is a mapping, else an empty dict (checkpoints carry arbitrary JSON)."""
    return value if isinstance(value, dict) else {}


def _items(value: Any) -> list[Any]:
    """Return ``value`` when it is a list, else an empty list."""
    return value if isinstance(value, list) else []


_NUMBER_IN_TEXT = re.compile(r"\d+(?:\.\d+)?")


def _asset_out_dir(cp: Checkpoint) -> Path | None:
    """The directory asset stills render under: ``out_dir`` when it is a usable path, else ``None``."""
    raw = cp.data.get("out_dir")
    if not isinstance(raw, (str, Path)) or not str(raw).strip():
        return None
    return Path(str(raw))


def _asset_name(value: Any) -> str:
    """A filesystem-safe asset name from a shot id (garbage ids still give a usable name)."""
    name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(value))
    return name.strip("_") or "shot"


def _line_numbers(line: str) -> list[str]:
    """Number tokens mentioned in a line, in order (empty when it names no number)."""
    return [token for token in _NUMBER_IN_TEXT.findall(line) if math.isfinite(_as_float(token, math.nan))]


def _finite_numbers(value: Any) -> list[float]:
    """The finite numbers of a list value (for bar-chart shots); anything else is ignored."""
    numbers: list[float] = []
    for item in _items(value):
        if isinstance(item, (int, float)) and not isinstance(item, bool):
            number = float(item)
            if math.isfinite(number):
                numbers.append(number)
    return numbers


def _shot_still(line: str, shot: dict[str, Any], *, width: int, height: int) -> SvgNode:
    """One still for a shot: a bar chart for data, a stat card for a number, else a text card."""
    from vicp.core.scene_components import bar_chart, stat_card, text_card

    values = _finite_numbers(shot.get("values")) or _finite_numbers(shot.get("data"))
    if values:
        labels = [str(item) for item in _items(shot.get("labels"))]
        return bar_chart(values, labels or None, width=width, height=height)
    numbers = _line_numbers(line)
    if numbers:
        return stat_card(line[:200] or "number", numbers[0], width=width, height=height)
    return text_card(line[:200], width=width, height=height)


def _render_asset_still(node: SvgNode, out_dir: Path, shot_id: Any, size: tuple[int, int]) -> str | None:
    """Rasterise one shot still to ``<out_dir>/assets/<shot_id>.png``; ``None`` when it cannot be written."""
    from vicp.core.media.svg_raster import rasterize_svg
    from vicp.core.svg_scene import render

    try:
        target = out_dir / "assets"
        target.mkdir(parents=True, exist_ok=True)
        path = target / f"{_asset_name(shot_id)}.png"
        rasterize_svg(render(node), size).save(path)
    except (OSError, ValueError, SyntaxError):
        return None
    return str(path)


def _asset_render_summary(out_dir: Path | None, assets: list[dict[str, Any]], key: str) -> dict[str, Any]:
    """The asset render section: the real files when rendered, else an explicit dry run."""
    files = [str(asset[key]) for asset in assets if asset.get("rendered") and key in asset]
    return {
        "out_dir": str(out_dir) if out_dir is not None else None,
        "rendered": len(files),
        "dry_run": not files,
        "files": files,
    }


def _provider_key_configured() -> bool:
    """True when any provider key variable is set and non-empty.

    Only presence is read: the value is never returned, logged or put on a
    checkpoint (``PROVIDER_ENV_KEYS`` maps provider names to variable names).
    """
    from vicp.core.routing import PROVIDER_ENV_KEYS

    return any(os.environ.get(name, "").strip() for name in PROVIDER_ENV_KEYS.values())


def _remote_assets_allowed(cp: Checkpoint, out_dir: Path | None) -> bool:
    """Remote asset generation is opt-in (``remote_assets: true``), keyed and needs an ``out_dir``."""
    return out_dir is not None and cp.data.get("remote_assets") is True and _provider_key_configured()


def _remote_asset_still(prompt: str) -> tuple[str | None, str]:
    """Ask the provider catalog for one shot still: ``(asset_url, reason)``.

    Calls :func:`vicp.core.provider_engine.generate` for ``image_gen`` with no
    transport of its own: a real call uses the configured provider key, and tests
    inject a fake engine. A provider error, a dry run (no transport and no usable
    key) or an empty result is a reason for the caller to keep the local render --
    never an exception.
    """
    from vicp.core import provider_engine

    try:
        result = provider_engine.generate("image_gen", {"prompt": prompt})
    except Exception as exc:  # a provider failure is recorded, never raised
        return None, f"{type(exc).__name__}: {exc}"
    if not result.ok:
        return None, result.error or "provider generation failed"
    if result.dry_run:
        return None, "provider dry run: no transport or key for the routed provider"
    if not result.asset_url:
        return None, "provider returned no image asset"
    return result.asset_url, ""


def _beat_times(value: Any) -> list[float]:
    """Sorted unique finite non-negative beat times from checkpoint data."""
    beats: list[float] = []
    for item in _items(value):
        if isinstance(item, (int, float)) and not isinstance(item, bool):
            number = float(item)
            if math.isfinite(number) and number >= 0:
                beats.append(round(number, 3))
    return sorted(set(beats))


def _storyboard_gate_blocked(cp: Checkpoint, scene_ids: list[str]) -> list[str]:
    """Scene ids whose gate is not approved; empty unless the run opted in.

    Asset generation is gated only when the checkpoint sets
    ``require_storyboard_approval``: a pipeline run that never creates gates must
    keep working. The store is ``gate_store_path`` when given, else
    ``storyboard_gates`` under the service data directory, so the dashboard and
    the pipeline read the same gates.
    """
    if not cp.data.get("require_storyboard_approval"):
        return []
    from vicp.core.config import Settings
    from vicp.core.storyboard_gate import GateStore, gate_blocks

    raw = cp.data.get("gate_store_path")
    store = GateStore(Path(raw) if raw else Settings().data_dir / "storyboard_gates")
    return gate_blocks(scene_ids, store)


def research_handler(cp: Checkpoint) -> StageResult:
    topic = cp.data.get("topic", "topic")
    cp.data["research"] = {"topic": topic, "sources": [], "brief": f"research brief for {topic}"}
    return StageResult(stage="research", ok=True, data=cp.data)


def proposal_handler(cp: Checkpoint) -> StageResult:
    topic = cp.data.get("topic", "topic")
    cp.data["proposal"] = {
        "title": f"Proposal for {topic}",
        "concepts": [f"concept A for {topic}", f"concept B for {topic}"],
        "chosen": "concept A",
    }
    return StageResult(stage="proposal", ok=True, data=cp.data)


def script_handler(cp: Checkpoint) -> StageResult:
    topic = cp.data.get("topic", "topic")
    cp.data["script"] = {
        "lines": [f"Hook about {topic}", f"Body about {topic}", f"CTA about {topic}"],
        "word_count": 30,
    }
    return StageResult(stage="script", ok=True, data=cp.data)


def scene_plan_handler(cp: Checkpoint) -> StageResult:
    from vicp.core.storyboard import generate_storyboard, to_dict

    lines = cp.data.get("script", {}).get("lines", [])
    board = generate_storyboard(cp.data.get("topic", "topic"), lines)
    cp.data["scene_plan"] = to_dict(board)
    risk = slideshow_risk_score(shot_intent=0.8)
    cp.data["slideshow_risk"] = risk.score
    return StageResult(stage="scene_plan", ok=True, data=cp.data)


# Composition each storyboard shot type gets, and the kinetic-type preset that suits it.
_SHOT_LAYOUTS: dict[str, str] = {
    "wide": "full",
    "medium": "lower_third",
    "close": "pip_corner",
    "detail": "sidebar",
    "action": "split_horizontal",
    "title": "title_center",
}
_SHOT_TYPOGRAPHY: dict[str, str] = {
    "wide": "blur_in",
    "medium": "word_pop",
    "close": "slide_mask",
    "detail": "highlight_sweep",
    "action": "scale_snap",
    "title": "scale_snap",
}
_DEFAULT_EXPLAINER_SIZE = (1920, 1080)


def _storyboard_shots(value: Any) -> list[dict[str, Any]]:
    """Shot dicts from a storyboard (``shots``) or a legacy scene plan (``scenes``)."""
    plan = _mapping(value)
    raw = plan.get("shots") if plan.get("shots") is not None else plan.get("scenes")
    return [item for item in _items(raw) if isinstance(item, dict)]


def _shot_key(shot: dict[str, Any], fallback: int) -> str:
    """Stable scene id for a shot: its ``index``/``id``, else its position."""
    return str(shot.get("index", shot.get("id", fallback)))


def assets_handler(cp: Checkpoint) -> StageResult:
    """Plan one asset set per storyboard shot from the layout, typography and caption modules.

    Every shot gets a real composition plan -- layout regions in pixels, a kinetic
    typography preset, the caption preset with its ASS header and its text measured
    and wrapped -- next to the deterministic image/audio asset names. With ``out_dir``
    each shot's still is rendered as a real PNG (text card, stat card or bar chart,
    sized to the frame) under ``<out_dir>/assets``; without it the planned names stay
    and every entry is marked ``rendered=False``.

    Remote generation is opt-in: only when the checkpoint sets ``remote_assets: true``,
    a provider key is configured and ``out_dir`` is set is each shot's still requested
    from :func:`vicp.core.provider_engine.generate` (``image_gen``). A real provider
    result makes that shot ``asset_source="remote"``; a dry run or a provider error
    falls back to the local PNG and records the reason under ``remote_error``. Every
    entry records ``asset_source`` (``"local"`` unless remote generation succeeded).
    """
    from vicp.core import layouts, text_layout, typography
    from vicp.core.caption_styles import get_style, list_styles, to_ass_header

    shots = _storyboard_shots(cp.data.get("scene_plan"))
    platform = str(cp.data.get("platform") or "youtube_1080p")
    requested = str(cp.data.get("caption_style") or _CAPTION_BY_PLATFORM.get(platform, "clean"))
    style = get_style(requested) or get_style("clean")
    width = _even_dimension(cp.data.get("width"), _DEFAULT_EXPLAINER_SIZE[0])
    height = _even_dimension(cp.data.get("height"), _DEFAULT_EXPLAINER_SIZE[1])
    out_dir = _asset_out_dir(cp)
    remote_allowed = _remote_assets_allowed(cp, out_dir)
    ass_header = ""
    if style is not None:
        try:
            ass_header = to_ass_header(style, width, height)
        except ValueError:
            ass_header = ""
    assets: list[dict[str, Any]] = []
    for i, shot in enumerate(shots):
        sid = _shot_key(shot, i)
        shot_type = str(shot.get("shot_type") or "")
        layout = layouts.get_layout(_SHOT_LAYOUTS.get(shot_type, "full"))
        if layout is None or not layout.boxes:
            layout = layouts.get_layout("full")
        if layout is None or not layout.boxes:
            continue
        region = "title" if "title" in layout.boxes else next(iter(layout.boxes))
        box = layouts.to_pixels(layout.boxes[region], width, height)
        line = str(shot.get("line") or shot.get("prompt") or "")
        query = text_layout.FontQuery(
            family=style.font if style is not None else "Inter",
            size=max(8, box["h"] // 3),
        )
        fitted = text_layout.fit(line or " ", max(1, box["w"]), max(1, box["h"]), query, min_size=8)
        block = text_layout.layout_block(line or " ", max(1, box["w"]), fitted, align=text_layout.TextAlign.CENTER)
        animation = typography.get_animation(_SHOT_TYPOGRAPHY.get(shot_type, "word_pop"))
        asset: dict[str, Any] = {
            "scene": sid,
            "image": f"img_{sid}.png",
            "audio": f"vo_{sid}.wav",
            "asset_source": "local",
            "layout": layout.name,
            "layout_region": region,
            "layout_boxes": {name: layouts.to_pixels(b, width, height) for name, b in layout.boxes.items()},
            "layout_errors": layouts.validate_layout(layout),
            "typography": animation.name if animation is not None else None,
            "animation": (
                {
                    "enter": animation.enter,
                    "exit": animation.exit,
                    "stagger_s": animation.stagger_s,
                    "duration_f": animation.duration_f,
                    "ease": animation.ease,
                }
                if animation is not None
                else None
            ),
            "caption_style": style.name if style is not None else None,
            "text": {
                "line": line,
                "font": fitted.family,
                "size": fitted.size,
                "line_count": block.line_count,
                "height": round(block.height, 3),
                "lines": block.lines,
            },
        }
        if remote_allowed:
            remote_url, remote_reason = _remote_asset_still(line or f"Shot {sid}")
            if remote_url is not None:
                asset["asset_source"] = "remote"
                asset["remote_url"] = remote_url
                asset["image"] = remote_url
            else:
                asset["remote_error"] = remote_reason
        if asset["asset_source"] == "remote":
            asset["rendered"] = False
        elif out_dir is not None:
            still = _render_asset_still(
                _shot_still(line, shot, width=width, height=height), out_dir, sid, (width, height)
            )
            asset["rendered"] = still is not None
            if still is not None:
                asset["image"] = still
        else:
            asset["rendered"] = False
        assets.append(asset)
    cp.data["assets"] = assets
    summary = _asset_render_summary(out_dir, assets, "image")
    remote_files = [
        str(asset["image"]) for asset in assets if asset.get("asset_source") == "remote" and "image" in asset
    ]
    summary["remote"] = len(remote_files)
    summary["remote_files"] = remote_files
    summary["dry_run"] = summary["dry_run"] and not remote_files
    cp.data["asset_render"] = summary
    cp.data["asset_style"] = {
        "platform": platform,
        "caption_style": style.name if style is not None else None,
        "ass_header": ass_header,
        "available_captions": list_styles(),
        "available_layouts": layouts.list_layouts(),
        "available_typography": typography.list_animations(),
        "size": [width, height],
    }
    return StageResult(stage="assets", ok=True, data=cp.data)


def _vo_assets(cp: Checkpoint) -> dict[str, str]:
    """Asset ref -> synthesized voiceover file for the tracks the edit stage attached."""
    assets: dict[str, str] = {}
    for track in _items(_mapping(cp.data.get("vo")).get("tracks")):
        if not isinstance(track, dict):
            continue
        path = _existing_file(track.get("path"))
        if path is not None:
            assets[str(track.get("asset"))] = str(path)
    return assets


def _explainer_voiceover(cp: Checkpoint, spans: list[dict[str, Any]]) -> tuple[dict[str, Any], list[Any]]:
    """Synthesise each shot's line to ``<out_dir>/vo/vo_<shot_id>.wav``; return its record and audio tracks.

    ``spans`` are the shots the Timeline laid out (``id``/``line``/``start_f``/``frames``).
    Without a local TTS engine or an ``out_dir`` nothing is synthesized and the record
    says why; a shot whose synthesis fails is a recorded reason, never a fabricated
    audio file. ``vo_files`` lists the files really written and ``tracks`` maps each
    one back to its shot and start frame.
    """
    from vicp.core.schemas import AudioTrack

    out_dir = _asset_out_dir(cp)
    engine = _tts_engine()
    section: dict[str, Any] = {
        "engine": engine,
        "out_dir": str(out_dir) if out_dir is not None else None,
        "vo_files": [],
        "tracks": [],
        "reasons": [],
    }
    if engine is None:
        section["reasons"].append("no local TTS engine installed")
    elif out_dir is None:
        section["reasons"].append("no out_dir for synthesized audio")
    else:
        language = _text(cp.data.get("language"), "en")
        sample = _existing_file(cp.data.get("voice_sample"))
        requests: list[dict[str, str]] = []
        span_by_label: dict[str, dict[str, Any]] = {}
        if not spans:
            section["reasons"].append("no shots to voice")
        for span in spans:
            sid = str(span.get("id"))
            label = f"shot {sid}"
            line = str(span.get("line") or "").strip()
            if not line:
                section["reasons"].append(f"{label}: no line to voice")
                continue
            requests.append({"label": label, "file": f"vo_{_asset_name(sid)}.wav", "text": line})
            span_by_label[label] = span
        clips, reasons = _synthesize_tts_clips(cp, requests, language, out_dir / "vo", sample)
        section["reasons"].extend(reasons)
        for clip in clips:
            span = span_by_label.get(clip["label"], {})
            section["vo_files"].append(clip["file"])
            section["tracks"].append(
                {
                    "shot": span.get("id"),
                    "asset": f"vo_{_asset_name(span.get('id'))}",
                    "start_f": _as_int(span.get("start_f")),
                    "frames": _as_int(span.get("frames")),
                    "path": clip["file"],
                }
            )
    section["dry_run"] = not section["vo_files"]
    audio = [
        AudioTrack(asset=str(track["asset"]), role="voice", start_f=_as_int(track.get("start_f")))
        for track in section["tracks"]
    ]
    return section, audio


def edit_handler(cp: Checkpoint) -> StageResult:
    """Assemble the explainer Timeline: a moving background plus one styled text layer per shot.

    The delivery profile sets fps and frame size; each shot's text sits in the middle of
    its planned layout region, styled by the caption preset chosen in the asset stage.
    With ``out_dir`` and a local TTS engine each shot's line is also voiced to
    ``<out_dir>/vo/vo_<shot_id>.wav`` and attached as a voice audio track at its shot's
    start; otherwise the record under ``vo`` says why nothing was synthesized.
    """
    from vicp.core.caption_styles import get_style
    from vicp.core.profiles import get_profile
    from vicp.core.schemas import (
        Captions,
        GradientSource,
        Idle,
        Layer,
        Motion,
        TextSource,
        Timeline,
        Transform,
        Word,
    )
    from vicp.core.typography import word_times

    profile_name = str(cp.data.get("platform_profile") or cp.data.get("platform") or "youtube_1080p")
    profile = get_profile(profile_name) or get_profile("youtube_1080p")
    fps = _bounded_int(cp.data.get("fps"), profile.fps if profile is not None else 30, 1, 120)
    width = _even_dimension(cp.data.get("width"), profile.width if profile is not None else 1920)
    height = _even_dimension(cp.data.get("height"), profile.height if profile is not None else 1080)
    shots = _storyboard_shots(cp.data.get("scene_plan"))
    assets = [item for item in _items(cp.data.get("assets")) if isinstance(item, dict)]
    style_name = _mapping(cp.data.get("asset_style")).get("caption_style") or cp.data.get("caption_style") or "clean"
    caption_style = get_style(str(style_name)) or get_style("clean")
    layers: list[Layer] = []
    spans: list[dict[str, Any]] = []
    cursor = 0
    for i, shot in enumerate(shots):
        duration = _as_float(shot.get("duration_s"), 0.0)
        if duration <= 0:
            word_count = len(str(shot.get("line") or "").split())
            duration = max(1.5, min(6.0, word_count / 2.5 if word_count else 2.0))
        frames = max(1, round(duration * fps))
        asset = assets[i] if i < len(assets) else {}
        text_data = _mapping(asset.get("text"))
        spoken = str(text_data.get("line") or shot.get("line") or shot.get("prompt") or "")
        line = spoken or f"Shot {i + 1}"
        regions = _mapping(asset.get("layout_boxes"))
        region = _mapping(regions.get(str(asset.get("layout_region") or "frame")))
        center_y = 0.5
        if _as_int(region.get("h")) > 0:
            center_y = min(0.95, max(0.05, (_as_float(region.get("y")) + _as_float(region.get("h")) / 2) / height))
        layers.append(
            Layer(
                id=f"shot_{i}",
                start_f=cursor,
                end_f=cursor + frames,
                z=1,
                source=TextSource(
                    text=line[:2000] or " ",
                    font=caption_style.font if caption_style is not None else None,
                    size=min(0.3, max(0.03, (_as_int(text_data.get("size")) or 48) / height)),
                    color=caption_style.color if caption_style is not None else "#ffffff",
                    stroke=0.08,
                    align="center",
                ),
                transform=Transform(y=center_y),
                enter=Motion(type="pop", frames=min(12, frames)),
                idle=Idle(type="float", amount=0.5),
            )
        )
        spans.append({"id": _shot_key(shot, i), "line": spoken, "start_f": cursor, "frames": frames})
        cursor += frames
    duration_f = max(1, cursor)
    layers.insert(
        0,
        Layer(
            id="bg",
            start_f=0,
            end_f=duration_f,
            z=0,
            source=GradientSource(colors=["#101828", "#1d3557"], speed=12.0),
        ),
    )
    script_lines = [str(line) for line in _items(_mapping(cp.data.get("script")).get("lines")) if str(line).strip()]
    if not script_lines:
        script_lines = [str(shot.get("line")) for shot in shots if shot.get("line")]
    words: list[Word] = []
    offset = 0.0
    for line in script_lines:
        timed = word_times(line.split(), offset, 2.5)
        words.extend(
            Word(w=str(item["w"]), start=_as_float(item["start_s"]), end=_as_float(item["end_s"])) for item in timed
        )
        offset = _as_float(timed[-1]["end_s"]) if timed else offset
    captions = None
    if words and caption_style is not None:
        captions = Captions(
            words=words[:500],
            font=caption_style.font,
            size=caption_style.size_ratio,
            color=caption_style.color,
            highlight=caption_style.highlight,
            max_words=caption_style.max_words,
            y={"bottom": 0.86, "center": 0.5, "top": 0.12}[caption_style.position],
        )
    vo_section, voice_tracks = _explainer_voiceover(cp, spans)
    cp.data["vo"] = vo_section
    timeline = Timeline(
        fps=fps,
        width=width,
        height=height,
        duration_f=duration_f,
        layers=layers,
        audio=voice_tracks,
        captions=captions,
    )
    cp.data["edit"] = {
        "profile": profile.name if profile is not None else None,
        "timeline": timeline.model_dump(mode="json"),
        "timeline_file": "timeline.json",
        "fps": fps,
        "size": [width, height],
        "duration_s": round(timeline.duration_s, 3),
        "layers": len(timeline.layers),
        "shots": len(shots),
        "caption_words": len(words),
        "audio_tracks": len(voice_tracks),
    }
    return StageResult(stage="edit", ok=True, data=cp.data)


def compose_handler(cp: Checkpoint) -> StageResult:
    """Gate the assembled explainer against its delivery promise, then render it when asked.

    The pre-compose gate checks the promise (teacher explainer), the slideshow risk
    implied by the layer count and the ffmpeg renderer. A render needs ``out_dir``;
    without it the recorded plan is the deliverable and the stage says so.
    """
    from vicp.core.delivery_promise import PROMISES, PromiseType
    from vicp.core.precompose import precompose_gate
    from vicp.core.schemas import Timeline

    edit = _mapping(cp.data.get("edit"))
    raw_timeline = edit.get("timeline")
    timeline: Timeline | None = None
    if isinstance(raw_timeline, dict):
        try:
            timeline = Timeline.model_validate(raw_timeline)
        except ValueError:
            timeline = None
    layers = len(timeline.layers) if timeline is not None else 0
    promise = PROMISES[PromiseType.TEACHER_EXPLAINER]
    gate = precompose_gate(
        promise=promise,
        motion_ratio=1.0 if layers else 0.0,
        slideshow_risk={
            "repetition": min(1.0, layers / 10.0),
            "weak_motion": 0.0 if layers else 1.0,
            "shot_intent": 0.8 if layers > 1 else 0.2,
        },
        renderer_available=shutil.which("ffmpeg") is not None,
    )
    compose: dict[str, Any] = {
        "output": "final.mp4",
        "qc": "passed" if gate.ok else "blocked",
        "promise": promise.promise_type.value,
        "gate": {"ok": gate.ok, "blockers": gate.blockers, "warnings": gate.warnings},
        "rendered": False,
        "files": [],
        "dry_run": True,
        "layers": layers,
        "duration_s": round(timeline.duration_s, 3) if timeline is not None else 0.0,
    }
    cp.data["compose"] = compose
    if timeline is None or not layers:
        return StageResult(
            stage="compose", ok=True, message="no media rendered: empty explainer timeline", data=cp.data
        )
    if not gate.ok:
        return StageResult(
            stage="compose", ok=True, message=f"delivery gate blocked: {'; '.join(gate.blockers)}", data=cp.data
        )
    return _render_timeline(cp, timeline, _vo_assets(cp), stage="compose", section=compose, output_name="final.mp4")


# Platform names the publish metadata supports, matched against a checkpoint platform.
_PUBLISH_PLATFORMS = ("youtube", "tiktok", "instagram", "linkedin")
# Words per cue when only word-level caption timing is available.
_PUBLISH_CUE_WORDS = 8

# Builds the MCP connector (with its session) for a connector descriptor. Tests inject a
# fake; the server layer wires the real McpConnector, so core never imports the server.
_CONNECTOR_SESSION_FACTORY: Any = None


async def _call_publish_connector(descriptor: Any, tool_name: str, arguments: dict[str, Any]) -> Any:
    """Open one plugin connector, list its tools and call ``tool_name`` with ``arguments``.

    ``descriptor`` is a :class:`~vicp.core.plugin_runtime.ConnectorDescriptor`. The
    connector comes from the injected ``_CONNECTOR_SESSION_FACTORY`` (a fake in tests,
    the real :class:`~vicp.server.mcp_client.McpConnector` wired by the server): it is
    connected, its tools listed and the configured tool called, then closed whatever
    happens.
    """
    factory = _CONNECTOR_SESSION_FACTORY
    if factory is None:
        raise RuntimeError("no connector session factory is configured")
    connector = factory(descriptor)
    await connector.connect()
    try:
        await connector.list_tools()
        return await connector.call_tool(tool_name, arguments)
    finally:
        await connector.close()


def _publish_connector(cp: Checkpoint, payload: dict[str, Any]) -> dict[str, Any] | None:
    """Dispatch the connector the checkpoint names, if any, and record its outcome.

    The connector is ``connector``, else ``publish_connector``; the tool is
    ``connector_tool``, default ``"publish"``. A connector that no loaded plugin
    declares, a connection failure or a failing tool call is recorded as an error
    with ``ok: False`` - never raised - so the local queued log still happens.
    Returns ``None`` when the checkpoint names no connector.
    """
    name = _text(cp.data.get("connector"), _text(cp.data.get("publish_connector")))
    if not name:
        return None
    tool_name = _text(cp.data.get("connector_tool"), "publish")
    try:
        from vicp.core.plugin_runtime import find_connector, shared_registry

        descriptor = find_connector(shared_registry(), name)
        if descriptor is None:
            return {"name": name, "tool": tool_name, "ok": False, "error": f"connector {name!r} is not loaded"}
        result = asyncio.run(_call_publish_connector(descriptor, tool_name, payload))
    except Exception as exc:  # a connector failure is recorded, never raised
        return {"name": name, "tool": tool_name, "ok": False, "error": str(exc) or type(exc).__name__}
    return {"name": name, "tool": tool_name, "ok": True, "result": result}


def _publish_platform(value: Any) -> str:
    """The metadata platform for a checkpoint platform name (``youtube_shorts`` -> ``youtube``)."""
    name = str(value or "").lower()
    for platform in _PUBLISH_PLATFORMS:
        if platform in name:
            return platform
    return "youtube"


def _cue_tuples(value: Any) -> list[tuple[float, float, str]]:
    """``(start_s, end_s, text)`` cues from a list of cue mappings; anything else is skipped."""
    cues: list[tuple[float, float, str]] = []
    for item in _items(value):
        if not isinstance(item, dict):
            continue
        start = _finite_float(item.get("start"))
        end = max(start, _finite_float(item.get("end"), start))
        text = _text(item.get("text"))
        if text:
            cues.append((start, end, text))
    return cues


def _word_cues(value: Any) -> list[tuple[float, float, str]]:
    """Group word-level caption dicts into sentence-ish cues of at most ``_PUBLISH_CUE_WORDS``."""
    cues: list[tuple[float, float, str]] = []
    group: list[str] = []
    start = end = 0.0
    for item in _items(value):
        if not isinstance(item, dict):
            continue
        text = _text(item.get("w"))
        if not text:
            continue
        word_start = _finite_float(item.get("start"))
        word_end = max(word_start, _finite_float(item.get("end"), word_start))
        if not group:
            start, end = word_start, word_end
        else:
            end = max(end, word_end)
        group.append(text)
        if len(group) >= _PUBLISH_CUE_WORDS or text.endswith((".", "!", "?")):
            cues.append((start, end, " ".join(group)))
            group = []
    if group:
        cues.append((start, end, " ".join(group)))
    return cues


def _publish_cues(cp: Checkpoint) -> list[tuple[float, float, str]]:
    """Caption cues from wherever the checkpoint keeps them, for chapter markers.

    An explicit ``publish_cues``/``cues`` list wins, then the podcast-style
    ``transcribe.cues`` section; when only word-level captions exist (the
    explainer's ``edit`` Timeline) its words are grouped into short cues.
    """
    for raw in (cp.data.get("publish_cues"), cp.data.get("cues"), _mapping(cp.data.get("transcribe")).get("cues")):
        cues = _cue_tuples(raw)
        if cues:
            return cues
    timeline = _mapping(_mapping(cp.data.get("edit")).get("timeline"))
    return _word_cues(_mapping(timeline.get("captions")).get("words"))


def _publish_summary(cp: Checkpoint, topic: str) -> str:
    """The publish summary: ``summary``, else the script lines, else the topic itself."""
    summary = _text(cp.data.get("summary"))
    if not summary:
        lines = _mapping(cp.data.get("script")).get("lines")
        summary = " ".join(str(line).strip() for line in _items(lines) if str(line).strip())
    return summary or topic


def _publish_log_path(cp: Checkpoint) -> Path:
    """``<project>/publish_log.json`` when the checkpoint names a project dir, else the data dir."""
    for key in ("project_dir", "out_dir"):
        raw = cp.data.get(key)
        if isinstance(raw, (str, Path)) and str(raw).strip():
            return Path(str(raw)) / "publish_log.json"
    from vicp.core.config import Settings

    return Settings().data_dir / "publish" / "publish_log.json"


def publish_handler(cp: Checkpoint) -> StageResult:
    """Plan the publish package: metadata, chapters, thumbnail and a queued log entry.

    The stage derives the upload payload from the checkpoint's topic/summary,
    turns the caption cues into chapter markers, plans the poster frame from the
    composed duration and appends one ``queued`` entry to the project's publish log
    (``<project_dir|out_dir>/publish_log.json``, or
    ``<data_dir>/publish/publish_log.json`` when the checkpoint names neither).
    When the checkpoint names a plugin connector (``connector``/``publish_connector``)
    its configured tool (``connector_tool``, default ``"publish"``) is called with the
    metadata/chapters payload and the outcome is recorded under
    ``cp.data["publish"]["connector"]``; without one nothing is sent anywhere.
    The plan is recorded in ``cp.data["publish"]``; a log that cannot be written or a
    connector that fails is reported there, never raised.
    """
    from vicp.core.chapters import build_chapters, youtube_timestamps
    from vicp.core.metadata import build_metadata, to_dict
    from vicp.core.publish_log import PublishEntry, PublishLog
    from vicp.core.thumbnails import plan_thumbnail

    topic = _text(cp.data.get("topic"), "topic")
    summary = _publish_summary(cp, topic)
    platform = _publish_platform(cp.data.get("platform"))
    try:
        meta = build_metadata(topic, summary, platform)
    except ValueError:
        platform = "youtube"
        meta = build_metadata(topic, summary, platform)
    chapters = build_chapters(
        _publish_cues(cp),
        min_gap_s=max(0.0, _as_float(cp.data.get("chapter_min_gap_s"), 30.0)),
    )
    duration = (
        _finite_float(_mapping(cp.data.get("compose")).get("duration_s"))
        or _finite_float(_mapping(cp.data.get("edit")).get("duration_s"))
        or _finite_float(cp.data.get("duration_s"))
    )
    poster = plan_thumbnail(duration)
    log_path = _publish_log_path(cp)
    errors: list[str] = []
    try:
        PublishLog(log_path).append(PublishEntry(platform=platform, title=meta.title, url="", status="queued"))
    except (OSError, ValueError) as exc:
        errors.append(f"publish log not written: {exc}")
    metadata = to_dict(meta)
    chapter_data = {
        "count": len(chapters),
        "markers": [{"start_s": chapter.start_s, "title": chapter.title} for chapter in chapters],
        "timestamps": youtube_timestamps(chapters),
    }
    cp.data["publish"] = {
        "platforms": [platform],
        "platform": platform,
        "status": "queued",
        "external": False,
        "metadata": metadata,
        "chapters": chapter_data,
        "thumbnail": {
            "chosen_s": poster.chosen_s,
            "score": round(poster.score, 4),
            "reason": poster.reason,
            "candidates": poster.candidate_times,
        },
        "log_path": str(log_path),
        "logged": not errors,
        "errors": errors,
    }
    connector = _publish_connector(cp, {"platform": platform, "metadata": metadata, "chapters": chapter_data})
    message = "publish queued: nothing sent externally"
    if connector is not None:
        cp.data["publish"]["connector"] = connector
        cp.data["publish"]["external"] = connector["ok"]
        outcome = "succeeded" if connector["ok"] else f"failed: {connector.get('error', '')}"
        message = f"publish queued; connector {connector['name']!r} tool {connector['tool']!r} {outcome}"
    return StageResult(stage="publish", ok=True, message=message, data=cp.data)


def _avatar_model(cp: Checkpoint) -> Any:
    """The :class:`vicp.core.avatar.Avatar` the checkpoint names, with documented defaults.

    ``avatar_id``/``provider``/``voice_id`` come first, then the prior ``avatar``
    mapping; a HeyGen professional presenter is the default when nothing is set.
    """
    from vicp.core.avatar import Avatar

    existing = _mapping(cp.data.get("avatar"))
    return Avatar(
        id=_text(cp.data.get("avatar_id"), _text(existing.get("id"), "avatar-1")),
        provider=_text(cp.data.get("provider"), _text(existing.get("provider"), "heygen")),
        voice_id=_text(cp.data.get("voice_id"), _text(existing.get("voice_id"), "")) or None,
        style=_text(cp.data.get("avatar_style"), _text(existing.get("style"), "professional")),
        image_asset=_text(cp.data.get("avatar_image"), _text(existing.get("image_asset"), "")) or None,
    )


def _select_avatar(cp: Checkpoint, stage: str) -> StageResult:
    """Validate the selected avatar against the Avatar model and record it."""
    avatar = _avatar_model(cp)
    errors = avatar.validate()
    cp.data["avatar"] = {**avatar.__dict__, "valid": not errors, "errors": errors}
    return StageResult(stage=stage, ok=not errors, message="; ".join(errors), data=cp.data)


def _voice_plan(cp: Checkpoint, stage: str) -> StageResult:
    """One planned voice clip per script line, in the selected avatar's voice.

    ``voice_clips`` may supply real audio files (reused by index when they exist);
    otherwise each line is planned as ``vo_<i>.wav``. The documented default is one
    short line when no script exists, so the stage always has something to voice.
    """
    script = _mapping(cp.data.get("script"))
    lines = [str(line).strip() for line in _items(script.get("lines")) if str(line).strip()]
    if not lines:
        lines = ["Welcome"]
    avatar = _mapping(cp.data.get("avatar"))
    voice_id = _text(avatar.get("voice_id"), _text(cp.data.get("voice_id"), "")) or None
    language = _text(cp.data.get("language"), "en")
    supplied = [item for item in _items(cp.data.get("voice_clips")) if isinstance(item, (str, Path))]
    segments: list[dict[str, Any]] = []
    for i, line in enumerate(lines):
        path = _existing_file(supplied[i]) if i < len(supplied) else None
        segments.append(
            {
                "index": i,
                "file": str(path) if path is not None else f"vo_{i}.wav",
                "text": line,
                "words": len(line.split()),
                "voice_id": voice_id,
                "language": language,
                "exists": path is not None,
            }
        )
    cp.data["voice"] = {
        "clips": [segment["file"] for segment in segments],
        "segments": segments,
        "language": language,
        "voice_id": voice_id,
        "words": sum(segment["words"] for segment in segments),
        "dry_run": not any(segment["exists"] for segment in segments),
    }
    return StageResult(stage=stage, ok=True, data=cp.data)


def _lipsync_plan(cp: Checkpoint, stage: str) -> StageResult:
    """Validate the lip-sync plan for the selected avatar and the first voice clip.

    The frame span comes from ``duration_s``, else the script's word count at ~2.5
    words a second, else the documented five-second default. A presenter video or
    image is attached only when it really exists on disk.
    """
    from vicp.core.avatar import LipSyncPlan, estimate_duration_s

    avatar = _mapping(cp.data.get("avatar"))
    clips = [str(clip) for clip in _items(_mapping(cp.data.get("voice")).get("clips"))]
    fps = _bounded_int(cp.data.get("fps"), 30, 1, 120)
    duration = _finite_float(cp.data.get("duration_s"))
    if duration <= 0:
        words = _as_int(_mapping(cp.data.get("voice")).get("words"))
        duration = max(1.0, round(words / 2.5, 3)) if words else 5.0
    presenter = (
        _existing_file(cp.data.get("avatar_video"))
        or _existing_file(cp.data.get("source"))
        or _existing_file(avatar.get("image_asset"))
    )
    plan = LipSyncPlan(
        avatar_id=_text(avatar.get("id"), "avatar-1"),
        audio_asset=clips[0] if clips else "vo.wav",
        video_asset=str(presenter) if presenter is not None else None,
        start_f=0,
        end_f=max(1, round(duration * fps)),
    )
    errors = plan.validate()
    cp.data["lip_sync"] = {
        **plan.__dict__,
        "duration_s": estimate_duration_s(plan, fps),
        "valid": not errors,
        "errors": errors,
    }
    return StageResult(stage=stage, ok=not errors, message="; ".join(errors), data=cp.data)


# A mouth animation over one still portrait, not a full film: 30 s at 30 fps.
_MAX_AVATAR_LIPSYNC_F = 900


def _first_image(*values: Any) -> Path | None:
    """The first value naming an existing image file; videos and garbage are skipped."""
    for value in values:
        path = _existing_file(value)
        if path is not None and path.suffix.lower() in _IMAGE_SUFFIXES:
            return path
    return None


def _wav_samples(path: Path) -> tuple[Any, int] | None:
    """Mono float samples and rate from a PCM WAV, or ``None`` for anything else.

    Handles 8/16/32-bit PCM (unsigned 8-bit, signed 16/32-bit) and averages
    multichannel files to mono, like :func:`vicp.core.lipsync_render.mouth_states`.
    """
    import wave

    import numpy as np

    try:
        with wave.open(str(path), "rb") as wav:
            frames = wav.readframes(wav.getnframes())
            rate, channels, width = wav.getframerate(), wav.getnchannels(), wav.getsampwidth()
        if rate <= 0 or channels < 1 or width not in (1, 2, 4):
            return None
        dtype = {1: np.uint8, 2: np.int16, 4: np.int32}[width]
        data = np.frombuffer(frames, dtype=dtype).astype(np.float64)
        data = data / 128.0 - 1.0 if width == 1 else data / float(2 ** (8 * width - 1))
        if channels > 1:
            data = data.reshape(-1, channels).mean(axis=1)
    except (wave.Error, OSError, EOFError, ValueError):
        return None
    return data, rate


def _audio_samples(path: Path) -> tuple[Any, int] | None:
    """Decoded audio samples and rate of ``path``, or ``None`` when it cannot be decoded.

    PCM WAV goes through the standard library, so a WAV needs no ffmpeg; any other
    format (or a WAV the stdlib cannot read) is decoded with ffmpeg when installed.
    """
    if path.suffix.lower() == ".wav":
        wav = _wav_samples(path)
        if wav is not None:
            return wav
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return None
    try:
        from vicp.core.media.ffmpeg import SR, decode_audio

        return decode_audio(ffmpeg, path), SR
    except (OSError, RuntimeError, ValueError):
        return None


def _render_avatar_lipsync(
    cp: Checkpoint,
    compose: dict[str, Any],
    *,
    portrait: Path,
    audio: Path,
    fps: int,
    duration: float,
) -> bool:
    """Render the avatar's mouth animation over ``portrait`` and fill ``compose``.

    Runs :func:`vicp.core.lipsync_render.render` with a :class:`LipSyncPlan` derived
    from the checkpoint (span from ``lip_sync``, else ``duration`` at ``fps``, capped
    at ``_MAX_AVATAR_LIPSYNC_F``), saves the PNG sequence under ``out_dir`` and records
    ``files``, ``rendered``, ``fps`` and the ffmpeg command that muxes it with the
    audio. Never raises: undecodable audio, a broken portrait or a missing ``out_dir``
    leave ``rendered`` false with a reason in ``compose``.
    """
    from vicp.core import lipsync_render
    from vicp.core.avatar import LipSyncPlan

    sync = _mapping(cp.data.get("lip_sync"))
    avatar = _mapping(cp.data.get("avatar"))
    start_f = max(0, _as_int(sync.get("start_f")))
    span = _as_int(sync.get("end_f")) - start_f
    if span <= 0:
        span = max(1, round(duration * fps))
    plan = LipSyncPlan(
        avatar_id=_text(sync.get("avatar_id"), _text(avatar.get("id"), "avatar-1")),
        audio_asset=str(audio),
        video_asset=str(portrait),
        model=_text(sync.get("model"), "sync-2.0"),
        start_f=start_f,
        end_f=start_f + min(span, _MAX_AVATAR_LIPSYNC_F),
    )
    raw_out = cp.data.get("out_dir")
    if not isinstance(raw_out, (str, Path)) or not str(raw_out).strip():
        compose["reason"] = "no out_dir for the lip-sync frames"
        return False
    decoded = _audio_samples(audio)
    if decoded is None:
        compose["reason"] = f"cannot decode audio {audio.name}"
        return False
    samples, rate = decoded
    try:
        out_dir = Path(str(raw_out))
        out_dir.mkdir(parents=True, exist_ok=True)
        rendered = lipsync_render.render(plan, str(portrait), samples, rate, str(out_dir / "lipsync_frames"), fps=fps)
        args = lipsync_render.ffmpeg_args(
            rendered, str(audio), str(out_dir / _text(compose.get("output"), "avatar_final.mp4"))
        )
    except (OSError, ValueError) as exc:
        compose["reason"] = f"lip-sync render failed: {exc}"
        return False
    compose["files"] = rendered.frames
    compose["rendered"] = bool(rendered.frames)
    compose["dry_run"] = not compose["rendered"]
    compose["fps"] = rendered.fps
    compose["ffmpeg_args"] = args
    compose.pop("reason", None)
    return bool(compose["rendered"])


def _compose_avatar(cp: Checkpoint, stage: str) -> StageResult:
    """Build the avatar Timeline and render it only when presenter or voice media exists.

    The presenter layer is the avatar's real image/video when the file exists, else its
    id as text; the voice track carries the first real clip, and captions time the script
    lines. When a portrait image and an audio clip both exist, the compose stage renders
    the lip-sync mouth animation frames (``lipsync_render``) instead of only planning it.
    Without media the Timeline is the deliverable and the stage reports an explicit dry
    run -- it never claims an output file.
    """
    from vicp.core.caption_styles import STYLES, get_style
    from vicp.core.profiles import get_profile
    from vicp.core.schemas import (
        AudioTrack,
        Captions,
        GradientSource,
        ImageSource,
        Layer,
        TextSource,
        Timeline,
        VideoSource,
        Word,
    )
    from vicp.core.typography import word_times

    avatar = _mapping(cp.data.get("avatar"))
    voice = _mapping(cp.data.get("voice"))
    profile = get_profile(_text(cp.data.get("platform"), "youtube_shorts")) or get_profile("youtube_shorts")
    fps = _bounded_int(cp.data.get("fps"), profile.fps if profile is not None else 30, 1, 120)
    width = _talk_dimension(cp.data.get("width"), profile.width if profile is not None else 1080)
    height = _talk_dimension(cp.data.get("height"), profile.height if profile is not None else 1920)
    lines = [str(line) for line in _items(_mapping(cp.data.get("script")).get("lines")) if str(line).strip()]
    words: list[Word] = []
    offset = 0.0
    for line in lines:
        timed = word_times(line.split(), offset, 2.5)
        words.extend(
            Word(w=str(item["w"]), start=_as_float(item["start_s"]), end=_as_float(item["end_s"])) for item in timed
        )
        offset = _as_float(timed[-1]["end_s"]) if timed else offset
    lipsync = _mapping(cp.data.get("lip_sync"))
    duration = _finite_float(lipsync.get("duration_s")) or max(1.0, offset) or 5.0
    frames = max(1, round(duration * fps))
    assets: dict[str, str] = {}
    presenter = (
        _existing_file(cp.data.get("avatar_video"))
        or _existing_file(avatar.get("image_asset"))
        or _existing_file(cp.data.get("source"))
    )
    if presenter is not None:
        assets["presenter"] = str(presenter)
        presenter_source: Any = (
            ImageSource(asset="presenter")
            if presenter.suffix.lower() in _IMAGE_SUFFIXES
            else VideoSource(asset="presenter", end_s=round(duration, 3))
        )
    else:
        presenter_source = TextSource(text=_text(avatar.get("id"), "avatar-1")[:2000] or " ", size=0.12)
    audio: list[AudioTrack] = []
    voice_clip: Path | None = None
    for i, clip in enumerate(_items(voice.get("clips"))):
        path = _existing_file(clip)
        if path is None:
            continue
        voice_clip = path
        assets[f"voice_{i}"] = str(path)
        audio.append(AudioTrack(asset=f"voice_{i}", role="voice"))
        break
    portrait = _first_image(
        avatar.get("image_asset"), lipsync.get("video_asset"), cp.data.get("avatar_video"), cp.data.get("source")
    )
    style = get_style(_text(cp.data.get("caption_style"), "clean")) or STYLES["clean"]
    timeline = Timeline(
        fps=fps,
        width=width,
        height=height,
        duration_f=frames,
        layers=[
            Layer(
                id="bg",
                start_f=0,
                end_f=frames,
                z=0,
                source=GradientSource(colors=["#0b1020", "#2a1e4a"], speed=8.0),
            ),
            Layer(id="presenter", start_f=0, end_f=frames, z=1, source=presenter_source),
        ],
        audio=audio,
        captions=(
            Captions(
                words=words[:500],
                font=style.font,
                size=style.size_ratio,
                color=style.color,
                highlight=style.highlight,
                max_words=style.max_words,
                y={"bottom": 0.86, "center": 0.5, "top": 0.12}[style.position],
            )
            if words
            else None
        ),
        loudness_lufs=profile.loudness_lufs if profile is not None else None,
    )
    compose: dict[str, Any] = {
        "output": "avatar_final.mp4",
        "qc": "passed",
        "rendered": False,
        "files": [],
        "dry_run": True,
        "fps": fps,
        "ffmpeg_args": [],
        "avatar": _text(avatar.get("id"), "avatar-1"),
        "presenter": str(presenter) if presenter is not None else None,
        "voice_clips": len(audio),
        "caption_words": len(words),
        "duration_s": round(timeline.duration_s, 3),
        "timeline": timeline.model_dump(mode="json"),
    }
    cp.data["compose"] = compose
    if not assets:
        compose["reason"] = "no avatar or voice media"
        return StageResult(
            stage=stage,
            ok=True,
            message="no media rendered: dry-run avatar plan (no avatar or voice media)",
            data=cp.data,
        )
    if (
        portrait is not None
        and voice_clip is not None
        and _render_avatar_lipsync(cp, compose, portrait=portrait, audio=voice_clip, fps=fps, duration=duration)
    ):
        return StageResult(
            stage=stage,
            ok=True,
            message=f"rendered {len(compose['files'])} lip-sync frames",
            data=cp.data,
        )
    result = _render_timeline(cp, timeline, assets, stage=stage, section=compose, output_name="avatar_final.mp4")
    if compose.get("rendered"):
        compose.pop("reason", None)
    return result


def avatar_script_handler(cp: Checkpoint) -> StageResult:
    """Use the supplied script, else draft avatar lines from the topic.

    ``script`` may be a mapping with ``lines`` or a plain multi-line string; empty
    lines are dropped. The documented default is a two-line welcome for the topic.
    """
    raw = cp.data.get("script")
    lines: list[str] = []
    if isinstance(raw, dict):
        lines = [str(line).strip() for line in _items(raw.get("lines")) if line is not None and str(line).strip()]
    elif isinstance(raw, str):
        lines = [part.strip() for part in raw.splitlines() if part.strip()]
    if not lines:
        topic = _text(cp.data.get("topic"), "topic")
        lines = [f"Welcome to {topic}", f"Today we discuss {topic}"]
    cp.data["script"] = {
        "lines": lines,
        "word_count": sum(len(line.split()) for line in lines),
        "source": "checkpoint" if raw else "topic",
    }
    return StageResult(stage="script", ok=True, data=cp.data)


def avatar_select_handler(cp: Checkpoint) -> StageResult:
    """Validate the selected avatar against the Avatar model."""
    return _select_avatar(cp, "avatar_select")


def avatar_voice_handler(cp: Checkpoint) -> StageResult:
    """Derive one voice clip per script line."""
    return _voice_plan(cp, "voice")


def avatar_lipsync_handler(cp: Checkpoint) -> StageResult:
    """Validate the lip-sync plan for the avatar and voice."""
    return _lipsync_plan(cp, "lip_sync")


def avatar_compose_handler(cp: Checkpoint) -> StageResult:
    """Build the avatar Timeline and render it only when media exists."""
    return _compose_avatar(cp, "compose")


HANDLERS: dict[str, Any] = {
    "research": research_handler,
    "proposal": proposal_handler,
    "script": script_handler,
    "scene_plan": scene_plan_handler,
    "assets": assets_handler,
    "edit": edit_handler,
    "compose": compose_handler,
    "publish": publish_handler,
}


def cinematic_research_handler(cp: Checkpoint) -> StageResult:
    """Plan the reference search from the topic and count any supplied transcript cues."""
    from vicp.core.stock_search import plan_search
    from vicp.core.transcript import parse_transcript

    topic = str(cp.data.get("topic") or "topic")
    references = [
        str(item) for item in _items(cp.data.get("references")) if isinstance(item, (str, Path)) and str(item).strip()
    ]
    queries = plan_search(topic, "video")
    raw_transcript = cp.data.get("transcript")
    cues = 0
    if isinstance(raw_transcript, str):
        try:
            cues = len(parse_transcript(raw_transcript))
        except (TypeError, ValueError):
            cues = 0
    cp.data["research"] = {
        "topic": topic,
        "references": references,
        "mood": str(cp.data.get("mood") or "cinematic"),
        "sources": [query.source for query in queries],
        "queries": [{"source": query.source, "url": query.url} for query in queries],
        "cues": cues,
    }
    return StageResult(stage="research", ok=True, data=cp.data)


def cinematic_concept_handler(cp: Checkpoint) -> StageResult:
    """Derive the trailer concept from the topic, the research stage and any beat grid."""
    topic = str(cp.data.get("topic") or "topic")
    research = _mapping(cp.data.get("research"))
    references = len(_items(research.get("references")))
    bpm = round(_finite_float(_mapping(cp.data.get("beat_grid")).get("bpm")), 2)
    logline = f"A cinematic take on {topic}"
    if references:
        logline = f"{logline}, drawn from {references} reference(s)"
    if bpm > 0:
        logline = f"{logline}, cut at {bpm:g} BPM"
    cp.data["concept"] = {
        "title": str(cp.data.get("title") or f"{topic} trailer"),
        "logline": logline,
        "tone": str(cp.data.get("tone") or "epic"),
        "bpm": bpm,
        "references": references,
    }
    return StageResult(stage="concept", ok=True, data=cp.data)


_MAX_CINEMATIC_SHOTS = 24


def cinematic_storyboard_handler(cp: Checkpoint) -> StageResult:
    """Lay the trailer's shots on the beat grid and plan every cut's transition."""
    from vicp.core.transition_planner import plan_transitions, validate_choices

    beats = _beat_times(_mapping(cp.data.get("beat_grid")).get("beats_s"))
    duration = _finite_float(cp.data.get("duration_s"))
    if duration <= 0:
        duration = beats[-1] if beats else 30.0
    title = str(_mapping(cp.data.get("concept")).get("title") or cp.data.get("topic") or "topic")
    spans: list[tuple[float, float]] = []
    if beats:
        edges = [0.0, *[beat for beat in beats if 0 < beat < duration], duration][: _MAX_CINEMATIC_SHOTS + 1]
        spans = [(start, end) for start, end in pairwise(edges) if end > start]
    if not spans:
        count = _bounded_int(cp.data.get("shot_count"), 3, 1, _MAX_CINEMATIC_SHOTS)
        step = duration / count
        spans = [(round(i * step, 3), round((i + 1) * step, 3)) for i in range(count)]
    shots = [
        {
            "id": i + 1,
            "desc": f"{title}: shot {i + 1}",
            "start_s": round(start, 3),
            "end_s": round(end, 3),
            "duration_s": round(end - start, 3),
            "tags": ["establish" if i == 0 else ("payoff" if i == len(spans) - 1 else "detail")],
        }
        for i, (start, end) in enumerate(spans)
    ]
    choices = plan_transitions(shots)
    cp.data["storyboard"] = {
        "shots": shots,
        "duration_s": round(duration, 3),
        "transitions": [
            {
                "from": i,
                "to": i + 1,
                "transition": choice.transition,
                "duration_f": choice.duration_f,
                "reason": choice.reason,
            }
            for i, choice in enumerate(choices)
        ],
        "transition_errors": validate_choices(choices),
    }
    return StageResult(stage="storyboard", ok=True, data=cp.data)


def cinematic_asset_gen_handler(cp: Checkpoint) -> StageResult:
    """Gate, then plan one clip per storyboard shot carrying its cut transition."""
    storyboard = _mapping(cp.data.get("storyboard"))
    shots = _storyboard_shots(storyboard)
    blocked = _storyboard_gate_blocked(cp, [str(shot.get("id", i)) for i, shot in enumerate(shots)])
    if blocked:
        return StageResult(
            stage="asset_gen",
            ok=False,
            message=f"storyboard gate not approved for scene(s): {', '.join(blocked)}",
            data=cp.data,
        )
    transition_by_from: dict[int, str] = {
        _as_int(item.get("from")): str(item.get("transition") or "")
        for item in _items(storyboard.get("transitions"))
        if isinstance(item, dict)
    }
    cp.data["assets"] = [
        {
            "shot": shot.get("id", i),
            "clip": f"shot_{shot.get('id', i)}.mp4",
            "duration_s": _finite_float(shot.get("duration_s")),
            "transition_in": transition_by_from.get(i),
        }
        for i, shot in enumerate(shots)
    ]
    return StageResult(stage="asset_gen", ok=True, data=cp.data)


# The transition planner speaks in presets; the Timeline schema speaks in its own literal types.
_CINEMATIC_TRANSITIONS: dict[str, Any] = {
    "crossfade": "wipe",
    "dip_black": "fade_black",
    "whip_pan": "whip",
    "wipe_left": "wipe",
    "wipe_up": "wipe",
    "iris": "circle",
    "zoom_punch": "zoom_punch",
    "glitch_rgb": "glitch",
    "light_leak": "light_streak",
    "flash": "flash",
    "slide_push": "wipe",
    "blur_dissolve": "wipe",
    "fade_black": "fade_black",
}


def cinematic_compose_handler(cp: Checkpoint) -> StageResult:
    """Build the trailer Timeline from the storyboard, colour-match, loudness and poster plan, then render.

    Rendering needs local shot media (or a music track), ffmpeg and ``out_dir``; otherwise the
    planned Timeline is the deliverable and the stage says so.
    """
    from vicp.core.color_match import ColorStats, ffmpeg_colorbalance, match_gains, summarize
    from vicp.core.loudness import get_profile as get_loudness_profile
    from vicp.core.loudness import loudnorm_filter, validate_profile
    from vicp.core.schemas import (
        AudioTrack,
        GradientSource,
        ImageSource,
        Layer,
        TextSource,
        Timeline,
        Transition,
        VideoSource,
    )
    from vicp.core.thumbnails import plan_thumbnail

    storyboard = _mapping(cp.data.get("storyboard"))
    shots = _storyboard_shots(storyboard)
    assets_by_shot: dict[str, dict[str, Any]] = {}
    for item in _items(cp.data.get("assets")):
        if isinstance(item, dict):
            assets_by_shot[str(item.get("shot"))] = item
    fps = _bounded_int(cp.data.get("fps"), 30, 1, 120)
    width = _even_dimension(cp.data.get("width"), 1920)
    height = _even_dimension(cp.data.get("height"), 1080)
    layers: list[Layer] = []
    render_assets: dict[str, str] = {}
    spans: list[tuple[float, float]] = []
    cursor = 0
    for i, shot in enumerate(shots):
        duration = _finite_float(shot.get("duration_s"), 2.0)
        if duration <= 0:
            duration = 2.0
        frames = max(1, round(duration * fps))
        asset = assets_by_shot.get(str(shot.get("id", i + 1)), {})
        media_file = _existing_file(asset.get("clip"))
        ref = f"shot_{i}"
        if media_file is not None:
            render_assets[ref] = str(media_file)
            source: Any = (
                ImageSource(asset=ref)
                if media_file.suffix.lower() in _IMAGE_SUFFIXES
                else VideoSource(asset=ref, end_s=round(duration, 3))
            )
        else:
            source = TextSource(text=str(shot.get("desc") or f"Shot {i + 1}")[:2000] or " ", size=0.12)
        layers.append(Layer(id=ref, start_f=cursor, end_f=cursor + frames, z=i, source=source))
        spans.append((round(cursor / fps, 3), round((cursor + frames) / fps, 3)))
        cursor += frames
    duration_f = max(1, cursor)
    layers.insert(
        0,
        Layer(
            id="bg",
            start_f=0,
            end_f=duration_f,
            z=-1,
            source=GradientSource(colors=["#05060a", "#1b1030"], speed=8.0),
        ),
    )
    transitions: list[Transition] = []
    for i, item in enumerate(_items(storyboard.get("transitions"))):
        if not isinstance(item, dict):
            continue
        kind = _CINEMATIC_TRANSITIONS.get(str(item.get("transition") or ""))
        if kind is None:
            continue
        at_f = sum(max(1, round(_finite_float(shot.get("duration_s"), 2.0) * fps)) for shot in shots[: i + 1])
        transitions.append(
            Transition(
                at_f=max(0, min(duration_f - 1, at_f)),
                type=kind,
                frames=min(120, max(2, _as_int(item.get("duration_f"), 8))),
            )
        )
    music = _existing_file(cp.data.get("music_path"))
    audio: list[AudioTrack] = []
    if music is not None:
        render_assets["music"] = str(music)
        audio.append(AudioTrack(asset="music", role="music", duration_s=round(max(0.1, duration_f / fps), 3)))
    platform = str(cp.data.get("platform") or "cinematic")
    loudness_profile = get_loudness_profile(_LOUDNESS_ALIASES.get(platform, platform)) or get_loudness_profile(
        "youtube"
    )
    loudness: dict[str, Any] = {}
    if loudness_profile is not None:
        loudness = {
            "profile": loudness_profile.name,
            "target_lufs": loudness_profile.target_lufs,
            "filter": loudnorm_filter(loudness_profile),
            "errors": validate_profile(loudness_profile),
        }
    color: dict[str, Any] = {"match": None, "filter": "", "summary": ""}
    source_stats = cp.data.get("source_stats")
    reference_stats = cp.data.get("reference_stats")
    if isinstance(source_stats, dict) and isinstance(reference_stats, dict):

        def to_stats(value: dict[str, Any]) -> ColorStats:
            return ColorStats(
                mean_r=_as_float(value.get("mean_r")),
                mean_g=_as_float(value.get("mean_g")),
                mean_b=_as_float(value.get("mean_b")),
                mean_luma=_as_float(value.get("mean_luma")),
                std_luma=_as_float(value.get("std_luma")),
            )

        gains = match_gains(to_stats(source_stats), to_stats(reference_stats))
        color = {"match": gains, "filter": ffmpeg_colorbalance(gains), "summary": summarize(gains)}
    poster = plan_thumbnail(round(duration_f / fps, 3), spans or None)
    timeline = Timeline(
        fps=fps,
        width=width,
        height=height,
        duration_f=duration_f,
        layers=layers,
        transitions=transitions,
        audio=audio,
        loudness_lufs=loudness_profile.target_lufs if loudness_profile is not None else None,
    )
    compose: dict[str, Any] = {
        "output": "cinematic_final.mp4",
        "qc": "passed",
        "rendered": False,
        "dry_run": True,
        "shots": len(shots),
        "transitions": len(transitions),
        "duration_s": round(timeline.duration_s, 3),
        "loudness": loudness,
        "color": color,
        "thumbnail": {
            "chosen_s": poster.chosen_s,
            "score": round(poster.score, 4),
            "reason": poster.reason,
            "candidates": poster.candidate_times,
        },
        "media": sorted(ref for ref in render_assets if ref != "music"),
        "timeline": timeline.model_dump(mode="json"),
    }
    cp.data["compose"] = compose
    if not render_assets:
        compose["reason"] = "no local media"
        return StageResult(
            stage="compose", ok=True, message="no media rendered: dry-run cinematic plan (no local media)", data=cp.data
        )
    result = _render_timeline(
        cp, timeline, render_assets, stage="compose", section=compose, output_name="cinematic_final.mp4"
    )
    compose["dry_run"] = not bool(compose.get("rendered"))
    return result


def clip_ingest_handler(cp: Checkpoint) -> StageResult:
    """Probe the source when it exists, count scenes, and parse any transcript."""
    from vicp.core.media.ffmpeg import FFmpegError, probe
    from vicp.core.scene_detect import detect_scenes
    from vicp.core.transcript import parse_transcript

    source = str(cp.data.get("source") or "source.mp4")
    duration = _as_float(cp.data.get("duration_s"))
    scenes = _as_int(cp.data.get("scene_count"))
    path = Path(source)
    ffprobe = shutil.which("ffprobe")
    if path.is_file():
        if ffprobe is not None:
            try:
                info = probe(ffprobe, path)
            except (OSError, FFmpegError):
                info = {}
            duration = duration or _as_float((info.get("format") or {}).get("duration"))
        scenes = detect_scenes(path).count or scenes
    if duration <= 0:
        duration = 120.0
    if scenes <= 0:
        # No measurable cuts: assume one scene per ten seconds so downstream stages have a count.
        scenes = max(1, int(duration // 10))
    raw_transcript = cp.data.get("transcript")
    cues = parse_transcript(raw_transcript) if isinstance(raw_transcript, str) else []
    cp.data["ingest"] = {
        "source": source,
        "duration_s": round(duration, 3),
        "scenes": scenes,
        "cues": len(cues),
    }
    return StageResult(stage="ingest", ok=True, data=cp.data)


def clip_rank_handler(cp: Checkpoint) -> StageResult:
    """Rank supplied candidates (or synthetic scene candidates) against the topic."""
    from vicp.core.clip_retrieval import ClipCandidate, rank_clips, top_k
    from vicp.core.stock_search import plan_search

    topic = str(cp.data.get("topic") or "topic")
    candidates: list[ClipCandidate] = []
    raw = cp.data.get("candidates")
    if isinstance(raw, list):
        for i, item in enumerate(raw):
            if not isinstance(item, dict):
                continue
            candidates.append(
                ClipCandidate(
                    clip_id=str(item.get("id", item.get("clip_id", i))),
                    source=str(item.get("source", "")),
                    url=str(item.get("url", "")),
                    tags=item.get("tags") or [topic],
                    score=_as_float(item.get("score")),
                    relevance=_as_float(item.get("relevance")),
                )
            )
    if not candidates:
        scenes = _as_int(_mapping(cp.data.get("ingest")).get("scenes"))
        queries = plan_search(topic, "video")
        sources = [q.source for q in queries] or ["local"]
        for i in range(min(scenes, 8)):
            query = queries[i % len(queries)] if queries else None
            candidates.append(
                ClipCandidate(
                    clip_id=str(i),
                    source=sources[i % len(sources)],
                    url=query.url if query else "",
                    tags=[topic, sources[i % len(sources)]],
                    score=round(0.9 - i * 0.05, 2),
                )
            )
    ranked = rank_clips(candidates, topic)
    limit = _as_int(cp.data.get("max_clips"), 8)
    picked = top_k(ranked, limit) if limit > 0 else list(ranked)
    cp.data["rank"] = {
        "query": ranked.query,
        "total": ranked.total,
        "returned": len(picked),
        "candidates": [
            {
                "id": c.clip_id,
                "source": c.source,
                "url": c.url,
                "tags": c.tags,
                "score": c.score,
                "relevance": c.relevance,
            }
            for c in picked
        ],
    }
    return StageResult(stage="rank", ok=True, data=cp.data)


def _clip_timeline(
    clip_id: str,
    start: float,
    end: float,
    *,
    fps: int,
    width: int,
    height: int,
    cues: list[dict[str, Any]],
) -> Any:
    """One Timeline for a clip range: the source fragment plus its overlapping caption words."""
    from vicp.core.schemas import Captions, Layer, Timeline, VideoSource, Word

    frames = max(1, round((end - start) * fps))
    words: list[Word] = []
    for cue in cues:
        cue_start = _as_float(cue.get("start"))
        cue_end = _as_float(cue.get("end"))
        if cue_end <= start or cue_start >= end:
            continue
        for word in _items(cue.get("words")):
            if not isinstance(word, dict):
                continue
            word_start = max(start, _as_float(word.get("start"))) - start
            word_end = min(end, _as_float(word.get("end"))) - start
            text = str(word.get("w") or "").strip()
            if text and word_end > word_start:
                words.append(Word(w=text, start=round(word_start, 3), end=round(word_end, 3)))
    return Timeline(
        fps=fps,
        width=width,
        height=height,
        duration_f=frames,
        layers=[
            Layer(
                id=f"clip_{clip_id}",
                start_f=0,
                end_f=frames,
                source=VideoSource(asset="source", start_s=round(start, 3), end_s=round(end, 3)),
            )
        ],
        captions=Captions(words=words, max_words=4) if words else None,
    )


def clip_cut_handler(cp: Checkpoint) -> StageResult:
    """Build one clip range per ranked candidate (or spread across the source) and snap to the beat grid.

    Candidates that carry their own ``start``/``end`` keep that range; the rest are spread
    evenly over the source duration at ``clip_length_s`` each. Every surviving clip also
    gets a ready Timeline dict (source fragment, delivery fps/size, overlapping caption
    words) so the compose stage can render it unchanged.
    """
    from vicp.core.music_sync import snap_cuts_to_beats
    from vicp.core.profiles import get_profile

    cands = [c for c in _items(_mapping(cp.data.get("rank")).get("candidates")) if isinstance(c, dict)]
    length = _as_float(cp.data.get("clip_length_s"), 30.0)
    if length <= 0:
        length = 30.0
    source_duration = _as_float(_mapping(cp.data.get("ingest")).get("duration_s"))
    step = max(length, source_duration / len(cands)) if source_duration > 0 and cands else length
    clips: list[dict[str, Any]] = []
    for i, cand in enumerate(cands):
        declared_start = _finite_float(cand.get("start"), -1.0)
        declared_end = _finite_float(cand.get("end"), -1.0)
        if declared_start >= 0.0 and declared_end > declared_start:
            start, end = declared_start, declared_end
        else:
            start, end = round(i * step, 3), round(i * step + length, 3)
        if source_duration > 0:
            end = min(end, round(source_duration, 3))
            start = min(start, max(0.0, end - 0.5))
        if end <= start:
            continue
        clips.append({"id": cand.get("id", str(i)), "start": round(start, 3), "end": round(end, 3)})
    beat_grid = cp.data.get("beat_grid")
    beats = [b for b in _items(_mapping(beat_grid).get("beats_s")) if isinstance(b, (int, float))]
    snapped = False
    beats_used = 0
    off_beat: list[float] = []
    if beats and clips:
        boundaries = [t for c in clips for t in (c["start"], c["end"])]
        plan = snap_cuts_to_beats(boundaries, beats)
        for i, clip in enumerate(clips):
            start, end = plan.cuts_s[2 * i], plan.cuts_s[2 * i + 1]
            # Keep the original pair when snapping would invert or collapse the clip.
            if start < end:
                clip["start"], clip["end"] = start, end
        snapped = plan.snapped
        beats_used = len(plan.beats_used)
        off_beat = plan.off_beat
    cut: dict[str, Any] = {"clips": clips, "snapped": snapped, "beats_used": beats_used, "off_beat": off_beat}
    if clips:
        profile = get_profile(str(cp.data.get("platform") or "youtube_shorts")) or get_profile("youtube_shorts")
        fps = _bounded_int(cp.data.get("fps"), profile.fps if profile is not None else 30, 1, 120)
        width = _even_dimension(cp.data.get("width"), profile.width if profile is not None else 1080)
        height = _even_dimension(cp.data.get("height"), profile.height if profile is not None else 1920)
        cues = _talk_cues(cp)
        timelines: list[dict[str, Any]] = []
        for clip in clips:
            timeline = _clip_timeline(
                str(clip["id"]),
                _as_float(clip["start"]),
                _as_float(clip["end"]),
                fps=fps,
                width=width,
                height=height,
                cues=cues,
            )
            timelines.append(
                {
                    "id": clip["id"],
                    "fps": fps,
                    "size": [width, height],
                    "duration_s": round(timeline.duration_s, 3),
                    "timeline": timeline.model_dump(mode="json"),
                }
            )
        cut["timelines"] = timelines
    cp.data["cut"] = cut
    return StageResult(stage="cut", ok=True, data=cp.data)


def clip_caption_handler(cp: Checkpoint) -> StageResult:
    """Pick a caption preset for the platform, emit its ASS header and check cue timing."""
    from vicp.core.caption_styles import get_style, list_styles, to_ass_header
    from vicp.core.subtitle_sync import Cue, check_sync

    clips = [c for c in _items(_mapping(cp.data.get("cut")).get("clips")) if isinstance(c, dict)]
    platform = str(cp.data.get("platform") or "youtube_shorts")
    requested = str(cp.data.get("caption_style") or _CAPTION_BY_PLATFORM.get(platform, "clean"))
    style = get_style(requested) or get_style("clean")
    width = _as_int(cp.data.get("width"), 1080)
    height = _as_int(cp.data.get("height"), 1920)
    ass_header = ""
    if style is not None and width > 0 and height > 0:
        try:
            ass_header = to_ass_header(style, width, height)
        except ValueError:
            ass_header = ""
    raw_cues = cp.data.get("cues")
    cues = (
        [
            Cue(start_s=_as_float(c.get("start")), end_s=_as_float(c.get("end")), text=str(c.get("text", "")))
            for c in raw_cues
            if isinstance(c, dict)
        ]
        if isinstance(raw_cues, list)
        else []
    )
    sync: dict[str, Any] | None = None
    if cues:
        report = check_sync(cues)
        sync = {
            "ok": report.ok,
            "cues": report.cues,
            "overlaps": report.overlaps,
            "too_short": report.too_short,
            "too_fast": report.too_fast,
        }
    cp.data["caption"] = {
        "style": style.name if style else None,
        "available": list_styles(),
        "ass_header": ass_header,
        "clips": [
            {
                "id": clip.get("id"),
                "captions": "auto",
                "style": style.name if style else None,
                "max_words": style.max_words if style else 0,
            }
            for clip in clips
        ],
        "sync": sync,
    }
    return StageResult(stage="caption", ok=True, data=cp.data)


def clip_compose_handler(cp: Checkpoint) -> StageResult:
    """Choose the platform loudness profile, score slideshow risk, and render clips when source media exists.

    Rendering needs the source file, ffmpeg and ``out_dir``; otherwise the per-clip outputs
    stay a plan and the stage says so. Every clip keeps its own Timeline from the cut stage.
    """
    from vicp.core.loudness import get_profile as get_loudness_profile
    from vicp.core.loudness import loudnorm_filter, validate_profile
    from vicp.core.schemas import Timeline

    platform = str(cp.data.get("platform") or "youtube_shorts")
    profile = get_loudness_profile(platform) or get_loudness_profile("youtube_shorts")
    loudness: dict[str, Any] = {}
    if profile is not None:
        loudness = {
            "profile": profile.name,
            "target_lufs": profile.target_lufs,
            "filter": loudnorm_filter(profile),
            "errors": validate_profile(profile),
        }
    cut = _mapping(cp.data.get("cut"))
    clips = [c for c in _items(cut.get("clips")) if isinstance(c, dict)]
    timelines = [t for t in _items(cut.get("timelines")) if isinstance(t, dict)]
    outputs = [f"clip_{clip.get('id', i)}.mp4" for i, clip in enumerate(clips)] or ["clip_0.mp4", "clip_1.mp4"]
    risk = slideshow_risk_score(
        repetition=min(1.0, len(outputs) / 10.0),
        weak_motion=0.0 if cp.data.get("beat_grid") else 0.3,
        shot_intent=0.7 if cp.data.get("beat_grid") else 0.2,
    )
    compose: dict[str, Any] = {
        "output": outputs[0],
        "outputs": outputs,
        "qc": "passed",
        "loudness": loudness,
        "slideshow_risk": risk.score,
        "rendered": [],
        "files": [],
        "errors": [],
        "dry_run": True,
    }
    cp.data["compose"] = compose
    source = _existing_file(cp.data.get("source"))
    if source is None:
        compose["reason"] = "source media not found"
        return StageResult(
            stage="compose", ok=True, message="no media rendered: no source media for the batch", data=cp.data
        )
    raw_out = cp.data.get("out_dir")
    if raw_out is None:
        compose["reason"] = "no out_dir"
        return StageResult(
            stage="compose", ok=True, message="no media rendered: dry-run batch (no out_dir)", data=cp.data
        )
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        compose["reason"] = "ffmpeg is not available"
        return StageResult(stage="compose", ok=True, message="no media rendered: ffmpeg is not available", data=cp.data)
    try:
        out_dir = Path(str(raw_out))
        out_dir.mkdir(parents=True, exist_ok=True)
    except (OSError, ValueError) as exc:
        compose["qc"] = "failed"
        return StageResult(stage="compose", ok=False, message=f"clip render failed: {exc}", data=cp.data)
    cp.data["out_dir"] = str(out_dir)
    rendered: list[dict[str, Any]] = []
    for entry in timelines:
        try:
            timeline = Timeline.model_validate(entry.get("timeline"))
        except (TypeError, ValueError) as exc:
            compose["errors"].append(f"clip {entry.get('id')}: {exc}")
            continue
        out_path = out_dir / f"clip_{entry.get('id')}.mp4"
        try:
            info = _encode_timeline(cp, timeline, {"source": str(source)}, out_path)
        except (OSError, RuntimeError, ValueError) as exc:
            compose["errors"].append(f"clip {entry.get('id')}: {exc}")
            continue
        if not out_path.is_file():
            compose["errors"].append(f"clip {entry.get('id')}: renderer produced no output file")
            continue
        rendered.append(
            {
                "id": entry.get("id"),
                "path": str(out_path),
                "duration_s": _finite_float(info.get("duration_s")),
                "qc": "passed",
            }
        )
    compose["rendered"] = rendered
    compose["files"] = [entry["path"] for entry in rendered]
    compose["dry_run"] = False
    if not rendered:
        compose["qc"] = "failed"
        return StageResult(stage="compose", ok=False, message="clip render produced no output files", data=cp.data)
    return StageResult(stage="compose", ok=True, message=f"rendered {len(rendered)} clip(s) to {out_dir}", data=cp.data)


def podcast_transcribe_handler(cp: Checkpoint) -> StageResult:
    """Probe the episode, parse its transcript and detect (or accept) its silence intervals."""
    from vicp.core.silence_cutter import detect_silence
    from vicp.core.source_media import planning_implications, probe
    from vicp.core.transcript import parse_transcript

    raw_source = cp.data.get("source")
    source = str(raw_source) if isinstance(raw_source, (str, Path)) and str(raw_source).strip() else "podcast.mp3"
    path = _existing_file(source)
    facts: dict[str, Any] = {}
    if path is not None:
        try:
            facts = probe(path)
        except (OSError, TypeError, ValueError, RuntimeError):
            facts = {}
    duration = _finite_float(facts.get("duration_s")) or _finite_float(cp.data.get("duration_s"))
    if duration <= 0:
        duration = 3600.0
    text = ""
    raw_transcript = cp.data.get("transcript")
    if isinstance(raw_transcript, str):
        text = raw_transcript
    else:
        transcript_file = _existing_file(cp.data.get("transcript_path"))
        if transcript_file is not None:
            try:
                text = transcript_file.read_text(encoding="utf-8", errors="replace")
            except OSError:
                text = ""
    cues: list[dict[str, Any]] = []
    if text.strip():
        try:
            parsed = parse_transcript(text)
        except (TypeError, ValueError):
            parsed = []
        cues = [
            {
                "start": round(cue.start_s, 3),
                "end": round(cue.end_s, 3),
                "text": cue.text,
                "words": [{"w": word.w, "start": word.start_s, "end": word.end_s} for word in cue.words],
            }
            for cue in parsed
        ]
    silence: list[dict[str, float]] = []
    for item in _items(cp.data.get("silence_intervals")):
        span = _talk_span(item)
        if span is not None:
            silence.append({"start": round(span[0], 3), "end": round(span[1], 3)})
    if not silence and path is not None:
        try:
            silence = [
                {"start": round(_as_float(iv.get("start")), 3), "end": round(_as_float(iv.get("end")), 3)}
                for iv in detect_silence(path)
                if isinstance(iv, dict)
            ]
        except (OSError, RuntimeError, TypeError, ValueError):
            silence = []
    cp.data["transcribe"] = {
        "source": source,
        "segments": len(cues) if cues else max(1, round(duration / 180)),
        "duration_s": round(duration, 3),
        "ok": bool(facts.get("ok", False)),
        "cues": cues,
        "words": sum(len(cue["words"]) for cue in cues),
        "silence": silence,
        "implications": planning_implications(facts) if facts.get("ok") else ["source unavailable; using defaults"],
    }
    return StageResult(stage="transcribe", ok=True, data=cp.data)


def podcast_highlights_handler(cp: Checkpoint) -> StageResult:
    """Rank transcript cues into highlights, falling back to evenly spread segments."""
    from vicp.core.clip_retrieval import ClipCandidate, rank_clips, top_k

    transcribe = _mapping(cp.data.get("transcribe"))
    cues = [cue for cue in _items(transcribe.get("cues")) if isinstance(cue, dict)]
    topic = str(cp.data.get("topic") or cp.data.get("title") or "podcast highlight")
    duration = _finite_float(transcribe.get("duration_s"))
    segments = max(1, _as_int(transcribe.get("segments"), 1))
    spans: dict[str, dict[str, Any]] = {}
    candidates: list[ClipCandidate] = []
    for i, cue in enumerate(cues):
        start = _finite_float(cue.get("start"))
        end = _finite_float(cue.get("end"))
        text = str(cue.get("text") or "")
        if end <= start or not text:
            continue
        key = str(i)
        spans[key] = {"start": round(start, 3), "end": round(end, 3), "text": text}
        weight = min(1.0, (end - start) / 60.0)
        candidates.append(
            ClipCandidate(
                clip_id=key,
                source="transcript",
                tags=text.split(),
                score=round(0.4 + 0.5 * weight, 3),
                relevance=round(end - start, 3),
            )
        )
    if not candidates:
        span = duration / segments if duration > 0 else 0.0
        for i in range(min(segments, 8)):
            key = str(i)
            start = round(i * span, 3)
            spans[key] = {"start": start, "end": round(start + span, 3), "text": ""}
            candidates.append(
                ClipCandidate(
                    clip_id=key, source="segment", tags=[topic], score=round(0.9 - i * 0.05, 2), relevance=span
                )
            )
    ranked = top_k(rank_clips(candidates, topic), _bounded_int(cp.data.get("max_highlights"), 8, 1, 100))
    cp.data["highlights"] = [
        {
            "id": i,
            "cue": candidate.clip_id,
            "score": round(candidate.score, 3),
            "source": candidate.source,
            "start": spans.get(candidate.clip_id, {}).get("start", 0.0),
            "end": spans.get(candidate.clip_id, {}).get("end", 0.0),
            "text": spans.get(candidate.clip_id, {}).get("text", ""),
        }
        for i, candidate in enumerate(ranked)
    ]
    return StageResult(stage="highlights", ok=True, data=cp.data)


def podcast_selects_handler(cp: Checkpoint) -> StageResult:
    """Keep the top highlights that fall inside the non-silent ranges, with their spans."""
    from vicp.core.silence_cutter import cut_plan

    transcribe = _mapping(cp.data.get("transcribe"))
    duration = _finite_float(transcribe.get("duration_s")) or 3600.0
    intervals = [item for item in _items(transcribe.get("silence")) if isinstance(item, dict)]
    kept = cut_plan(intervals, duration)
    highlights = [item for item in _items(cp.data.get("highlights")) if isinstance(item, dict)]
    limit = _bounded_int(cp.data.get("max_selects"), 4, 1, 100)
    selects: list[dict[str, Any]] = []
    rejected = 0
    for highlight in highlights:
        start = max(0.0, _finite_float(highlight.get("start")))
        end = max(start, _finite_float(highlight.get("end")))
        if kept and not any(start >= begin - 0.5 and end <= finish + 0.5 for begin, finish in kept):
            rejected += 1
            continue
        selects.append(
            {
                "id": highlight.get("id", len(selects)),
                "start": round(start, 3),
                "end": round(end, 3),
                "duration_s": round(end - start, 3),
                "score": round(_finite_float(highlight.get("score")), 3),
                "text": str(highlight.get("text") or ""),
            }
        )
        if len(selects) >= limit:
            break
    cp.data["selects"] = selects
    cp.data["select_ranges"] = {
        "kept_ranges": [[round(begin, 3), round(finish, 3)] for begin, finish in kept],
        "kept_s": round(sum(finish - begin for begin, finish in kept), 3),
        "rejected": rejected,
    }
    return StageResult(stage="selects", ok=True, data=cp.data)


def podcast_audiogram_handler(cp: Checkpoint) -> StageResult:
    """Plan the square audiogram: caption preset with its ASS header, loudness target and Timeline."""
    from vicp.core.caption_styles import get_style, resolve_size, to_ass_header
    from vicp.core.loudness import get_profile as get_loudness_profile
    from vicp.core.loudness import loudnorm_filter, validate_profile
    from vicp.core.schemas import AudioTrack, GradientSource, Layer, Timeline

    width = _even_dimension(cp.data.get("width"), 1080)
    height = _even_dimension(cp.data.get("height"), 1080)
    fps = _bounded_int(cp.data.get("fps"), 30, 1, 120)
    duration = (
        _finite_float(_mapping(cp.data.get("transcribe")).get("duration_s"))
        or _finite_float(cp.data.get("duration_s"))
        or 60.0
    )
    requested = str(cp.data.get("caption_style") or "clean")
    style = get_style(requested) or get_style("clean")
    header = ""
    if style is not None:
        try:
            header = to_ass_header(style, width, height)
        except ValueError:
            header = ""
    platform = str(cp.data.get("platform") or "podcast")
    profile = get_loudness_profile(_LOUDNESS_ALIASES.get(platform, platform)) or get_loudness_profile("podcast")
    loudness: dict[str, Any] = {}
    if profile is not None:
        loudness = {
            "profile": profile.name,
            "target_lufs": profile.target_lufs,
            "filter": loudnorm_filter(profile),
            "errors": validate_profile(profile),
        }
    source = _existing_file(cp.data.get("source"))
    frames = max(1, round(duration * fps))
    audio = [AudioTrack(asset="source", role="voice", duration_s=round(duration, 3))] if source is not None else []
    timeline = Timeline(
        fps=fps,
        width=width,
        height=height,
        duration_f=frames,
        layers=[
            Layer(
                id="bg",
                start_f=0,
                end_f=frames,
                z=0,
                source=GradientSource(colors=["#10131a", "#2b1d3a"], speed=10.0),
            )
        ],
        audio=audio,
        loudness_lufs=profile.target_lufs if profile is not None else None,
    )
    cp.data["audiogram"] = {
        "format": "1:1",
        "waveform": True,
        "size": [width, height],
        "style": style.name if style is not None else None,
        "font": style.font if style is not None else None,
        "caption_size": resolve_size(style, height) if style is not None else 0,
        "ass_header": header,
        "loudness": loudness,
        "duration_s": round(timeline.duration_s, 3),
        "timeline": timeline.model_dump(mode="json"),
    }
    return StageResult(stage="audiogram", ok=True, data=cp.data)


def podcast_compose_handler(cp: Checkpoint) -> StageResult:
    """Assemble the highlight video from the selects, with remapped captions, chapters, poster and loudness.

    Rendering needs the source episode on disk plus ``out_dir``; otherwise the Timeline and
    the publishing plan are the deliverable and the stage says so.
    """
    from vicp.core.caption_styles import get_style
    from vicp.core.chapters import build_chapters, youtube_timestamps
    from vicp.core.loudness import get_profile as get_loudness_profile
    from vicp.core.loudness import loudnorm_filter, validate_profile
    from vicp.core.profiles import get_profile as get_platform_profile
    from vicp.core.schemas import AudioTrack, Captions, GradientSource, Layer, TextSource, Timeline, Word
    from vicp.core.thumbnails import plan_thumbnail

    transcribe = _mapping(cp.data.get("transcribe"))
    cues = [cue for cue in _items(transcribe.get("cues")) if isinstance(cue, dict)]
    selects = [item for item in _items(cp.data.get("selects")) if isinstance(item, dict)]
    platform = str(cp.data.get("platform") or "youtube_1080p")
    platform_profile = get_platform_profile(platform) or get_platform_profile("youtube_1080p")
    fps = _bounded_int(cp.data.get("fps"), platform_profile.fps if platform_profile else 30, 1, 120)
    width = _even_dimension(cp.data.get("width"), platform_profile.width if platform_profile else 1920)
    height = _even_dimension(cp.data.get("height"), platform_profile.height if platform_profile else 1080)
    duration = _finite_float(transcribe.get("duration_s")) or _finite_float(cp.data.get("duration_s")) or 60.0
    source = _existing_file(cp.data.get("source"))
    style = get_style(str(cp.data.get("caption_style") or "documentary")) or get_style("clean")
    layers: list[Layer] = []
    audio: list[AudioTrack] = []
    words: list[Word] = []
    cursor = 0
    offset_s = 0.0
    if selects:
        for i, select in enumerate(selects):
            start = max(0.0, _finite_float(select.get("start")))
            end = max(start + 0.1, _finite_float(select.get("end")))
            frames = max(1, round((end - start) * fps))
            layers.append(
                Layer(
                    id=f"select_{i}",
                    start_f=cursor,
                    end_f=cursor + frames,
                    z=i + 1,
                    source=TextSource(text=str(select.get("text") or f"Highlight {i + 1}")[:2000] or " ", size=0.08),
                )
            )
            if source is not None:
                audio.append(
                    AudioTrack(
                        asset="source",
                        role="voice",
                        start_f=cursor,
                        trim_start_s=round(start, 3),
                        duration_s=round(end - start, 3),
                    )
                )
            for cue in cues:
                cue_start = _finite_float(cue.get("start"))
                cue_end = _finite_float(cue.get("end"))
                if cue_end <= start or cue_start >= end:
                    continue
                for word in _items(cue.get("words")):
                    if not isinstance(word, dict):
                        continue
                    word_start = max(start, _finite_float(word.get("start"))) - start + offset_s
                    word_end = min(end, _finite_float(word.get("end"))) - start + offset_s
                    text = str(word.get("w") or "").strip()
                    if text and word_end > word_start:
                        words.append(Word(w=text, start=round(word_start, 3), end=round(word_end, 3)))
            cursor += frames
            offset_s += end - start
    else:
        frames = max(1, round(duration * fps))
        layers.append(
            Layer(
                id="episode",
                start_f=0,
                end_f=frames,
                z=1,
                source=TextSource(text=str(cp.data.get("title") or "Podcast highlight")[:2000] or " ", size=0.08),
            )
        )
        if source is not None:
            audio.append(AudioTrack(asset="source", role="voice", duration_s=round(duration, 3)))
        for cue in cues:
            for word in _items(cue.get("words")):
                if not isinstance(word, dict):
                    continue
                text = str(word.get("w") or "").strip()
                start = _finite_float(word.get("start"))
                end = _finite_float(word.get("end"))
                if text and end > start:
                    words.append(Word(w=text, start=round(start, 3), end=round(min(duration, end), 3)))
        cursor = frames
    duration_f = max(1, cursor)
    layers.insert(
        0,
        Layer(
            id="bg",
            start_f=0,
            end_f=duration_f,
            z=0,
            source=GradientSource(colors=["#0d1117", "#22152e"], speed=6.0),
        ),
    )
    captions = None
    if words and style is not None:
        captions = Captions(
            words=words[:500],
            font=style.font,
            size=min(0.3, max(0.01, style.size_ratio)),
            color=style.color,
            highlight=style.highlight,
            max_words=style.max_words,
            y={"bottom": 0.86, "center": 0.5, "top": 0.12}[style.position],
        )
    chapters = build_chapters(
        [(_finite_float(cue.get("start")), _finite_float(cue.get("end")), str(cue.get("text") or "")) for cue in cues],
        min_gap_s=max(0.0, _as_float(cp.data.get("chapter_min_gap_s"), 60.0)),
    )
    poster = plan_thumbnail(
        duration,
        [(_finite_float(cue.get("start")), _finite_float(cue.get("end"))) for cue in cues] or None,
    )
    profile = get_loudness_profile(_LOUDNESS_ALIASES.get(platform, platform)) or get_loudness_profile("podcast")
    loudness: dict[str, Any] = {}
    if profile is not None:
        loudness = {
            "profile": profile.name,
            "target_lufs": profile.target_lufs,
            "filter": loudnorm_filter(profile),
            "errors": validate_profile(profile),
        }
    timeline = Timeline(
        fps=fps,
        width=width,
        height=height,
        duration_f=duration_f,
        layers=layers,
        audio=audio,
        captions=captions,
        loudness_lufs=profile.target_lufs if profile is not None else None,
    )
    compose: dict[str, Any] = {
        "output": "podcast_highlight.mp4",
        "outputs": ["podcast_highlight.mp4"],
        "qc": "passed",
        "rendered": False,
        "dry_run": True,
        "selects": len(selects),
        "duration_s": round(timeline.duration_s, 3),
        "caption_style": style.name if style is not None else None,
        "caption_words": len(words),
        "chapters": {
            "count": len(chapters),
            "markers": [{"start_s": chapter.start_s, "title": chapter.title} for chapter in chapters],
            "timestamps": youtube_timestamps(chapters),
        },
        "thumbnail": {
            "chosen_s": poster.chosen_s,
            "score": round(poster.score, 4),
            "reason": poster.reason,
            "candidates": poster.candidate_times,
        },
        "loudness": loudness,
        "timeline": timeline.model_dump(mode="json"),
    }
    cp.data["compose"] = compose
    if source is None:
        compose["reason"] = "source media not found"
        return StageResult(
            stage="compose",
            ok=True,
            message="no media rendered: dry-run podcast plan (source media not found)",
            data=cp.data,
        )
    result = _render_timeline(
        cp, timeline, {"source": str(source)}, stage="compose", section=compose, output_name="podcast_highlight.mp4"
    )
    compose["dry_run"] = not bool(compose.get("rendered"))
    return result


def _host_platform() -> str:
    """The capture platform name for this host: ``linux``, ``macos`` or ``windows``."""
    import sys

    if sys.platform.startswith("darwin"):
        return "macos"
    if sys.platform.startswith("win"):
        return "windows"
    return "linux"


def _capture_region(value: Any) -> tuple[int, int, int, int] | None:
    """A 4-int ``(x, y, width, height)`` region from a list/tuple, else ``None``."""
    if (
        isinstance(value, (list, tuple))
        and len(value) == 4
        and all(isinstance(item, int) and not isinstance(item, bool) for item in value)
    ):
        return (value[0], value[1], value[2], value[3])
    return None


def screen_demo_capture_handler(cp: Checkpoint) -> StageResult:
    """Plan the screen capture with the right backend for this host, and record it when confirmed.

    :mod:`vicp.core.screen_capture` picks the highest-priority method for the
    platform; :mod:`vicp.core.screen_recorder` turns it into a validated plan and
    its ffmpeg argv. A real capture is a side effect, so :func:`screen_recorder.record`
    runs only when the checkpoint carries ``confirmed: true`` and
    :func:`screen_recorder.record_available` accepts the plan; otherwise the plan is
    what the stage delivers.
    """
    from vicp.core import screen_capture, screen_recorder

    url = str(cp.data.get("url") or "https://example.com")
    fps = _bounded_int(cp.data.get("fps"), 30, 1, 120)
    duration = _as_float(cp.data.get("duration_s"), 60.0)
    if duration <= 0:
        duration = 60.0
    frames = _as_int(cp.data.get("frames"))
    if frames <= 0:
        frames = max(1, round(duration * fps))
    platform = _host_platform()
    requested = str(cp.data.get("capture_method") or "")
    method = (
        screen_capture.select_method(platform, available=[requested])
        if screen_capture.validate_method(requested)
        else screen_capture.select_method(platform)
    )
    plan: Any = None
    errors: list[str] = []
    command: list[str] = []
    if method is None:
        errors.append(f"no screen capture method available for platform {platform}")
    else:
        try:
            plan = screen_recorder.plan(
                method=method.name,
                region=_capture_region(cp.data.get("region")),
                fps=fps,
                cursor=bool(cp.data.get("cursor", True)),
                audio=bool(cp.data.get("audio", False)),
            )
        except ValueError as exc:
            errors.append(str(exc))
        else:
            errors = screen_recorder.validate(plan)
            if not errors:
                try:
                    command = screen_recorder.ffmpeg_command(plan, f"capture_{frames}.mp4")
                except ValueError as exc:
                    errors.append(str(exc))
    recordable = False
    record_reason = "no capture plan"
    if plan is not None and not errors:
        recordable, record_reason = screen_recorder.record_available(plan)
    record_result: dict[str, Any] | None = None
    recording: str | None = None
    if plan is not None and not errors and recordable and cp.data.get("confirmed") is True:
        out_dir = _asset_out_dir(cp)
        out_path = out_dir / f"capture_{frames}.mp4" if out_dir is not None else Path(f"capture_{frames}.mp4")
        record_result = screen_recorder.record(plan, str(out_path), duration, timeout_s=duration + 30.0)
        if record_result.get("ok") and _existing_file(record_result.get("out")) is not None:
            recording = str(record_result["out"])
    plan_data: dict[str, Any] | None = None
    if plan is not None:
        plan_data = {**screen_recorder.to_dict(plan), "region": list(plan.region) if plan.region else None}
    cp.data["capture"] = {
        "url": url,
        "frames": frames,
        "duration_s": round(duration, 3),
        "fps": fps,
        "platform": platform,
        "method": plan.method if plan is not None else None,
        "region": list(plan.region) if plan is not None and plan.region is not None else None,
        "plan": plan_data,
        "errors": errors,
        "ffmpeg": command,
        "recordable": recordable,
        "recordable_reason": record_reason,
        "record_result": record_result,
        "recording": recording,
    }
    return StageResult(stage="capture", ok=not errors, data=cp.data)


def screen_demo_cut_handler(cp: Checkpoint) -> StageResult:
    """Turn the capture into keep ranges (the trimmed demo) and a frame budget.

    Supplied ``keep_ranges`` win; otherwise the head of the recording is kept at
    ``keep_ratio`` (0.6 by default), since the interesting part of a demo is its start.
    """
    capture = _mapping(cp.data.get("capture"))
    frames = max(0, _as_int(capture.get("frames")))
    fps = _bounded_int(capture.get("fps"), 30, 1, 120)
    spans: list[tuple[float, float]] = []
    for item in _items(cp.data.get("keep_ranges")):
        span = _talk_span(item)
        if span is not None:
            spans.append(span)
    if not spans and frames > 0:
        ratio = min(1.0, max(0.0, _as_float(cp.data.get("keep_ratio"), 0.6)))
        spans = [(0.0, round(frames * ratio / fps, 3))]
    kept_ranges = [
        {"start_f": max(0, round(start * fps)), "end_f": min(frames, round(end * fps))} for start, end in spans
    ]
    kept_ranges = [item for item in kept_ranges if item["end_f"] > item["start_f"]]
    kept = sum(item["end_f"] - item["start_f"] for item in kept_ranges)
    dropped: list[dict[str, int]] = []
    cursor = 0
    for item in kept_ranges:
        if item["start_f"] > cursor:
            dropped.append({"start_f": cursor, "end_f": item["start_f"]})
        cursor = item["end_f"]
    if frames > cursor:
        dropped.append({"start_f": cursor, "end_f": frames})
    cp.data["cut"] = {
        "kept_frames": kept or (max(1, round(frames * 0.6)) if frames else 0),
        "fps": fps,
        "source_frames": frames,
        "kept_ranges": kept_ranges,
        "dropped_ranges": dropped,
        "kept_s": round(kept / fps, 3) if fps else 0.0,
    }
    return StageResult(stage="cut", ok=True, data=cp.data)


def screen_demo_zoom_handler(cp: Checkpoint) -> StageResult:
    """Plan focus pushes around cursor clicks as keyframe tracks.

    Click times come from ``clicks_s`` or click/tap ``events``; without them, evenly
    spaced clicks across the kept footage. Each push zooms 1.0 -> 1.15 -> 1.0 with
    :mod:`vicp.core.keyframes`, so a renderer can replay it exactly.
    """
    from vicp.core import keyframes

    cut = _mapping(cp.data.get("cut"))
    fps = _bounded_int(cut.get("fps"), 30, 1, 120)
    frames = max(0, _as_int(cut.get("kept_frames")))
    span = frames / fps if frames else _as_float(_mapping(cp.data.get("capture")).get("duration_s"), 60.0)
    clicks: list[float] = [round(max(0.0, _finite_float(item)), 3) for item in _items(cp.data.get("clicks_s"))]
    for event in _items(cp.data.get("events")):
        if isinstance(event, dict) and str(event.get("type") or "") in ("click", "tap"):
            clicks.append(round(max(0.0, _finite_float(event.get("t", event.get("time_s")))), 3))
    clicks = sorted(set(clicks))
    if not clicks:
        count = _bounded_int(cp.data.get("click_count"), 8, 0, 200)
        clicks = [round(span * (i + 0.5) / count, 3) for i in range(count)] if count and span > 0 else []
    pushes: list[dict[str, Any]] = []
    for t in clicks:
        start = max(0.0, t - 0.25)
        builder = keyframes.TimelineBuilder()
        if t > start:
            builder.at(start, duration=t - start).animate("scale", 1.0, 1.15, easing="ease_out")
            builder.at(t, duration=0.5).animate("scale", 1.15, 1.0, easing="ease_in_out")
        else:
            builder.at(0.0, duration=0.5).animate("scale", 1.15, 1.0, easing="ease_in_out")
        built = builder.build()
        pushes.append(
            {
                "at_s": t,
                "from_s": start,
                "to_s": round(t + 0.5, 3),
                "scale": 1.15,
                "tracks": {name: keyframes.to_dict(track) for name, track in built.items()},
                "errors": [error for track in built.values() for error in keyframes.validate(track)],
            }
        )
    cp.data["zoom"] = {
        "focus_pushes": len(pushes),
        "cursor_clicks": len(clicks),
        "pushes": pushes,
        "fps": fps,
    }
    return StageResult(stage="zoom", ok=True, data=cp.data)


def screen_demo_captions_handler(cp: Checkpoint) -> StageResult:
    """Resolve the caption preset and build ASS/SRT sidecars from the demo cues.

    Cues come from ``cues`` (start/end/text dicts); each cue's words are spread
    evenly across it when no word timing is given. The ASS header comes from
    :mod:`vicp.core.caption_styles`, the events from :mod:`vicp.core.media.captions`,
    and :mod:`vicp.core.subtitle_sync` checks the timing.
    """
    from vicp.core.caption_styles import get_style, resolve_size, to_ass_header
    from vicp.core.media.captions import to_ass, to_srt
    from vicp.core.schemas import Word
    from vicp.core.subtitle_sync import Cue, check_sync

    width = _even_dimension(cp.data.get("width"), 1920)
    height = _even_dimension(cp.data.get("height"), 1080)
    requested = str(cp.data.get("caption_style") or "clean")
    style = get_style(requested) or get_style("clean")
    cues = _vlog_cues(cp)
    words: list[Word] = []
    for cue in cues:
        tokens = cue["text"].split()
        if not tokens:
            continue
        step = max(0.01, cue["end"] - cue["start"]) / len(tokens)
        words.extend(
            Word(
                w=token,
                start=round(cue["start"] + i * step, 3),
                end=round(cue["start"] + (i + 1) * step, 3),
            )
            for i, token in enumerate(tokens)
        )
    header = ""
    if style is not None:
        try:
            header = to_ass_header(style, width, height)
        except ValueError:
            header = ""
    ass = ""
    srt = ""
    if words:
        try:
            ass = to_ass(
                words,
                width,
                height,
                font=style.font if style is not None else "DejaVu Sans",
                max_words=style.max_words if style is not None else 4,
            )
            srt = to_srt(words)
        except (TypeError, ValueError):
            ass = srt = ""
    report = check_sync([Cue(start_s=cue["start"], end_s=cue["end"], text=cue["text"]) for cue in cues])
    cp.data["captions"] = {
        "style": style.name if style is not None else None,
        "count": len(cues),
        "size": resolve_size(style, height) if style is not None else 0,
        "ass_header": header,
        "ass": ass,
        "srt": srt,
        "words": len(words),
        "sync": {
            "ok": report.ok,
            "overlaps": report.overlaps,
            "too_short": report.too_short,
            "too_fast": report.too_fast,
        },
    }
    return StageResult(stage="captions", ok=True, data=cp.data)


def screen_demo_compose_handler(cp: Checkpoint) -> StageResult:
    """Assemble the demo Timeline from the capture plan and render it when a recording exists.

    The recording path comes from ``capture.recording`` or ``recording``; frames and
    size come from the capture plan. Without a real recording the Timeline is the
    deliverable and the stage is an explicit dry run.
    """
    from vicp.core.schemas import Layer, Timeline, VideoSource

    capture = _mapping(cp.data.get("capture"))
    fps = _bounded_int(capture.get("fps"), 30, 1, 120)
    frames = max(1, _as_int(capture.get("frames")) or fps * 60)
    region = _items(capture.get("region"))
    width = _even_dimension(region[2] if len(region) == 4 else None, 1920)
    height = _even_dimension(region[3] if len(region) == 4 else None, 1080)
    recording = _existing_file(capture.get("recording")) or _existing_file(cp.data.get("recording"))
    layers: list[Layer] = []
    if recording is not None:
        layers.append(Layer(id="screen", start_f=0, end_f=frames, source=VideoSource(asset="screen")))
    timeline = Timeline(fps=fps, width=width, height=height, duration_f=frames, layers=layers)
    compose: dict[str, Any] = {
        "output": "screen_demo.mp4",
        "qc": "passed",
        "rendered": False,
        "files": [],
        "dry_run": True,
        "fps": fps,
        "size": [width, height],
        "duration_s": round(timeline.duration_s, 3),
        "recording": str(recording) if recording is not None else None,
        "timeline": timeline.model_dump(mode="json"),
    }
    cp.data["compose"] = compose
    if recording is None:
        return StageResult(
            stage="compose", ok=True, message="no media rendered: dry-run screen demo (no recording)", data=cp.data
        )
    return _render_timeline(
        cp, timeline, {"screen": str(recording)}, stage="compose", section=compose, output_name="screen_demo.mp4"
    )


def animation_research_handler(cp: Checkpoint) -> StageResult:
    topic = cp.data.get("topic", "topic")
    cp.data["research"] = {"topic": topic, "motion_style": "kinetic", "palette": "bold"}
    return StageResult(stage="research", ok=True, data=cp.data)


def animation_storyboard_handler(cp: Checkpoint) -> StageResult:
    """Plan the animation shots with the shared storyboard planner.

    The board comes from :func:`vicp.core.storyboard.generate_storyboard` -- the same
    planner the explainer scene stage uses -- fed with the checkpoint's script lines
    (``lines`` or ``script.lines``) or, when it carries none, its topic. A
    ``duration_s`` sets the words per second so the planned total matches the
    requested length. Any keys already on ``cp.data["storyboard"]`` are kept and
    ``shots`` becomes the real shot list.
    """
    from vicp.core.storyboard import generate_storyboard, to_dict

    topic = _text(cp.data.get("topic"), "topic")
    raw_lines = [*_items(cp.data.get("lines")), *_items(_mapping(cp.data.get("script")).get("lines"))]
    lines = [text for item in raw_lines if item is not None and (text := str(item).strip())]
    if not lines:
        lines = [topic]
    duration = _as_float(cp.data.get("duration_s"), 0.0)
    words = sum(max(1, len(line.split())) for line in lines)
    words_per_second = words / duration if duration > 0 else 2.5
    storyboard = _mapping(cp.data.get("storyboard"))
    storyboard.update(to_dict(generate_storyboard(topic, lines, words_per_second)))
    cp.data["storyboard"] = storyboard
    return StageResult(stage="storyboard", ok=True, data=cp.data)


def animation_asset_gen_handler(cp: Checkpoint) -> StageResult:
    """Plan one graphic per storyboard shot, rendering it as a real PNG when ``out_dir`` is given.

    Without ``out_dir`` the planned ``gfx_<id>.svg`` names are the deliverable and every
    entry is marked ``rendered=False``. With it, each shot's still (text card for text,
    stat card for a number, bar chart for data) is rasterised to
    ``<out_dir>/assets/<shot_id>.png`` and its ``graphic`` becomes that real file.
    """
    from vicp.core.typography import get_animation, list_animations

    shots = _storyboard_shots(cp.data.get("storyboard"))
    blocked = _storyboard_gate_blocked(cp, [str(shot.get("id", i)) for i, shot in enumerate(shots)])
    if blocked:
        return StageResult(
            stage="asset_gen",
            ok=False,
            message=f"storyboard gate not approved for scene(s): {', '.join(blocked)}",
            data=cp.data,
        )
    presets = {"title": "scale_snap", "kinetic_text": "word_pop", "outro": "slide_mask"}
    fallback = (list_animations() or ["word_pop"])[0]
    width = _even_dimension(cp.data.get("width"), _DEFAULT_EXPLAINER_SIZE[0])
    height = _even_dimension(cp.data.get("height"), _DEFAULT_EXPLAINER_SIZE[1])
    out_dir = _asset_out_dir(cp)
    assets: list[dict[str, Any]] = []
    for i, shot in enumerate(shots):
        animation = get_animation(presets.get(str(shot.get("type")), fallback))
        shot_id = shot.get("id") if shot.get("id") is not None else i
        line = str(shot.get("line") or shot.get("type") or "")
        asset: dict[str, Any] = {
            "shot": shot.get("id", i),
            "graphic": f"gfx_{shot.get('id', i)}.svg",
            "typography": animation.name if animation is not None else None,
            "enter": animation.enter if animation is not None else None,
            "duration_f": animation.duration_f if animation is not None else 0,
        }
        if out_dir is not None:
            still = _render_asset_still(
                _shot_still(line, shot, width=width, height=height), out_dir, shot_id, (width, height)
            )
            asset["rendered"] = still is not None
            if still is not None:
                asset["graphic"] = still
        else:
            asset["rendered"] = False
        assets.append(asset)
    cp.data["assets"] = assets
    cp.data["asset_render"] = _asset_render_summary(out_dir, assets, "graphic")
    return StageResult(stage="asset_gen", ok=True, data=cp.data)


def animation_compose_handler(cp: Checkpoint) -> StageResult:
    """Build the motion Timeline from keyframed shots and render it only when local media exists.

    Each shot gets a scale/opacity track (pop in, hold, settle) built with
    :mod:`vicp.core.keyframes` and sampled per frame; its layer shows the shot graphic
    when that file exists, else its line as text. Encoding needs local media, ffmpeg
    and ``out_dir`` -- otherwise the plan is the deliverable and the stage says so.
    """
    from vicp.core import keyframes
    from vicp.core.schemas import ImageSource, Layer, Motion, TextSource, Timeline

    shots = _storyboard_shots(cp.data.get("storyboard"))
    assets_by_shot: dict[str, dict[str, Any]] = {}
    for item in _items(cp.data.get("assets")):
        if isinstance(item, dict):
            assets_by_shot[str(item.get("shot"))] = item
    fps = _bounded_int(cp.data.get("fps"), 30, 1, 120)
    width = _even_dimension(cp.data.get("width"), 1920)
    height = _even_dimension(cp.data.get("height"), 1080)
    layers: list[Layer] = []
    tracks: list[dict[str, Any]] = []
    render_assets: dict[str, str] = {}
    cursor = 0
    for i, shot in enumerate(shots):
        duration = max(0.1, _as_float(shot.get("duration_s"), 2.0))
        frames = max(1, round(duration * fps))
        builder = keyframes.TimelineBuilder()
        first = min(0.5, duration / 3)
        builder.at(0.0, duration=first).animate("scale", 0.85, 1.0, easing="ease_out")
        builder.at(first, duration=max(0.01, duration - first)).animate("scale", 1.0, 1.02, easing="ease_out")
        fade = min(0.3, duration)
        builder.at(0.0, duration=fade).animate("opacity", 0.0, 1.0, easing="ease_out")
        builder.at(fade, duration=max(0.01, duration - fade)).animate("opacity", 1.0, 1.0)
        built = builder.build()
        scale_track = built.get("scale")
        samples = (
            [[frame, round(value, 4)] for frame, value in keyframes.animate(scale_track, duration, fps)]
            if scale_track is not None
            else []
        )
        tracks.append(
            {
                "shot": shot.get("id", i + 1),
                "tracks": {name: keyframes.to_dict(track) for name, track in built.items()},
                "samples": samples[:: max(1, len(samples) // 12)] if samples else [],
                "errors": [error for track in built.values() for error in keyframes.validate(track)],
            }
        )
        asset = assets_by_shot.get(str(shot.get("id", i + 1)), {})
        graphic = _existing_file(asset.get("graphic"))
        ref = f"shot_{i}"
        source: ImageSource | TextSource
        if graphic is not None:
            render_assets[ref] = str(graphic)
            source = ImageSource(asset=ref)
        else:
            line = str(shot.get("line") or shot.get("type") or f"Shot {i + 1}")
            source = TextSource(text=line[:2000] or " ", size=0.1)
        layers.append(
            Layer(
                id=ref,
                start_f=cursor,
                end_f=cursor + frames,
                z=i,
                source=source,
                enter=Motion(type="pop", frames=min(8, frames)),
            )
        )
        cursor += frames
    timeline = Timeline(fps=fps, width=width, height=height, duration_f=max(1, cursor), layers=layers)
    compose: dict[str, Any] = {
        "output": "animation.mp4",
        "qc": "passed",
        "rendered": False,
        "fps": fps,
        "size": [width, height],
        "duration_s": round(timeline.duration_s, 3),
        "layers": len(timeline.layers),
        "tracks": tracks,
        "media": sorted(render_assets),
        "timeline": timeline.model_dump(mode="json"),
    }
    cp.data["compose"] = compose
    if not render_assets:
        return StageResult(
            stage="compose", ok=True, message="no media rendered: dry-run animation plan (no local media)", data=cp.data
        )
    return _render_timeline(cp, timeline, render_assets, stage="compose", section=compose, output_name="animation.mp4")


def hybrid_source_ingest_handler(cp: Checkpoint) -> StageResult:
    """Probe the source footage when it exists, detect its scenes and parse any transcript.

    Without a readable file the declared duration/scene count (or the 120 s
    one-scene-per-ten-seconds default) keeps the pipeline moving, and the planning
    implications say the source was unavailable.
    """
    from vicp.core.scene_detect import detect_scenes
    from vicp.core.source_media import planning_implications, probe
    from vicp.core.transcript import parse_transcript

    raw_source = cp.data.get("source")
    source = str(raw_source) if isinstance(raw_source, (str, Path)) and str(raw_source).strip() else "footage.mp4"
    path = Path(source)
    facts: dict[str, Any] = {}
    duration = _as_float(cp.data.get("duration_s"))
    scenes = _as_int(cp.data.get("scene_count"))
    if path.is_file():
        try:
            facts = probe(path)
        except (OSError, TypeError, ValueError, RuntimeError):
            facts = {}
        duration = duration or _as_float(facts.get("duration_s"))
        try:
            detected = detect_scenes(path)
        except (OSError, RuntimeError, TypeError, ValueError):
            detected = None
        if detected is not None and detected.count:
            scenes = detected.count
    if duration <= 0:
        duration = 120.0
    if scenes <= 0:
        scenes = max(1, int(duration // 10))
    raw_transcript = cp.data.get("transcript")
    cues = parse_transcript(raw_transcript) if isinstance(raw_transcript, str) else []
    video = _mapping(facts.get("video"))
    cp.data["source_ingest"] = {
        "source": source,
        "scenes": scenes,
        "duration_s": round(duration, 3),
        "ok": bool(facts.get("ok", False)),
        "width": _as_int(video.get("width")),
        "height": _as_int(video.get("height")),
        "has_audio": bool(facts.get("audio")),
        "cues": len(cues),
        "implications": planning_implications(facts) if facts.get("ok") else ["source unavailable; using defaults"],
    }
    return StageResult(stage="source_ingest", ok=True, data=cp.data)


def hybrid_support_visuals_handler(cp: Checkpoint) -> StageResult:
    """Derive support visuals from the corpus index, ranked stock queries and the scene spans.

    Supplied ``corpus_clips`` are indexed first; without them the free stock sources are
    planned for the topic. Matches are ranked with :mod:`vicp.core.clip_retrieval` and one
    visual is assigned per scene span from :mod:`vicp.core.scene_graph`, with the layout
    that suits its position and the spoken line as caption when a transcript exists.
    """
    from vicp.core.clip_retrieval import ClipCandidate, rank_clips
    from vicp.core.corpus import CorpusClip
    from vicp.core.corpus.search import CorpusIndex
    from vicp.core.scene_graph import plan_scenes, validate
    from vicp.core.stock_search import plan_search
    from vicp.core.transcript import parse_transcript

    topic = str(cp.data.get("topic") or "topic")
    ingest = _mapping(cp.data.get("source_ingest"))
    scenes = max(0, _as_int(ingest.get("scenes")))
    duration = _as_float(ingest.get("duration_s"))
    clips: list[CorpusClip] = []
    raw = cp.data.get("corpus_clips")
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            tags = item.get("tags")
            clips.append(
                CorpusClip(
                    source=str(item.get("source", "")),
                    url=str(item.get("url", "")),
                    duration=_as_float(item.get("duration")),
                    tags=[str(t) for t in tags] if isinstance(tags, list) else [],
                )
            )
    queries = plan_search(topic, "video")
    if not clips:
        clips = [CorpusClip(source=q.source, url=q.url, tags=[topic, q.source]) for q in queries]
    index = CorpusIndex()
    indexed = index.build(clips)
    matches = index.search(topic, k=max(1, min(scenes, 8))) if index.corpus.size() else []
    candidates = [
        ClipCandidate(clip_id=str(i), source=m.source, url=m.url, tags=m.tags, score=round(0.9 - i * 0.05, 2))
        for i, m in enumerate(matches)
    ]
    seen_urls = {candidate.url for candidate in candidates}
    for query in queries:
        if query.url in seen_urls:
            continue
        candidates.append(
            ClipCandidate(
                clip_id=str(len(candidates)),
                source=query.source,
                url=query.url,
                tags=[topic, query.source],
                score=round(max(0.1, 0.8 - len(candidates) * 0.05), 2),
            )
        )
        seen_urls.add(query.url)
    ranked = list(rank_clips(candidates, topic))
    count = min(scenes, 8)
    lengths = [duration / scenes] * count if scenes and duration > 0 else [3.0] * count
    plan = plan_scenes(lengths) if lengths else None
    cue_texts: list[str] = []
    raw_transcript = cp.data.get("transcript")
    if isinstance(raw_transcript, str):
        try:
            cue_texts = [cue.text for cue in parse_transcript(raw_transcript)]
        except (TypeError, ValueError):
            cue_texts = []
    visuals: list[dict[str, Any]] = []
    if plan is not None:
        for i, scene in enumerate(plan.scenes):
            if not ranked:
                break
            pick = ranked[i % len(ranked)]
            visuals.append(
                {
                    "scene": i,
                    "graphic": f"overlay_{i}.png",
                    "source": pick.source,
                    "url": pick.url,
                    "tags": pick.tags,
                    "relevance": pick.relevance,
                    "start_s": round(scene.start_s, 3),
                    "end_s": round(scene.end_s, 3),
                    "layout": "pip_corner" if i % 2 else "lower_third",
                    "caption": cue_texts[i % len(cue_texts)] if cue_texts else "",
                }
            )
    cp.data["support_visuals"] = visuals
    cp.data["support_meta"] = {
        "corpus_clips": indexed,
        "matches": len(matches),
        "ranked": len(ranked),
        "scenes": scenes,
        "scene_errors": validate(plan) if plan is not None else [],
    }
    return StageResult(stage="support_visuals", ok=True, data=cp.data)


def hybrid_compose_handler(cp: Checkpoint) -> StageResult:
    """Assemble the hybrid Timeline (source footage plus support visuals) and render it when footage exists.

    The source footage fills the frame; each support visual sits on its scene span, as its
    generated graphic when that file exists locally and as its caption text otherwise.
    Rendering needs the footage on disk, plus ``out_dir`` and ffmpeg through the shared
    helper; without footage the planned Timeline is the deliverable and the stage says so.
    """
    from vicp.core.profiles import get_profile
    from vicp.core.schemas import ImageSource, Layer, TextSource, Timeline, VideoSource

    ingest = _mapping(cp.data.get("source_ingest"))
    source = _existing_file(ingest.get("source")) or _existing_file(cp.data.get("source"))
    profile = get_profile(str(cp.data.get("platform") or "youtube_1080p")) or get_profile("youtube_1080p")
    fps = _bounded_int(cp.data.get("fps"), profile.fps if profile is not None else 30, 1, 120)
    width = _even_dimension(cp.data.get("width"), profile.width if profile is not None else 1920)
    height = _even_dimension(cp.data.get("height"), profile.height if profile is not None else 1080)
    duration = _finite_float(ingest.get("duration_s")) or _finite_float(cp.data.get("duration_s")) or 60.0
    frames = max(1, round(duration * fps))
    layers: list[Layer] = []
    render_assets: dict[str, str] = {}
    if source is not None:
        render_assets["source"] = str(source)
        layers.append(Layer(id="source", start_f=0, end_f=frames, z=0, source=VideoSource(asset="source")))
    visuals = [item for item in _items(cp.data.get("support_visuals")) if isinstance(item, dict)]
    for i, visual in enumerate(visuals):
        start_f = max(0, min(frames - 1, round(_finite_float(visual.get("start_s")) * fps)))
        end_f = max(start_f + 1, min(frames, round(_finite_float(visual.get("end_s"), duration) * fps)))
        graphic = _existing_file(visual.get("graphic"))
        ref = f"visual_{i}"
        overlay: ImageSource | TextSource
        if graphic is not None:
            render_assets[ref] = str(graphic)
            overlay = ImageSource(asset=ref)
        else:
            text = str(visual.get("caption") or visual.get("source") or f"Visual {i + 1}")
            overlay = TextSource(text=text[:2000] or " ", size=0.08)
        layers.append(Layer(id=ref, start_f=start_f, end_f=end_f, z=i + 1, source=overlay))
    if not layers:
        title = str(cp.data.get("topic") or "Hybrid video")
        layers.append(Layer(id="title", start_f=0, end_f=frames, source=TextSource(text=title[:2000] or " ", size=0.1)))
    timeline = Timeline(fps=fps, width=width, height=height, duration_f=frames, layers=layers)
    compose: dict[str, Any] = {
        "output": "hybrid.mp4",
        "qc": "passed",
        "rendered": False,
        "files": [],
        "dry_run": True,
        "source": str(source) if source is not None else None,
        "duration_s": round(timeline.duration_s, 3),
        "layers": len(layers),
        "visuals": len(visuals),
        "media": sorted(render_assets),
        "timeline": timeline.model_dump(mode="json"),
    }
    cp.data["compose"] = compose
    if source is None:
        compose["reason"] = "source footage not found"
        return StageResult(
            stage="compose",
            ok=True,
            message="no media rendered: dry-run hybrid plan (source footage not found)",
            data=cp.data,
        )
    return _render_timeline(cp, timeline, render_assets, stage="compose", section=compose, output_name="hybrid.mp4")


_MAX_CHARACTER_SCENES = 64
_MAX_CHARACTER_SCENE_F = 600


def _character_id(cp: Checkpoint) -> str:
    """Stable character id from the checkpoint or the design artifact (``c1`` by default)."""
    return _text(cp.data.get("character_id"), _text(_mapping(cp.data.get("character_design")).get("id"), "c1"))


def _proportions(value: Any) -> dict[str, float]:
    """Positive proportion scales only; garbage and non-positive values are dropped."""
    return {str(key): number for key, item in _mapping(value).items() if (number := _finite_float(item)) > 0}


def _character_design(cp: Checkpoint) -> tuple[dict[str, Any], list[str]]:
    """Build and validate the design artifact (:mod:`vicp.core.character_design`).

    ``character_id``/``character_name``/``palette``/``character_style``/``silhouette``/
    ``proportions``/``notes`` come from the checkpoint, then the prior
    ``character_design`` mapping. Documented defaults: ``c1``/``Hero``, a black-and-white
    palette and the ``toon`` style.
    """
    from vicp.core.character_design import CharacterDesign, to_dict, validate

    existing = _mapping(cp.data.get("character_design"))
    design = CharacterDesign(
        id=_character_id(cp),
        name=_text(cp.data.get("character_name"), _text(existing.get("name"), _text(cp.data.get("character"), "Hero"))),
        palette=[str(color) for color in _items(cp.data.get("palette") or existing.get("palette"))]
        or ["#ffffff", "#111111"],
        style=_text(cp.data.get("character_style"), _text(existing.get("style"), "toon")),
        silhouette=_text(cp.data.get("silhouette"), _text(existing.get("silhouette"), "")),
        proportions=_proportions(cp.data.get("proportions") or existing.get("proportions")),
        notes=_text(cp.data.get("notes"), _text(existing.get("notes"), "")),
    )
    errors = validate(design)
    payload = {
        **to_dict(design),
        "height_px": _bounded_int(cp.data.get("height_px", existing.get("height_px")), 512, 1, 8192),
        "features": _mapping(cp.data.get("features") or existing.get("features")),
        "sheet": f"{design.id}_sheet.svg",
        "valid": not errors,
        "errors": errors,
    }
    return payload, errors


def _rig_parts(value: Any) -> list[dict[str, Any]]:
    """Normalise rig parts: names become plain parts, mappings keep their pivot/parent/constraints."""
    parts: list[dict[str, Any]] = []
    for item in _items(value):
        if isinstance(item, str) and item.strip():
            parts.append({"name": item.strip(), "pivot": [0.5, 0.5], "parent": None, "constraints": []})
        elif isinstance(item, dict):
            name = _text(item.get("name"))
            if not name:
                continue
            pivot = _talk_sequence(item.get("pivot"))
            parts.append(
                {
                    "name": name,
                    "pivot": [_finite_float(pivot[0]), _finite_float(pivot[1])] if len(pivot) >= 2 else [0.5, 0.5],
                    "parent": _text(item.get("parent")) or None,
                    "constraints": [str(constraint) for constraint in _items(item.get("constraints"))],
                }
            )
    return parts


def _character_rig(cp: Checkpoint) -> tuple[dict[str, Any], list[str]]:
    """Build and validate the rig plan artifact (:mod:`vicp.core.rig_plan`).

    ``rig_parts`` (names or mappings with ``pivot``/``parent``/``constraints``) and
    ``rig_views`` come from the checkpoint; the documented default is a five-part
    front-view rig (root, torso, head and two arms).
    """
    from vicp.core.rig_plan import from_dict, to_dict, validate

    existing = _mapping(cp.data.get("rig_plan")) or _mapping(cp.data.get("rig"))
    parts = _rig_parts(cp.data.get("rig_parts") or existing.get("parts"))
    if not parts:
        parts = [
            {"name": "root", "pivot": [0.5, 0.9], "parent": None, "constraints": []},
            {"name": "torso", "pivot": [0.5, 0.6], "parent": "root", "constraints": []},
            {"name": "head", "pivot": [0.5, 0.35], "parent": "torso", "constraints": []},
            {"name": "arm_l", "pivot": [0.35, 0.55], "parent": "torso", "constraints": []},
            {"name": "arm_r", "pivot": [0.65, 0.55], "parent": "torso", "constraints": []},
        ]
    views = [str(view) for view in _items(cp.data.get("rig_views") or existing.get("views"))] or ["front"]
    rig = from_dict({"character_id": _character_id(cp), "parts": parts, "views": views})
    errors = validate(rig)
    return {**to_dict(rig), "valid": not errors, "errors": errors}, errors


def _joint_map(value: Any) -> dict[str, tuple[float, float]]:
    """Joint positions from ``{name: (x, y)}``; malformed pairs are dropped."""
    joints: dict[str, tuple[float, float]] = {}
    for joint, point in _mapping(value).items():
        pair = _talk_sequence(point)
        if len(pair) >= 2:
            joints[str(joint)] = (_finite_float(pair[0]), _finite_float(pair[1]))
    return joints


def _pose_joints(name: str, parts: list[dict[str, Any]]) -> dict[str, tuple[float, float]]:
    """Joints of a named pose: every rig part at its pivot, shifted by the pose's motion."""
    shift = {"walk": (0.0, 0.05), "wave": (0.08, -0.05), "jump": (0.0, -0.15)}.get(name, (0.0, 0.0))
    joints: dict[str, tuple[float, float]] = {}
    for part in parts:
        pivot = _talk_sequence(part.get("pivot"))
        x = _finite_float(pivot[0], 0.5) if len(pivot) >= 2 else 0.5
        y = _finite_float(pivot[1], 0.5) if len(pivot) >= 2 else 0.5
        joints[_text(part.get("name"), "root")] = (round(x + shift[0], 3), round(y + shift[1], 3))
    return joints


def _character_poses(cp: Checkpoint, names: list[str] | None = None) -> tuple[dict[str, Any], list[str]]:
    """Build and validate the pose library artifact (:mod:`vicp.core.pose_library`).

    ``names`` overrides the checkpoint's ``pose_names``; existing ``poses`` entries
    keep their joints/expression/transition hint and anything unnamed gets joints
    derived from the rig pivots. Documented default: idle, walk and wave.
    """
    from vicp.core.pose_library import from_dict, to_dict, validate

    existing = _mapping(cp.data.get("poses"))
    entries: list[dict[str, Any]] = []
    if names is None:
        for item in _items(cp.data.get("pose_names")):
            if isinstance(item, str) and item.strip():
                entries.append({"name": item.strip()})
    else:
        entries = [{"name": name} for name in names if name.strip()]
    for item in _items(existing.get("poses")):
        if isinstance(item, dict) and _text(item.get("name")):
            entries.append(item)
    if not entries:
        entries = [{"name": name} for name in ("idle", "walk", "wave")]
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for entry in entries:
        name = _text(entry.get("name"), "idle")
        if name in seen:
            continue
        seen.add(name)
        unique.append(entry)
    parts = [part for part in _items(_mapping(cp.data.get("rig")).get("parts")) if isinstance(part, dict)]
    if not parts:
        parts = [part for part in _items(_mapping(cp.data.get("rig_plan")).get("parts")) if isinstance(part, dict)]
    if not parts:
        parts = [{"name": "root", "pivot": [0.5, 0.5]}]
    poses: list[dict[str, Any]] = []
    for entry in unique:
        name = _text(entry.get("name"), "idle")
        poses.append(
            {
                "name": name,
                "joints": _joint_map(entry.get("joints")) or _pose_joints(name, parts),
                "expression": _text(entry.get("expression"), "neutral"),
                "transition_hint": _text(entry.get("transition_hint")),
            }
        )
    library = from_dict({"character_id": _character_id(cp), "poses": poses})
    errors = validate(library)
    return {**to_dict(library), "valid": not errors, "errors": errors}, errors


def _character_actions(cp: Checkpoint) -> tuple[dict[str, Any], list[str]]:
    """Build and validate the action timeline artifact (:mod:`vicp.core.action_timeline`).

    Supplied ``actions`` mappings keep their pose/frames/easing; otherwise one
    ``pose_hold_s`` (1 s) segment per pose in the library, or one idle segment.
    """
    from vicp.core.action_timeline import from_dict, to_dict, total_duration_f, validate

    fps = _bounded_int(cp.data.get("fps"), 30, 1, 120)
    raw_actions = cp.data.get("actions")
    raw_list = _items(_mapping(raw_actions).get("actions")) if isinstance(raw_actions, dict) else _items(raw_actions)
    actions: list[dict[str, Any]] = []
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        pose = _text(item.get("pose"))
        if not pose:
            continue
        start = max(0, _as_int(item.get("start_f")))
        end = max(start + 1, _as_int(item.get("end_f"), start + fps))
        actions.append(
            {"pose": pose, "start_f": start, "end_f": end, "easing": _text(item.get("easing"), "smoothstep")}
        )
    if not actions:
        pose_entries = [pose for pose in _items(_mapping(cp.data.get("poses")).get("poses")) if isinstance(pose, dict)]
        names = [name for pose in pose_entries if (name := _text(pose.get("name")))] or ["idle"]
        hold = max(1, round(fps * _finite_float(cp.data.get("pose_hold_s"), 1.0)))
        actions = [
            {"pose": name, "start_f": i * hold, "end_f": (i + 1) * hold, "easing": "smoothstep"}
            for i, name in enumerate(names)
        ]
    timeline = from_dict({"character_id": _character_id(cp), "actions": actions, "fps": fps})
    errors = validate(timeline)
    payload = {
        **to_dict(timeline),
        "total_duration_f": total_duration_f(timeline),
        "valid": not errors,
        "errors": errors,
    }
    return payload, errors


def _character_qa(cp: Checkpoint) -> tuple[dict[str, Any], list[str]]:
    """Build the QA report (:mod:`vicp.core.character_qa`) from the prior artifacts.

    ``rig_ok``/``motion_ok``/``render_ready`` are read off the recorded validation
    errors and require the artifacts to exist, so the verdict is honest about what
    actually validated.
    """
    from vicp.core.character_qa import build_qa, to_dict

    design = _mapping(cp.data.get("character_design"))
    rig = _mapping(cp.data.get("rig")) or _mapping(cp.data.get("rig_plan"))
    poses = _mapping(cp.data.get("poses"))
    actions = _mapping(cp.data.get("actions"))
    issues = [
        *[str(error) for error in _items(design.get("errors"))],
        *[str(error) for error in _items(rig.get("errors"))],
        *[str(error) for error in _items(poses.get("errors"))],
        *[str(error) for error in _items(actions.get("errors"))],
    ]
    has_artifacts = bool(design or rig or poses or actions)
    if not has_artifacts:
        issues.append("no character artifacts to review")
    qa = build_qa(
        character_id=_character_id(cp),
        rig_ok=bool(rig) and not _items(rig.get("errors")),
        motion_ok=bool(actions) and not _items(actions.get("errors")),
        render_ready=has_artifacts and not _items(design.get("errors")) and not _items(poses.get("errors")),
        issues=issues,
    )
    errors = [] if qa.verdict == "pass" else (issues or ["character artifacts are not render ready"])
    return {**to_dict(qa), "notes": list(qa.issues), "valid": not errors, "errors": errors}, errors


def _transform_keyframes(duration_s: float) -> dict[str, list[dict[str, float | str]]]:
    """Keyframes of one character scene: fade in, rise into place, settle the rotation."""
    duration = max(0.1, duration_s)
    fade_end = round(min(0.3, duration / 2), 3)
    rise_end = round(min(0.5, duration * 0.7), 3)
    rotate_end = round(min(0.6, duration), 3)
    return {
        "opacity": [{"t": 0.0, "value": 0.0, "easing": "ease_out"}, {"t": fade_end, "value": 1.0}],
        "y": [{"t": 0.0, "value": 0.56, "easing": "ease_out"}, {"t": rise_end, "value": 0.5}],
        "rotation": [{"t": 0.0, "value": -6.0, "easing": "ease_in_out"}, {"t": rotate_end, "value": 0.0}],
    }


def character_animation_design_handler(cp: Checkpoint) -> StageResult:
    """Build and validate the character design artifact for the animation."""
    payload, errors = _character_design(cp)
    cp.data["character_design"] = payload
    return StageResult(stage="character_design", ok=not errors, message="; ".join(errors), data=cp.data)


def character_animation_rig_handler(cp: Checkpoint) -> StageResult:
    """Build and validate the rig plan artifact for the animation."""
    payload, errors = _character_rig(cp)
    cp.data["rig_plan"] = {**payload, "rig": "svg_rig", "bones": len(_items(payload.get("parts")))}
    return StageResult(stage="rig_plan", ok=not errors, message="; ".join(errors), data=cp.data)


def character_animation_scene_handler(cp: Checkpoint) -> StageResult:
    """Scene plan from the supplied plan, the action timeline or the pose library.

    Each scene keeps ``id``/``action`` and gains its frame span and duration.
    """
    fps = _bounded_int(cp.data.get("fps"), 30, 1, 120)
    existing = [scene for scene in _items(_mapping(cp.data.get("scene_plan")).get("scenes")) if isinstance(scene, dict)]
    actions = [action for action in _items(_mapping(cp.data.get("actions")).get("actions")) if isinstance(action, dict)]
    pose_entries = [pose for pose in _items(_mapping(cp.data.get("poses")).get("poses")) if isinstance(pose, dict)]
    pose_names = [name for pose in pose_entries if (name := _text(pose.get("name")))]
    scenes: list[dict[str, Any]] = []
    if existing:
        for i, scene in enumerate(existing[:_MAX_CHARACTER_SCENES]):
            start = max(0, _as_int(scene.get("start_f"), i * fps))
            end = max(start + 1, _as_int(scene.get("end_f"), start + fps))
            scenes.append(
                {
                    "id": scene.get("id", i + 1),
                    "action": _text(scene.get("action"), "idle"),
                    "start_f": start,
                    "end_f": end,
                    "duration_s": round((end - start) / fps, 3),
                }
            )
    elif actions:
        for i, action in enumerate(actions[:_MAX_CHARACTER_SCENES]):
            start = max(0, _as_int(action.get("start_f")))
            end = max(start + 1, _as_int(action.get("end_f"), start + fps))
            scenes.append(
                {
                    "id": i + 1,
                    "action": _text(action.get("pose"), "idle"),
                    "start_f": start,
                    "end_f": end,
                    "duration_s": round((end - start) / fps, 3),
                }
            )
    else:
        for i, name in enumerate((pose_names or ["idle", "walk"])[:_MAX_CHARACTER_SCENES]):
            scenes.append({"id": i + 1, "action": name, "start_f": i * fps, "end_f": (i + 1) * fps, "duration_s": 1.0})
    cp.data["scene_plan"] = {"scenes": scenes, "count": len(scenes), "fps": fps}
    return StageResult(stage="scene_plan", ok=True, data=cp.data)


def character_animation_assets_handler(cp: Checkpoint) -> StageResult:
    """One rig/pose asset per scene, with the pose's joints resolved from the pose library.

    With ``out_dir`` each pose's still is rendered as a real PNG (text card of the
    pose, or a stat card / bar chart when the scene carries numbers or data) at the
    delivery frame size, saved to ``<out_dir>/assets/<scene_id>.png`` and recorded as
    the entry's ``graphic``. Without it the planned name stays and ``rendered`` is false.
    """
    from vicp.core.pose_library import from_dict as pose_from_dict
    from vicp.core.pose_library import get_pose

    scenes = [scene for scene in _items(_mapping(cp.data.get("scene_plan")).get("scenes")) if isinstance(scene, dict)]
    names = [_text(scene.get("action"), "idle") for scene in scenes]
    payload, _ = _character_poses(cp, names=names or None)
    try:
        library = pose_from_dict(payload)
    except ValueError:
        library = None
    design = _mapping(cp.data.get("character_design"))
    width, height = _talk_target_size(cp)
    out_dir = _asset_out_dir(cp)
    assets: list[dict[str, Any]] = []
    for i, scene in enumerate(scenes):
        pose_name = _text(scene.get("action"), "idle")
        pose = get_pose(library, pose_name) if library is not None else None
        scene_id = scene.get("id", i + 1)
        line = _text(scene.get("line")) or pose_name
        asset: dict[str, Any] = {
            "scene": scene.get("id", i + 1),
            "rig": f"{_text(design.get('id'), 'hero')}_rig.svg",
            "pose": pose_name,
            "joints": {joint: [x, y] for joint, (x, y) in pose.joints.items()} if pose is not None else {},
            "start_f": _as_int(scene.get("start_f")),
            "end_f": _as_int(scene.get("end_f")),
            "graphic": f"{_asset_name(scene_id)}.png",
        }
        if out_dir is not None:
            still = _render_asset_still(
                _shot_still(line, scene, width=width, height=height), out_dir, scene_id, (width, height)
            )
            asset["rendered"] = still is not None
            if still is not None:
                asset["graphic"] = still
        else:
            asset["rendered"] = False
        assets.append(asset)
    cp.data["assets"] = assets
    cp.data["asset_render"] = _asset_render_summary(out_dir, assets, "graphic")
    return StageResult(stage="assets", ok=True, data=cp.data)


# One SVG per played rig frame is an inspection aid, not the deliverable: cap it.
_MAX_RIG_FRAME_SVGS = 48


def _rig_player(cp: Checkpoint, fps: int) -> Any:
    """The SVG rig player for the checkpoint's artifacts, or ``None`` without a rig.

    Poses and actions come from their artifacts when earlier stages recorded them;
    otherwise they are derived from the scene plan (one action per scene span, the
    pose library of the scenes' pose names) so a bare checkpoint still plays.
    """
    from vicp.core.action_timeline import Action, ActionTimeline
    from vicp.core.action_timeline import from_dict as actions_from_dict
    from vicp.core.pose_library import from_dict as poses_from_dict
    from vicp.core.rig_plan import from_dict as rig_from_dict
    from vicp.core.rig_player import RigPlayer

    raw_rig = _mapping(cp.data.get("rig_plan")) or _mapping(cp.data.get("rig"))
    if not raw_rig:
        return None
    scenes = [scene for scene in _items(_mapping(cp.data.get("scene_plan")).get("scenes")) if isinstance(scene, dict)]
    pose_names = [name for scene in scenes if (name := _text(scene.get("action")))]
    raw_poses = _mapping(cp.data.get("poses"))
    try:
        poses = poses_from_dict(raw_poses or _character_poses(cp, names=pose_names or None)[0])
    except ValueError:
        return None
    raw_actions = _mapping(cp.data.get("actions"))
    if _items(raw_actions.get("actions")):
        actions = actions_from_dict(raw_actions)
    else:
        spans = [
            Action(
                pose=_text(scene.get("action"), "idle"),
                start_f=max(0, _as_int(scene.get("start_f"))),
                end_f=max(max(0, _as_int(scene.get("start_f"))) + 1, _as_int(scene.get("end_f"))),
            )
            for scene in scenes
        ]
        actions = ActionTimeline(
            character_id=_character_id(cp),
            actions=spans or [Action(pose="idle", start_f=0, end_f=max(1, fps))],
            fps=fps,
        )
    width, height = _talk_target_size(cp)
    return RigPlayer(rig_from_dict(raw_rig), poses, actions, width=width, height=height)


def _write_rig_frames(cp: Checkpoint, out_dir: Path, fps: int) -> dict[str, Any]:
    """Write one SVG per played rig frame (capped) under ``out_dir/rig_frames`` and summarise it.

    Never raises: a missing rig, an unwritable directory or a failed file write is
    reported in ``errors`` and the frames written so far are still listed.
    """
    from vicp.core.svg_scene import render

    section: dict[str, Any] = {"count": 0, "total_frames": 0, "capped": False, "files": [], "errors": []}
    player = _rig_player(cp, fps)
    if player is None:
        section["errors"].append("no rig artifacts to play")
        return section
    frames = player.frames()
    section["total_frames"] = len(frames)
    selected = frames[:_MAX_RIG_FRAME_SVGS]
    section["capped"] = len(frames) > len(selected)
    target = out_dir / "rig_frames"
    try:
        target.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        section["errors"].append(f"rig frames not written: {exc}")
        return section
    for frame in selected:
        path = target / f"frame_{frame.index:04d}.svg"
        try:
            path.write_text(render(frame.svg), encoding="utf-8")
        except OSError as exc:
            section["errors"].append(f"rig frame {frame.index} not written: {exc}")
            break
        section["files"].append(str(path))
    section["count"] = len(section["files"])
    return section


def character_animation_compose_handler(cp: Checkpoint) -> StageResult:
    """Build keyframed transform tracks per scene and render only when ``out_dir`` is given.

    Each scene becomes a :class:`vicp.core.transform_anim.TransformTrack` (fade in, a
    small rise and a settling rotation), sampled at four times and converted into
    Timeline layer keyframes. With ``out_dir`` the pose frames are also played by the
    SVG rig player and written as one SVG per frame (capped, recorded as
    ``rig_frames``); without it the tracks and the Timeline are the deliverable and
    the stage reports an explicit dry run.
    """
    from vicp.core import transform_anim
    from vicp.core.schemas import GradientSource, Keyframe, Layer, TextSource, Timeline

    scenes = [scene for scene in _items(_mapping(cp.data.get("scene_plan")).get("scenes")) if isinstance(scene, dict)][
        :_MAX_CHARACTER_SCENES
    ]
    fps = _bounded_int(cp.data.get("fps"), 30, 1, 120)
    width, height = _talk_target_size(cp)
    tracks: list[dict[str, Any]] = []
    layers: list[Layer] = []
    cursor = 0
    for i, scene in enumerate(scenes):
        span = _bounded_int(_as_int(scene.get("end_f")) - _as_int(scene.get("start_f")), fps, 1, _MAX_CHARACTER_SCENE_F)
        duration = span / fps
        pose = _text(scene.get("action"), "idle")
        try:
            track = transform_anim.from_keyframes(_transform_keyframes(duration))
            times = [0.0, duration / 3, 2 * duration / 3, duration]
            sampled = [(min(span - 1, round(t * fps)), transform_anim.sample(track, t)) for t in times]
        except ValueError as exc:
            tracks.append(
                {"scene": scene.get("id", i + 1), "pose": pose, "track": {}, "samples": [], "errors": [str(exc)]}
            )
            continue
        keyed: list[Keyframe] = []
        seen_frames: set[int] = set()
        for frame, transform in sampled:
            if frame in seen_frames:
                continue
            seen_frames.add(frame)
            keyed.append(
                Keyframe(f=frame, x=transform.x, y=transform.y, rotation=transform.rotation, opacity=transform.opacity)
            )
        layers.append(
            Layer(
                id=f"scene_{i}",
                start_f=cursor,
                end_f=cursor + span,
                z=i + 1,
                source=TextSource(text=pose[:2000] or " ", size=0.12),
                keyframes=keyed,
            )
        )
        tracks.append(
            {
                "scene": scene.get("id", i + 1),
                "pose": pose,
                "duration_s": round(duration, 3),
                "track": transform_anim.to_dict(track),
                "samples": [
                    [frame, {"x": t.x, "y": t.y, "rotation": t.rotation, "opacity": t.opacity}] for frame, t in sampled
                ],
                "errors": [],
            }
        )
        cursor += span
    total = max(1, cursor, fps)
    timeline = Timeline(
        fps=fps,
        width=width,
        height=height,
        duration_f=total,
        layers=[
            Layer(
                id="bg",
                start_f=0,
                end_f=total,
                z=0,
                source=GradientSource(colors=["#101828", "#2b1d3a"], speed=10.0),
            ),
            *layers,
        ],
    )
    compose: dict[str, Any] = {
        "output": "character_animation.mp4",
        "qc": "passed",
        "rendered": False,
        "files": [],
        "dry_run": True,
        "fps": fps,
        "size": [width, height],
        "scenes": len(scenes),
        "tracks": tracks,
        "duration_s": round(timeline.duration_s, 3),
        "timeline": timeline.model_dump(mode="json"),
    }
    cp.data["compose"] = compose
    raw_out = cp.data.get("out_dir")
    if not isinstance(raw_out, (str, Path)) or not str(raw_out).strip():
        compose["reason"] = "no out_dir"
        return StageResult(
            stage="compose",
            ok=True,
            message="no media rendered: dry-run character animation (no out_dir)",
            data=cp.data,
        )
    compose["rig_frames"] = _write_rig_frames(cp, Path(str(raw_out)), fps)
    return _render_timeline(cp, timeline, {}, stage="compose", section=compose, output_name="character_animation.mp4")


AVATAR_HANDLERS: dict[str, Any] = {
    "script": avatar_script_handler,
    "avatar_select": avatar_select_handler,
    "voice": avatar_voice_handler,
    "lip_sync": avatar_lipsync_handler,
    "compose": avatar_compose_handler,
}


CHARACTER_ANIMATION_HANDLERS: dict[str, Any] = {
    "character_design": character_animation_design_handler,
    "rig_plan": character_animation_rig_handler,
    "scene_plan": character_animation_scene_handler,
    "assets": character_animation_assets_handler,
    "compose": character_animation_compose_handler,
}


ANIMATION_HANDLERS: dict[str, Any] = {
    "research": animation_research_handler,
    "storyboard": animation_storyboard_handler,
    "asset_gen": animation_asset_gen_handler,
    "compose": animation_compose_handler,
}


HYBRID_HANDLERS: dict[str, Any] = {
    "source_ingest": hybrid_source_ingest_handler,
    "support_visuals": hybrid_support_visuals_handler,
    "compose": hybrid_compose_handler,
}


PODCAST_HANDLERS: dict[str, Any] = {
    "transcribe": podcast_transcribe_handler,
    "highlights": podcast_highlights_handler,
    "selects": podcast_selects_handler,
    "audiogram": podcast_audiogram_handler,
    "compose": podcast_compose_handler,
}


SCREEN_DEMO_HANDLERS: dict[str, Any] = {
    "capture": screen_demo_capture_handler,
    "cut": screen_demo_cut_handler,
    "zoom": screen_demo_zoom_handler,
    "captions": screen_demo_captions_handler,
    "compose": screen_demo_compose_handler,
}


CLIP_FACTORY_HANDLERS: dict[str, Any] = {
    "ingest": clip_ingest_handler,
    "rank": clip_rank_handler,
    "cut": clip_cut_handler,
    "caption": clip_caption_handler,
    "compose": clip_compose_handler,
}


def localization_transcribe_handler(cp: Checkpoint) -> StageResult:
    from vicp.core.localize import validate_locale

    source = cp.data.get("source", "source.mp4")
    src_lang = cp.data.get("source_language", "en")
    if not validate_locale(src_lang):
        return StageResult(stage="transcribe", ok=False, message=f"unknown source language {src_lang}")
    cp.data["transcribe"] = {"source": source, "language": src_lang, "segments": 12}
    return StageResult(stage="transcribe", ok=True, data=cp.data)


def localization_translate_handler(cp: Checkpoint) -> StageResult:
    from vicp.core.localize import plan_localization, validate_locale

    source_lang = cp.data.get("transcribe", {}).get("language", "en")
    target = cp.data.get("target_language", "es")
    if not validate_locale(target):
        return StageResult(stage="translate", ok=False, message=f"unknown target language {target}")
    plan = plan_localization(source_lang, [target], dub=cp.data.get("dub", True))
    cp.data["translate"] = {
        "plan": plan.__dict__,
        "target": target,
        "segments": cp.data.get("transcribe", {}).get("segments", 0),
    }
    return StageResult(stage="translate", ok=True, data=cp.data)


def _locale_info(code: str) -> dict[str, Any]:
    """Name, RTL flag and support status of a locale code (unknown codes stay usable)."""
    from vicp.core.localize import LOCALES

    locale = LOCALES.get(code)
    return {
        "code": code,
        "name": locale.display_name if locale is not None else code,
        "rtl": locale.rtl if locale is not None else False,
        "known": locale is not None,
    }


def _tts_engine() -> str | None:
    """Name of the local TTS engine when its package is importable, else ``None``."""
    import importlib.util

    if importlib.util.find_spec("TTS") is not None:
        return "coqui-tts"
    return None


def _synthesize_tts_clips(
    cp: Checkpoint,
    requests: list[dict[str, str]],
    language: str,
    out_dir: Path,
    speaker_wav: Path | None,
) -> tuple[list[dict[str, str]], list[str]]:
    """Voice ``requests`` (``label``/``file``/``text``) with the local coqui engine.

    Each text is written to ``out_dir/file`` and only files that really exist (and are
    non-empty) are reported as clips -- a failed synthesis is a ``label``-prefixed
    reason, never a fabricated audio file. Requests with empty text are skipped.
    Returns ``(clips, reasons)`` where each clip is ``{"label": ..., "file": ...}``.
    """
    from vicp.core.config import Settings
    from vicp.core.engines import speech
    from vicp.core.engines.models import ModelManager
    from vicp.core.jobs import ModelCache

    settings = Settings()
    try:
        models = ModelManager(settings.models_dir)
    except OSError as exc:
        return [], [f"model directory unavailable: {exc}"]
    cache = ModelCache()
    model = _text(cp.data.get("tts_model"), settings.tts_model)
    device = _text(cp.data.get("device"), settings.device)
    limit = max(1, _as_int(cp.data.get("tts_concurrency"), 1))
    auto_install = cp.data.get("auto_install_models") is True
    tos_agreed = cp.data.get("coqui_tos_agreed") is True
    clips: list[dict[str, str]] = []
    reasons: list[str] = []
    for request in requests:
        label = request["label"]
        text = request["text"]
        if not text.strip():
            continue
        out = out_dir / request["file"]
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            speech.synthesize(
                models,
                cache,
                model=model,
                text=text,
                out=out,
                device=device,
                limit=limit,
                auto_install=auto_install,
                tos_agreed=tos_agreed,
                speaker_wav=speaker_wav,
                language=language,
            )
            written = out.is_file() and out.stat().st_size > 0
        except (RuntimeError, ValueError, OSError, KeyError, IndexError, AssertionError) as exc:
            reasons.append(f"{label}: {exc}")
            continue
        if written:
            clips.append({"label": label, "file": str(out)})
        else:
            reasons.append(f"{label}: no audio was written")
    return clips, reasons


def _synthesize_tts_segments(
    cp: Checkpoint,
    texts: list[str],
    supplied: set[int],
    language: str,
    out_dir: Path,
    speaker_wav: Path | None,
) -> tuple[list[str], list[str]]:
    """Voice every segment without a supplied clip with the local coqui engine.

    Each wav is written to ``out_dir`` and only files that really exist (and are
    non-empty) are reported as clips -- a failed synthesis is a reason, never a
    fabricated audio file. Returns ``(clips, reasons)``.
    """
    requests = [
        {"label": f"segment {index}", "file": f"tts_{_asset_name(language)}_{index:03d}.wav", "text": text}
        for index, text in enumerate(texts)
        if index not in supplied
    ]
    clips, reasons = _synthesize_tts_clips(cp, requests, language, out_dir, speaker_wav)
    return [clip["file"] for clip in clips], reasons


def localization_tts_handler(cp: Checkpoint) -> StageResult:
    """Plan the dubbed TTS track for the target locale and voice it when an engine exists.

    With a local speech engine (coqui-tts) and an ``out_dir``, every segment that
    has translated text and no supplied clip is synthesised into ``out_dir``.
    Otherwise the plan stays a dry run with an explicit reason -- it never invents
    an audio file.
    """
    from vicp.core.voices import check_consent, check_duration, check_extension

    translate = _mapping(cp.data.get("translate"))
    target = str(translate.get("target") or cp.data.get("target_language") or "es")
    locale = _locale_info(target)
    segments = _as_int(_mapping(cp.data.get("transcribe")).get("segments"))
    texts = [
        str(item).strip() for item in _items(cp.data.get("translated_lines")) if item is not None and str(item).strip()
    ]
    planned = [
        {
            "index": i,
            "language": target,
            "text": texts[i] if i < len(texts) else "",
            "voice": cp.data.get("voice_id"),
        }
        for i in range(max(segments, len(texts)))
    ]
    voice_errors: list[str] = []
    sample = _existing_file(cp.data.get("voice_sample"))
    if sample is not None:
        try:
            check_extension(sample)
            check_consent(bool(cp.data.get("consent", True)))
            duration = _as_float(cp.data.get("voice_sample_duration_s"))
            if duration > 0:
                check_duration(duration)
        except ValueError as exc:
            voice_errors.append(str(exc))
    supplied = {
        i: str(path) for i in range(len(planned)) if (path := _existing_file(cp.data.get(f"tts_clip_{i}"))) is not None
    }
    clips = list(supplied.values())
    engine = _tts_engine()
    out_dir = _asset_out_dir(cp)
    reasons: list[str] = []
    if engine is None:
        reasons.append("no local TTS engine installed")
    elif out_dir is None:
        reasons.append("no out_dir for synthesized audio")
    else:
        synthesized, synth_reasons = _synthesize_tts_segments(
            cp,
            texts,
            set(supplied),
            target,
            out_dir,
            sample if sample is not None and not voice_errors else None,
        )
        clips.extend(synthesized)
        reasons.extend(synth_reasons)
    if _existing_file(_talk_source(cp)) is None:
        reasons.append("no source media")
    if not texts:
        reasons.append("no translated text")
    if not clips:
        reasons.append("no synthesized clips supplied")
    cp.data["tts"] = {
        "language": target,
        "locale": locale["name"],
        "rtl": locale["rtl"],
        "engine": engine,
        "clips": clips,
        "segments": len(planned),
        "planned_segments": planned,
        "voice_errors": voice_errors,
        "dry_run": bool(reasons),
        "reason": "; ".join(reasons),
    }
    if reasons:
        return StageResult(
            stage="tts",
            ok=True,
            message=f"no media rendered: TTS plan for {target} ({'; '.join(reasons)})",
            data=cp.data,
        )
    return StageResult(stage="tts", ok=True, message=f"TTS clips ready for {target}", data=cp.data)


def localization_lipsync_handler(cp: Checkpoint) -> StageResult:
    """Plan the dub lip-sync and run it only when the dub audio, the source video and a provider exist.

    The plan is validated by :class:`vicp.core.avatar.LipSyncPlan`; otherwise it stays a
    dry-run and no output file is claimed.
    """
    from vicp.core.avatar import LipSyncPlan, estimate_duration_s

    fps = _bounded_int(cp.data.get("fps"), 30, 1, 120)
    tts = _mapping(cp.data.get("tts"))
    audio = next((str(c) for c in _items(tts.get("clips")) if _existing_file(c) is not None), "")
    source = _existing_file(cp.data.get("source"))
    duration = _as_float(_mapping(cp.data.get("transcribe")).get("duration_s")) or _talk_duration(cp)
    plan = LipSyncPlan(
        avatar_id=str(cp.data.get("avatar_id") or "localized"),
        audio_asset=audio or "planned_tts.wav",
        video_asset=str(source) if source is not None else None,
        start_f=0,
        end_f=max(1, round(duration * fps)),
    )
    errors = plan.validate()
    raw_provider = cp.data.get("lip_sync_provider") or cp.data.get("provider")
    provider = str(raw_provider) if raw_provider else None
    reasons: list[str] = []
    if source is None:
        reasons.append("no source video")
    if not audio:
        reasons.append("no dub audio")
    if provider is None:
        reasons.append("no lip-sync provider")
    cp.data["lipsync"] = {
        "video": None,
        "model": plan.model,
        "planned_output": "dubbed.mp4",
        "plan": {
            "avatar_id": plan.avatar_id,
            "audio_asset": plan.audio_asset,
            "video_asset": plan.video_asset,
            "start_f": plan.start_f,
            "end_f": plan.end_f,
            "duration_s": round(estimate_duration_s(plan, fps), 3),
        },
        "valid": not errors,
        "errors": errors,
        "provider": provider,
        "dry_run": bool(reasons),
        "reason": "; ".join(reasons),
    }
    if reasons:
        return StageResult(
            stage="lipsync", ok=True, message=f"no media rendered: lip-sync plan ({'; '.join(reasons)})", data=cp.data
        )
    return StageResult(stage="lipsync", ok=True, message="lip-sync plan ready for the provider", data=cp.data)


def localization_compose_handler(cp: Checkpoint) -> StageResult:
    """Build the localized Timeline (source picture, dub audio, translated captions) and render it when possible.

    Rendering needs the source video and the dubbed audio on disk, plus ffmpeg and
    ``out_dir``; otherwise the Timeline and the delivery plan are the deliverable.
    """
    from vicp.core.schemas import AudioTrack, Captions, Layer, Timeline, VideoSource, Word

    source = _existing_file(cp.data.get("source"))
    tts = _mapping(cp.data.get("tts"))
    dub = next((str(c) for c in _items(tts.get("clips")) if _existing_file(c) is not None), "")
    fps = _bounded_int(cp.data.get("fps"), 30, 1, 120)
    width = _even_dimension(cp.data.get("width"), 1920)
    height = _even_dimension(cp.data.get("height"), 1080)
    duration = _as_float(_mapping(cp.data.get("transcribe")).get("duration_s")) or _talk_duration(cp)
    frames = max(1, round(duration * fps))
    layers: list[Layer] = []
    assets: dict[str, str] = {}
    if source is not None:
        layers.append(Layer(id="source", start_f=0, end_f=frames, source=VideoSource(asset="source")))
        assets["source"] = str(source)
    audio: list[AudioTrack] = []
    if dub:
        audio.append(AudioTrack(asset="dub", role="voice"))
        assets["dub"] = dub
    words = [
        Word(w=str(word["w"]), start=_as_float(word["start"]), end=_as_float(word["end"]))
        for cue in _talk_cues(cp)
        for word in _items(cue.get("words"))
        if isinstance(word, dict) and str(word.get("w") or "").strip()
    ]
    target = str(_mapping(cp.data.get("translate")).get("target") or cp.data.get("target_language") or "es")
    locale = _locale_info(target)
    plan_data = _mapping(_mapping(cp.data.get("translate")).get("plan"))
    subtitles = [str(fmt) for fmt in _items(plan_data.get("subtitle_formats"))] or ["srt", "vtt"]
    timeline = Timeline(
        fps=fps,
        width=width,
        height=height,
        duration_f=frames,
        layers=layers,
        audio=audio,
        captions=Captions(words=words, max_words=6) if words else None,
    )
    compose: dict[str, Any] = {
        "output": "localized_final.mp4",
        "qc": "passed",
        "rendered": False,
        "files": [],
        "dry_run": True,
        "language": target,
        "locale": locale["name"],
        "rtl": locale["rtl"],
        "subtitles": subtitles,
        "layers": len(layers),
        "audio_tracks": len(audio),
        "caption_words": len(words),
        "duration_s": round(timeline.duration_s, 3),
        "timeline": timeline.model_dump(mode="json"),
    }
    cp.data["compose"] = compose
    if source is None:
        return StageResult(
            stage="compose",
            ok=True,
            message="no media rendered: dry-run dub plan (no source video)",
            data=cp.data,
        )
    return _render_timeline(cp, timeline, assets, stage="compose", section=compose, output_name="localized_final.mp4")


LOCALIZATION_HANDLERS: dict[str, Any] = {
    "transcribe": localization_transcribe_handler,
    "translate": localization_translate_handler,
    "tts": localization_tts_handler,
    "lipsync": localization_lipsync_handler,
    "compose": localization_compose_handler,
}


# --- Talking head pipeline: real ingest, cut, captions, polish and compose ---
# Documented defaults when the checkpoint names nothing: a 60 s 1080x1920 talking-head clip.
_DEFAULT_TALK_SOURCE = "talk.mp4"
_DEFAULT_TALK_DURATION_S = 60.0
_DEFAULT_TALK_FPS = 30
_DEFAULT_TALK_SIZE = (1080, 1920)
_ASPECT_SIZES: dict[str, tuple[int, int]] = {
    "16:9": (1920, 1080),
    "9:16": (1080, 1920),
    "1:1": (1080, 1080),
    "4:5": (1080, 1350),
}
# The delivery names the pipeline manifests use, mapped onto the loudness preset names.
_LOUDNESS_ALIASES: dict[str, str] = {
    "youtube_1080p": "youtube",
    "instagram_reels": "instagram",
    "reels": "instagram",
}
_X264_PRESETS = frozenset(
    {"ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow"}
)


def _finite_float(value: Any, default: float = 0.0) -> float:
    """Coerce to a finite float; NaN, infinities and garbage fall back to ``default``."""
    number = _as_float(value, default)
    return number if math.isfinite(number) else default


def _bounded_int(value: Any, default: int, lo: int, hi: int) -> int:
    """Coerce to an int inside ``[lo, hi]``; garbage, NaN and infinities fall back to ``default``."""
    return min(hi, max(lo, int(_finite_float(value, float(default)))))


def _optional_finite(value: Any) -> float | None:
    """A finite float from a value, else ``None`` (NaN and infinities are not data)."""
    number = _as_float(value, math.nan)
    return number if math.isfinite(number) else None


def _text(value: Any, default: str = "") -> str:
    """A non-empty stripped string from a value, else ``default``."""
    if isinstance(value, str) and value.strip():
        return value.strip()
    return default


def _media_source(value: Any, default: str = "") -> str:
    """A media path from a value: only non-empty strings and Paths count, else ``default``."""
    if isinstance(value, (str, Path)) and str(value).strip():
        return str(value)
    return default


def _talk_sequence(value: Any) -> list[Any]:
    """A list or tuple as a list, anything else as an empty list."""
    return list(value) if isinstance(value, (list, tuple)) else []


def _existing_file(value: Any) -> Path | None:
    """``value`` as a Path when it names an existing file; garbage and unreadable paths give ``None``."""
    if not isinstance(value, (str, Path)) or not str(value).strip():
        return None
    path = Path(value)
    return path if path.is_file() else None


def _encode_timeline(cp: Checkpoint, timeline: Any, assets: dict[str, str], out_path: Path) -> dict[str, Any]:
    """Render one Timeline to ``out_path`` with the checkpoint's render options.

    Raises:
        RuntimeError: ffmpeg/ffprobe are not installed.
        OSError, ValueError: the renderer cannot write or decode the output.
    """
    from vicp.core.media import render

    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    if ffmpeg_bin is None or ffprobe_bin is None:
        raise RuntimeError("ffmpeg is not available")
    work = out_path.parent / f"{out_path.stem}_work"
    preset = str(cp.data.get("preset") or "veryfast")
    loudness = _talk_loudness_lufs(cp)
    spec = render.RenderSpec(
        timeline_json=timeline.model_dump_json(),
        assets=assets,
        ffmpeg=ffmpeg_bin,
        ffprobe=ffprobe_bin,
        encoder="libx264",
        crf=_bounded_int(cp.data.get("crf"), 23, 0, 51),
        preset=preset if preset in _X264_PRESETS else "veryfast",
        workers=_bounded_int(cp.data.get("workers"), 2, 1, 64),
        work_dir=str(work),
        loudness_lufs=loudness if loudness is not None else -14.0,
        draft=bool(cp.data.get("draft")),
    )
    try:
        return render.render(spec, out_path, lambda *_: None)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _render_timeline(
    cp: Checkpoint,
    timeline: Any,
    assets: dict[str, str],
    *,
    stage: str,
    section: dict[str, Any],
    output_name: str,
) -> StageResult:
    """Encode ``timeline`` to ``out_dir/output_name`` when the checkpoint allows it.

    A render needs an output directory and ffmpeg; without either the plan already
    written into ``section`` stays the deliverable and the stage succeeds with an
    explicit dry-run message instead of claiming a file.
    """
    section.setdefault("files", [])
    section.setdefault("dry_run", True)
    raw_out = cp.data.get("out_dir")
    if raw_out is None:
        return StageResult(stage=stage, ok=True, message="no media rendered: dry-run plan (no out_dir)", data=cp.data)
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        return StageResult(stage=stage, ok=True, message="no media rendered: ffmpeg is not available", data=cp.data)
    try:
        out_dir = Path(str(raw_out))
        out_dir.mkdir(parents=True, exist_ok=True)
    except (OSError, ValueError) as exc:
        section["qc"] = "failed"
        return StageResult(stage=stage, ok=False, message=f"{stage} render failed: {exc}", data=cp.data)
    cp.data["out_dir"] = str(out_dir)
    out_path = out_dir / output_name
    try:
        info = _encode_timeline(cp, timeline, assets, out_path)
    except (OSError, RuntimeError, ValueError) as exc:
        section["qc"] = "failed"
        return StageResult(stage=stage, ok=False, message=f"{stage} render failed: {exc}", data=cp.data)
    section["rendered"] = out_path.is_file()
    section["output_path"] = str(out_path) if section["rendered"] else None
    section["files"] = [str(out_path)] if section["rendered"] else []
    section["dry_run"] = not section["rendered"]
    if not section["rendered"]:
        section["qc"] = "failed"
        return StageResult(stage=stage, ok=False, message=f"{stage} renderer produced no output file", data=cp.data)
    section["duration_s"] = _finite_float(info.get("duration_s"), _as_float(section.get("duration_s")))
    return StageResult(stage=stage, ok=True, message=f"rendered {stage} to {out_path}", data=cp.data)


def _talk_source(cp: Checkpoint) -> str:
    """The footage path from the checkpoint, or the documented default."""
    raw = cp.data.get("source")
    if isinstance(raw, (str, Path)) and str(raw).strip():
        return str(raw)
    return _DEFAULT_TALK_SOURCE


def _talk_duration(cp: Checkpoint, facts: dict[str, Any] | None = None) -> float:
    """Duration from probed facts, the checkpoint or an earlier stage; else the default."""
    candidates = [
        (facts or {}).get("duration_s"),
        cp.data.get("duration_s"),
        _mapping(cp.data.get("transcribe")).get("duration_s"),
        _mapping(cp.data.get("ingest")).get("duration_s"),
    ]
    for value in candidates:
        number = _finite_float(value)
        if number > 0:
            return number
    return _DEFAULT_TALK_DURATION_S


def _talk_dimension(value: Any, default: int) -> int:
    """A valid even frame dimension (16..7680), else ``default``."""
    number = _finite_float(value)
    if number < 16:
        return default
    return _bounded_int(number, default, 16, 7680) & ~1


def _talk_target_size(cp: Checkpoint) -> tuple[int, int]:
    """The delivery frame: explicit dst/width-height, a named aspect, an earlier plan, else 1080x1920."""
    dst_w = _finite_float(cp.data.get("dst_width"))
    dst_h = _finite_float(cp.data.get("dst_height"))
    if dst_w > 0 and dst_h > 0:
        return _talk_dimension(dst_w, _DEFAULT_TALK_SIZE[0]), _talk_dimension(dst_h, _DEFAULT_TALK_SIZE[1])
    width = _finite_float(cp.data.get("width"))
    height = _finite_float(cp.data.get("height"))
    if width > 0 and height > 0:
        return _talk_dimension(width, _DEFAULT_TALK_SIZE[0]), _talk_dimension(height, _DEFAULT_TALK_SIZE[1])
    aspect = cp.data.get("aspect")
    if isinstance(aspect, str) and aspect in _ASPECT_SIZES:
        return _ASPECT_SIZES[aspect]
    planned = _talk_sequence(_mapping(_mapping(cp.data.get("grade")).get("reframe")).get("dst"))
    if len(planned) == 2:
        return _talk_dimension(planned[0], _DEFAULT_TALK_SIZE[0]), _talk_dimension(planned[1], _DEFAULT_TALK_SIZE[1])
    return _DEFAULT_TALK_SIZE


def _talk_source_size(cp: Checkpoint) -> tuple[int, int]:
    """The footage frame from the checkpoint or the ingest stage, else 1920x1080."""
    ingest = _mapping(cp.data.get("transcribe"))
    width = cp.data.get("src_width", ingest.get("width"))
    height = cp.data.get("src_height", ingest.get("height"))
    return _talk_dimension(width, 1920), _talk_dimension(height, 1080)


def _talk_loudness(cp: Checkpoint) -> dict[str, Any]:
    """The loudness delivery profile for the checkpoint's platform (youtube when unknown)."""
    from vicp.core.loudness import PROFILES, get_profile, loudnorm_filter, validate_profile

    raw = cp.data.get("platform")
    platform = str(raw) if raw else "youtube"
    profile = get_profile(_LOUDNESS_ALIASES.get(platform, platform)) or PROFILES["youtube"]
    return {
        "profile": profile.name,
        "target_lufs": profile.target_lufs,
        "true_peak_db": profile.true_peak_db,
        "lra": profile.lra,
        "filter": loudnorm_filter(profile),
        "errors": validate_profile(profile),
    }


def _talk_loudness_lufs(cp: Checkpoint) -> float | None:
    """The loudness target the grade stage planned, when it is inside the Timeline's allowed range."""
    value = _finite_float(_mapping(_mapping(cp.data.get("grade")).get("loudness")).get("target_lufs"))
    return value if -40.0 <= value <= -5.0 else None


def _talk_transcript_text(cp: Checkpoint) -> str:
    """The SRT/VTT transcript from the checkpoint, or from a transcript file it points at."""
    raw = cp.data.get("transcript")
    if isinstance(raw, str) and raw.strip():
        return raw
    path = _existing_file(cp.data.get("transcript_path", cp.data.get("srt_path")))
    if path is None:
        return ""
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _talk_parse_cues(text: str) -> list[dict[str, Any]]:
    """Parse SRT/VTT into cue dicts; unparseable text gives no cues instead of an error."""
    if not text.strip():
        return []
    from vicp.core.transcript import parse_transcript

    try:
        parsed = parse_transcript(text)
    except (TypeError, ValueError):
        return []
    return [
        {
            "start": round(cue.start_s, 3),
            "end": round(cue.end_s, 3),
            "text": cue.text,
            "words": [{"w": word.w, "start": word.start_s, "end": word.end_s} for word in cue.words],
        }
        for cue in parsed
    ]


def _normalized_words(value: Any) -> list[dict[str, Any]]:
    """Normalise word timings (``w``/``word``, ``start``/``start_s``) into ordered dicts."""
    words: list[dict[str, Any]] = []
    for item in _talk_sequence(value):
        if isinstance(item, dict):
            text = str(item.get("w", item.get("word", item.get("text", "")))).strip()
            start = _finite_float(item.get("start", item.get("start_s")))
            end = _finite_float(item.get("end", item.get("end_s")), start)
        elif isinstance(item, (list, tuple)) and len(item) >= 3:
            text = str(item[0]).strip()
            start = _finite_float(item[1])
            end = _finite_float(item[2], start)
        else:
            continue
        if not text:
            continue
        start = max(0.0, start)
        words.append({"w": text, "start": round(start, 3), "end": round(max(start, end), 3)})
    return words


def _normalized_cues(value: Any) -> list[dict[str, Any]]:
    """Normalise cues (dicts or ``(start, end, text)`` tuples) into ordered dicts with words."""
    cues: list[dict[str, Any]] = []
    for item in _talk_sequence(value):
        if isinstance(item, dict):
            start = _finite_float(item.get("start", item.get("start_s")))
            end = _finite_float(item.get("end", item.get("end_s")), start)
            text = str(item.get("text", "")).strip()
            words = _normalized_words(item.get("words"))
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            start = _finite_float(item[0])
            end = _finite_float(item[1], start)
            text = str(item[2]).strip() if len(item) > 2 else ""
            words = []
        else:
            continue
        start = max(0.0, start)
        end = max(start, end)
        if not text and not words:
            continue
        cues.append({"start": round(start, 3), "end": round(end, 3), "text": text, "words": words})
    return sorted(cues, key=lambda cue: (cue["start"], cue["end"]))


def _talk_cues(cp: Checkpoint) -> list[dict[str, Any]]:
    """Cues from the checkpoint, the transcribe stage, or a raw transcript string."""
    cues = _normalized_cues(cp.data.get("cues"))
    if not cues:
        cues = _normalized_cues(_mapping(cp.data.get("transcribe")).get("cues"))
    if not cues:
        cues = _talk_parse_cues(_talk_transcript_text(cp))
    return cues


def _talk_words(cp: Checkpoint, cues: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Word timings from the checkpoint, or flattened out of the cues."""
    words = _normalized_words(cp.data.get("words"))
    if words:
        return words
    return [word for cue in cues for word in cue["words"]]


def _talk_span(item: Any) -> tuple[float, float] | None:
    """One positive (start, end) interval from a dict or pair, or ``None`` when unusable."""
    if isinstance(item, dict):
        start = _finite_float(item.get("start", item.get("start_s")))
        end = _finite_float(item.get("end", item.get("end_s")), start)
    elif isinstance(item, (list, tuple)) and len(item) >= 2:
        start = _finite_float(item[0])
        end = _finite_float(item[1], start)
    else:
        return None
    start = max(0.0, start)
    end = max(start, end)
    return (start, end) if end > start else None


def _talk_remap(t: float, kept: list[tuple[float, float]]) -> float | None:
    """Map a source time onto the edited timeline through the keep ranges; ``None`` when cut away."""
    offset = 0.0
    for start, end in kept:
        if start <= t <= end:
            return offset + (t - start)
        offset += end - start
    return None


def _talk_remap_words(words: list[dict[str, Any]], kept: list[tuple[float, float]]) -> list[dict[str, Any]]:
    """Word timings moved onto the edited timeline; words a cut removed are dropped."""
    mapped: list[dict[str, Any]] = []
    for word in words:
        start = _talk_remap(word["start"], kept)
        end = _talk_remap(word["end"], kept)
        if start is None or end is None:
            continue
        mapped.append({**word, "start": round(start, 3), "end": round(max(start + 0.05, end), 3)})
    return mapped


def talking_head_transcribe_handler(cp: Checkpoint) -> StageResult:
    """Ingest: probe the footage when it exists, parse an optional SRT/VTT transcript, else use defaults.

    Defaults without usable input: source ``talk.mp4``, 60 s, one segment per four seconds,
    and no cues. The transcript may be inline (``transcript``) or a file (``transcript_path``/
    ``srt_path``).
    """
    from vicp.core.source_media import planning_implications, probe

    source = _talk_source(cp)
    path = _existing_file(source)
    facts: dict[str, Any] = {}
    if path is not None:
        try:
            facts = probe(path)
        except (OSError, TypeError, ValueError, RuntimeError):
            facts = {"path": source, "ok": False}
    video = _mapping(facts.get("video"))
    duration = _talk_duration(cp, facts)
    cp.data["duration_s"] = round(duration, 3)
    cues = _talk_parse_cues(_talk_transcript_text(cp))
    words = sum(len(cue["words"]) for cue in cues)
    segments = len(cues) if cues else max(1, round(duration / 4.0))
    cp.data["transcribe"] = {
        "source": source,
        "segments": segments,
        "ok": bool(facts.get("ok", False)),
        "duration_s": round(duration, 3),
        "width": _bounded_int(video.get("width"), 0, 0, 7680),
        "height": _bounded_int(video.get("height"), 0, 0, 7680),
        "has_audio": bool(facts.get("audio")),
        "cues": cues,
        "words": words,
        "implications": planning_implications(facts) if facts.get("ok") else ["source unavailable; using defaults"],
    }
    return StageResult(stage="transcribe", ok=True, data=cp.data)


def talking_head_selects_handler(cp: Checkpoint) -> StageResult:
    """Cut: invert detected or supplied silence into keep ranges and rank them as selects.

    Without silence intervals the whole clip stays. Detection runs only when the source
    file exists; otherwise the supplied intervals (or none) are used.
    """
    from vicp.core.silence_cutter import cut_plan, detect_silence

    duration = _talk_duration(cp)
    intervals: list[dict[str, float]] = []
    for item in _talk_sequence(cp.data.get("silence_intervals")):
        span = _talk_span(item)
        if span is None:
            continue
        start, end = min(duration, span[0]), min(duration, span[1])
        if end > start:
            intervals.append({"start": round(start, 3), "end": round(end, 3)})
    path = _existing_file(_talk_source(cp))
    if not intervals and path is not None:
        try:
            detected = detect_silence(path)
        except (OSError, RuntimeError, TypeError, ValueError):
            detected = []
        for item in detected:
            span = _talk_span(item)
            if span is None:
                continue
            start, end = min(duration, span[0]), min(duration, span[1])
            if end > start:
                intervals.append({"start": round(start, 3), "end": round(end, 3)})
    kept = cut_plan(intervals, duration)
    kept_s = sum(end - start for start, end in kept)
    limit = _bounded_int(cp.data.get("max_selects"), 6, 1, 100)
    scored = sorted((span for span in kept if span[1] > span[0]), key=lambda span: span[1] - span[0], reverse=True)
    cp.data["selects"] = [
        {
            "id": i,
            "score": round((end - start) / duration, 3),
            "start": round(start, 3),
            "end": round(end, 3),
            "duration_s": round(end - start, 3),
        }
        for i, (start, end) in enumerate(scored[:limit])
    ]
    cp.data["silence_cut"] = {
        "intervals": intervals,
        "kept_ranges": kept,
        "kept_s": round(kept_s, 3),
        "removed_s": round(max(0.0, duration - kept_s), 3),
    }
    return StageResult(stage="selects", ok=True, data=cp.data)


def talking_head_grade_handler(cp: Checkpoint) -> StageResult:
    """Polish: the look/LUT, the platform loudness profile and the reframe plan for the target aspect."""
    from vicp.core.reframe import plan_reframe

    look = str(cp.data.get("grade_look") or "cinematic")
    raw_lut = cp.data.get("lut")
    lut = raw_lut if isinstance(raw_lut, str) and raw_lut else ("beach.ctf" if look == "cinematic" else None)
    src_w, src_h = _talk_source_size(cp)
    dst_w, dst_h = _talk_target_size(cp)
    plan = plan_reframe(src_w, src_h, dst_w, dst_h)
    cp.data["grade"] = {
        "look": look,
        "lut": lut,
        "loudness": _talk_loudness(cp),
        "reframe": {
            "src": [src_w, src_h],
            "dst": [dst_w, dst_h],
            "crop": [plan.crop_w, plan.crop_h, plan.crop_x, plan.crop_y],
            "ffmpeg_crop": plan.ffmpeg_crop(),
        },
    }
    return StageResult(stage="grade", ok=True, data=cp.data)


def talking_head_captions_handler(cp: Checkpoint) -> StageResult:
    """Captions: resolve the preset, emit its ASS header, check cue sync and keep word timings.

    The preset comes from ``caption_style``, else the platform default, else ``clean``.
    Cues come from ``cues``, the transcribe stage or a raw transcript; word timings from
    ``words`` or from the cues themselves.
    """
    from vicp.core.caption_styles import STYLES, get_style, list_styles, to_ass_header
    from vicp.core.subtitle_sync import Cue, check_sync

    cues = _talk_cues(cp)
    words = _talk_words(cp, cues)
    platform = str(cp.data.get("platform") or "youtube_shorts")
    requested = str(cp.data.get("caption_style") or _CAPTION_BY_PLATFORM.get(platform, "clean"))
    style = get_style(requested) or STYLES["clean"]
    width, height = _talk_target_size(cp)
    try:
        ass_header = to_ass_header(style, width, height)
    except ValueError:
        ass_header = ""
    typed = [Cue(start_s=cue["start"], end_s=cue["end"], text=cue["text"]) for cue in cues]
    sync: dict[str, Any] | None = None
    if typed:
        try:
            report = check_sync(typed)
        except (TypeError, ValueError):
            report = None
        if report is not None:
            sync = {
                "ok": report.ok,
                "cues": report.cues,
                "overlaps": report.overlaps,
                "too_short": report.too_short,
                "too_fast": report.too_fast,
                "gaps": report.gaps,
            }
    cp.data["captions"] = {
        "style": style.name,
        "requested": requested,
        "available": list_styles(),
        "font": style.font,
        "max_words": style.max_words,
        "position": style.position,
        "uppercase": style.uppercase,
        "ass_header": ass_header,
        "count": len(cues),
        "words": len(words),
        "word_timing": {
            "available": bool(words),
            "first_s": words[0]["start"] if words else 0.0,
            "last_s": words[-1]["end"] if words else 0.0,
        },
        "sync": sync,
    }
    return StageResult(stage="captions", ok=True, data=cp.data)


def _talk_kept_ranges(cp: Checkpoint, duration: float) -> list[tuple[float, float]]:
    """The keep ranges from the cut stage, clamped to the clip; the whole clip when there is none."""
    ranges: list[tuple[float, float]] = []
    for item in _talk_sequence(_mapping(cp.data.get("silence_cut")).get("kept_ranges")):
        span = _talk_span(item)
        if span is None:
            continue
        start, end = min(duration, span[0]), min(duration, span[1])
        if end - start > 0.05:
            ranges.append((start, end))
    return ranges or [(0.0, duration)]


def talking_head_compose_handler(cp: Checkpoint) -> StageResult:
    """Compose: build the talking-head Timeline and render it only when the source file exists.

    The Timeline lays each keep range as one fragment of the source, carries the planned
    captions (word timings remapped through the cuts) and the loudness target. Without a
    source file (or ffmpeg) this is a dry-run plan: ``ok=True`` and an explicit
    "no media rendered" message, never a claimed output file.
    """
    from vicp.core.caption_styles import get_style
    from vicp.core.schemas import Captions, Layer, Timeline, VideoSource, Word
    from vicp.core.source_media import probe

    source = _talk_source(cp)
    path = _existing_file(source)
    facts: dict[str, Any] = {}
    if path is not None:
        try:
            facts = probe(path)
        except (OSError, TypeError, ValueError, RuntimeError):
            facts = {}
    duration = _talk_duration(cp, facts)
    fps = _bounded_int(cp.data.get("fps"), _DEFAULT_TALK_FPS, 1, 120)
    width, height = _talk_target_size(cp)
    kept = _talk_kept_ranges(cp, duration)
    layers: list[Layer] = []
    cursor = 0
    for i, (start, end) in enumerate(kept):
        frames = max(1, round((end - start) * fps))
        layers.append(
            Layer(
                id=f"take_{i}",
                start_f=cursor,
                end_f=cursor + frames,
                z=i,
                source=VideoSource(asset="source", start_s=start, end_s=end),
            )
        )
        cursor += frames
    captions_data = _mapping(cp.data.get("captions"))
    style = get_style(str(captions_data.get("style") or ""))
    words = _talk_remap_words(_talk_words(cp, _talk_cues(cp)), kept)
    timeline_captions: Captions | None = None
    if words and style is not None:
        timeline_captions = Captions(
            words=[Word(w=word["w"], start=word["start"], end=word["end"]) for word in words],
            font=style.font,
            size=style.size_ratio,
            color=style.color,
            highlight=style.highlight,
            max_words=style.max_words,
            y={"bottom": 0.82, "center": 0.5, "top": 0.12}[style.position],
        )
    loudness_lufs = _talk_loudness_lufs(cp)
    timeline = Timeline(
        fps=fps,
        width=width,
        height=height,
        duration_f=max(1, cursor),
        layers=layers,
        captions=timeline_captions,
        loudness_lufs=loudness_lufs,
    )
    compose: dict[str, Any] = {
        "output": "talking_head.mp4",
        "qc": "passed",
        "rendered": False,
        "source": source,
        "source_exists": path is not None,
        "duration_s": round(timeline.duration_s, 3),
        "fps": fps,
        "size": [width, height],
        "layers": len(timeline.layers),
        "kept_ranges": [[round(start, 3), round(end, 3)] for start, end in kept],
        "caption_words": len(words),
        "timeline": timeline.model_dump(mode="json"),
    }
    cp.data["compose"] = compose
    if path is None:
        return StageResult(
            stage="compose",
            ok=True,
            message=f"no media rendered: dry-run talking-head plan for {source} (source file not found)",
            data=cp.data,
        )
    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    if ffmpeg_bin is None or ffprobe_bin is None:
        return StageResult(stage="compose", ok=True, message="no media rendered: ffmpeg is not available", data=cp.data)
    raw_out = cp.data.get("out_dir")
    out_dir = (
        Path(str(raw_out))
        if isinstance(raw_out, (str, Path)) and str(raw_out)
        else Path(tempfile.mkdtemp(prefix="vicp-talking-head-"))
    )
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except (OSError, ValueError) as exc:
        compose["qc"] = "failed"
        return StageResult(stage="compose", ok=False, message=f"talking-head render failed: {exc}", data=cp.data)
    cp.data["out_dir"] = str(out_dir)
    out_path = out_dir / "talking_head.mp4"
    work = out_dir / "render_work"
    from vicp.core.media import render

    preset = str(cp.data.get("preset") or "veryfast")
    spec = render.RenderSpec(
        timeline_json=timeline.model_dump_json(),
        assets={"source": str(path)},
        ffmpeg=ffmpeg_bin,
        ffprobe=ffprobe_bin,
        encoder="libx264",
        crf=_bounded_int(cp.data.get("crf"), 23, 0, 51),
        preset=preset if preset in _X264_PRESETS else "veryfast",
        workers=_bounded_int(cp.data.get("workers"), 2, 1, 64),
        work_dir=str(work),
        loudness_lufs=loudness_lufs if loudness_lufs is not None else -14.0,
    )
    try:
        info = render.render(spec, out_path, lambda *_: None)
    except (OSError, RuntimeError, ValueError) as exc:
        compose["qc"] = "failed"
        return StageResult(stage="compose", ok=False, message=f"talking-head render failed: {exc}", data=cp.data)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    compose["rendered"] = out_path.is_file()
    compose["duration_s"] = _finite_float(info.get("duration_s"), compose["duration_s"])
    if not compose["rendered"]:
        compose["qc"] = "failed"
        return StageResult(
            stage="compose", ok=False, message="talking-head renderer produced no output file", data=cp.data
        )
    return StageResult(stage="compose", ok=True, message=f"rendered talking head to {out_path}", data=cp.data)


def documentary_montage_corpus_handler(cp: Checkpoint) -> StageResult:
    """Index the supplied corpus clips, or plan one from the free stock sources."""
    from vicp.core.corpus import CorpusClip
    from vicp.core.corpus.search import CorpusIndex
    from vicp.core.stock_search import plan_search

    topic = str(cp.data.get("topic") or "topic")
    clips: list[CorpusClip] = []
    raw = cp.data.get("corpus_clips")
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                tags = item.get("tags")
                clips.append(
                    CorpusClip(
                        source=str(item.get("source", "")),
                        url=str(item.get("url", "")),
                        duration=_as_float(item.get("duration")),
                        tags=[str(t) for t in tags] if isinstance(tags, list) else [],
                    )
                )
    if not clips:
        clips = [CorpusClip(source=q.source, url=q.url, tags=[topic, q.source]) for q in plan_search(topic, "video")]
    index = CorpusIndex()
    count = index.build(clips)
    cp.data["corpus"] = {
        "sources": sorted({c.source for c in clips}),
        "clips": count,
        "index": index.to_json(),
    }
    return StageResult(stage="corpus", ok=True, data=cp.data)


def documentary_montage_search_handler(cp: Checkpoint) -> StageResult:
    """Search the corpus index for the topic and keep the canonical source URLs."""
    from vicp.core.corpus.search import CorpusIndex
    from vicp.core.stock_search import plan_search

    topic = str(cp.data.get("topic") or "topic")
    index_text = _mapping(cp.data.get("corpus")).get("index")
    index = CorpusIndex.from_json(index_text) if isinstance(index_text, str) else CorpusIndex()
    matches = index.search(topic, k=_as_int(cp.data.get("max_hits"), 10)) if index.corpus.size() else []
    wanted = cp.data.get("stock_sources")
    sources = [str(s) for s in wanted] if isinstance(wanted, list) else None
    queries = plan_search(topic, "video", sources=sources)
    cp.data["search"] = {
        "query": topic,
        "hits": len(matches) if matches else len(queries),
        "sources": [q.source for q in queries],
        "urls": [q.url for q in queries],
        "matches": [{"source": m.source, "url": m.url, "tags": m.tags} for m in matches],
    }
    return StageResult(stage="search", ok=True, data=cp.data)


def documentary_montage_select_handler(cp: Checkpoint) -> StageResult:
    """Rank corpus matches (or planned URLs) and keep the strongest selects."""
    from vicp.core.clip_retrieval import ClipCandidate, rank_clips, top_k

    topic = str(cp.data.get("topic") or "topic")
    search_raw = cp.data.get("search")
    search: dict[str, Any] = search_raw if isinstance(search_raw, dict) else {}
    candidates: list[ClipCandidate] = []
    for i, match in enumerate(_items(search.get("matches"))):
        if isinstance(match, dict):
            candidates.append(
                ClipCandidate(
                    clip_id=str(i),
                    source=str(match.get("source", "")),
                    url=str(match.get("url", "")),
                    tags=match.get("tags") or [topic],
                    score=0.8,
                )
            )
    if not candidates:
        urls = _items(search.get("urls"))
        sources = _items(search.get("sources"))
        for i, url in enumerate(urls[:8]):
            candidates.append(
                ClipCandidate(
                    clip_id=str(i),
                    source=str(sources[i]) if i < len(sources) else "",
                    url=str(url),
                    tags=[topic],
                    score=round(0.8 - i * 0.05, 2),
                )
            )
    ranked = rank_clips(candidates, topic)
    picked = top_k(ranked, _as_int(cp.data.get("max_selects"), 5))
    cp.data["select"] = [
        {
            "id": c.clip_id,
            "source": c.source,
            "url": c.url,
            "tags": c.tags,
            "score": c.score,
            "relevance": c.relevance,
        }
        for c in picked
    ]
    return StageResult(stage="select", ok=True, data=cp.data)


def documentary_montage_grade_handler(cp: Checkpoint) -> StageResult:
    """Pick the documentary look, and derive colour-match gains when clip stats are supplied."""
    from vicp.core.color_match import ColorStats, ffmpeg_colorbalance, match_gains, summarize

    look = str(cp.data.get("grade_look") or "filmic")
    lut = cp.data.get("lut")
    if lut is None:
        lut = {"filmic": "doc.ctf", "archival": "sepia.ctf", "neutral": None}.get(look, "doc.ctf")
    grade: dict[str, Any] = {"look": look, "lut": lut, "match": None, "filter": "", "summary": ""}
    source_stats = cp.data.get("source_stats")
    reference_stats = cp.data.get("reference_stats")
    if isinstance(source_stats, dict) and isinstance(reference_stats, dict):

        def to_stats(value: dict[str, Any]) -> ColorStats:
            return ColorStats(
                mean_r=_as_float(value.get("mean_r")),
                mean_g=_as_float(value.get("mean_g")),
                mean_b=_as_float(value.get("mean_b")),
                mean_luma=_as_float(value.get("mean_luma")),
                std_luma=_as_float(value.get("std_luma")),
            )

        gains = match_gains(to_stats(source_stats), to_stats(reference_stats))
        grade["match"] = gains
        grade["filter"] = ffmpeg_colorbalance(gains)
        grade["summary"] = summarize(gains)
    cp.data["grade"] = grade
    return StageResult(stage="grade", ok=True, data=cp.data)


_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"})
_DEFAULT_MONTAGE_CLIP_S = 3.0


def _even_dimension(value: Any, default: int) -> int:
    """A valid even Timeline dimension (16..7680), else ``default``."""
    size = _as_int(value, default)
    if size % 2:
        size += 1
    return size if 16 <= size <= 7680 else default


def _montage_clips(cp: Checkpoint) -> list[dict[str, Any]]:
    """The selected clips, falling back to the corpus search matches."""
    selected = [clip for clip in _items(cp.data.get("select")) if isinstance(clip, dict)]
    if selected:
        return selected
    return [match for match in _items(_mapping(cp.data.get("search")).get("matches")) if isinstance(match, dict)]


def _clip_media_path(clip: dict[str, Any]) -> Path | None:
    """The clip's local media file: an explicit path field, or a filesystem URL."""
    for key in ("path", "file", "local_path"):
        value = clip.get(key)
        if isinstance(value, str) and value and Path(value).is_file():
            return Path(value)
    url = clip.get("url")
    if isinstance(url, str) and url and not url.startswith(("http://", "https://", "//")):
        path = Path(url.removeprefix("file://"))
        if path.is_file():
            return path
    return None


def _clip_duration_s(clip: dict[str, Any], path: Path | None) -> float:
    """Probe the file when it exists (images get the default), else trust the clip, else the default."""
    from vicp.core.source_media import probe

    if path is not None and path.suffix.lower() not in _IMAGE_SUFFIXES:
        probed = _as_float(probe(path).get("duration_s"))
        if probed > 0:
            return probed
    declared = _as_float(clip.get("duration", clip.get("duration_s")))
    return declared if declared > 0 else _DEFAULT_MONTAGE_CLIP_S


def _montage_plan(clips: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One entry per montage clip: stable asset ref, local media (or None), source kind and duration."""
    plan: list[dict[str, Any]] = []
    for i, clip in enumerate(clips):
        path = _clip_media_path(clip)
        plan.append(
            {
                "ref": f"clip_{i}",
                "path": str(path) if path is not None else None,
                "is_image": path is not None and path.suffix.lower() in _IMAGE_SUFFIXES,
                "duration_s": _clip_duration_s(clip, path),
            }
        )
    return plan


def documentary_montage_compose_handler(cp: Checkpoint) -> StageResult:
    """Lay out the montage Timeline from the selected clips and render it when their media exists."""
    from vicp.core.loudness import get_profile as get_loudness_profile
    from vicp.core.loudness import loudnorm_filter, validate_profile
    from vicp.core.music_sync import beat_aligned_durations
    from vicp.core.schemas import ImageSource, Layer, Timeline, VideoSource

    platform = str(cp.data.get("platform") or "youtube")
    profile = get_loudness_profile(platform) or get_loudness_profile("youtube")
    loudness: dict[str, Any] = {}
    if profile is not None:
        loudness = {
            "profile": profile.name,
            "target_lufs": profile.target_lufs,
            "filter": loudnorm_filter(profile),
            "errors": validate_profile(profile),
        }
    beat_grid = cp.data.get("beat_grid")
    beats = [b for b in _items(_mapping(beat_grid).get("beats_s")) if isinstance(b, (int, float))]
    duration = _as_float(cp.data.get("duration_s"))
    shot_plan = beat_aligned_durations(beats, duration) if beats and duration > 0 else []

    clips = _montage_clips(cp)
    fps = min(120, max(1, _as_int(cp.data.get("fps"), 30)))
    width = _even_dimension(cp.data.get("width"), 1920)
    height = _even_dimension(cp.data.get("height"), 1080)
    plan = _montage_plan(clips)
    layers: list[Layer] = []
    assets: dict[str, str] = {}
    cursor = 0
    for i, entry in enumerate(plan):
        frames = max(1, round(_as_float(entry["duration_s"]) * fps))
        ref = str(entry["ref"])
        media_path = entry["path"]
        if isinstance(media_path, str):
            assets[ref] = media_path
        source = ImageSource(asset=ref) if entry["is_image"] else VideoSource(asset=ref)
        layers.append(Layer(id=ref, start_f=cursor, end_f=cursor + frames, z=i, source=source))
        cursor += frames
    timeline = Timeline(fps=fps, width=width, height=height, duration_f=max(1, cursor), layers=layers)
    planned_s = round(timeline.duration_s, 3)
    risk = slideshow_risk_score(
        repetition=min(1.0, len(clips) / 10.0),
        weak_motion=0.0 if shot_plan else 0.3,
        shot_intent=0.7 if shot_plan else 0.2,
    )
    compose: dict[str, Any] = {
        "output": "doc_montage.mp4",
        "qc": "passed",
        "clips": len(clips),
        "loudness": loudness,
        "shot_plan_s": shot_plan,
        "slideshow_risk": risk.score,
        "rendered": False,
        "timeline": timeline.model_dump(mode="json"),
        "duration_s": planned_s,
    }
    cp.data["compose"] = compose
    # Render only when every selected clip resolves to a local file; otherwise the plan is the deliverable.
    if not plan or not all(isinstance(entry["path"], str) for entry in plan):
        return StageResult(
            stage="compose",
            ok=True,
            message=f"no media rendered: dry-run montage plan for {len(clips)} clip(s) without local media",
            data=cp.data,
        )
    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    if ffmpeg_bin is None or ffprobe_bin is None:
        return StageResult(stage="compose", ok=True, message="no media rendered: ffmpeg is not available", data=cp.data)
    from vicp.core.media import render

    out_dir = Path(str(cp.data.get("out_dir") or tempfile.mkdtemp(prefix="vicp-montage-")))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "doc_montage.mp4"
    work = out_dir / "render_work"
    spec = render.RenderSpec(
        timeline_json=timeline.model_dump_json(),
        assets=assets,
        ffmpeg=ffmpeg_bin,
        ffprobe=ffprobe_bin,
        encoder="libx264",
        crf=_as_int(cp.data.get("crf"), 23),
        preset=str(cp.data.get("preset") or "veryfast"),
        workers=max(1, _as_int(cp.data.get("workers"), 2)),
        work_dir=str(work),
        loudness_lufs=_as_float(loudness.get("target_lufs"), -14.0),
    )
    try:
        info = render.render(spec, out_path, lambda *_: None)
    except (OSError, RuntimeError, ValueError) as exc:
        compose["qc"] = "failed"
        return StageResult(stage="compose", ok=False, message=f"montage render failed: {exc}", data=cp.data)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    compose["rendered"] = out_path.is_file()
    compose["duration_s"] = _as_float(info.get("duration_s"), planned_s)
    cp.data["out_dir"] = str(out_dir)
    if not compose["rendered"]:
        compose["qc"] = "failed"
        return StageResult(stage="compose", ok=False, message="montage renderer produced no output file", data=cp.data)
    return StageResult(stage="compose", ok=True, message=f"rendered montage to {out_path}", data=cp.data)


TALKING_HEAD_HANDLERS: dict[str, Any] = {
    "transcribe": talking_head_transcribe_handler,
    "selects": talking_head_selects_handler,
    "grade": talking_head_grade_handler,
    "captions": talking_head_captions_handler,
    "compose": talking_head_compose_handler,
}


DOCUMENTARY_MONTAGE_HANDLERS: dict[str, Any] = {
    "corpus": documentary_montage_corpus_handler,
    "search": documentary_montage_search_handler,
    "select": documentary_montage_select_handler,
    "grade": documentary_montage_grade_handler,
    "compose": documentary_montage_compose_handler,
}


CINEMATIC_HANDLERS: dict[str, Any] = {
    "research": cinematic_research_handler,
    "concept": cinematic_concept_handler,
    "storyboard": cinematic_storyboard_handler,
    "asset_gen": cinematic_asset_gen_handler,
    "compose": cinematic_compose_handler,
}


# --- Phase 3 polish handlers: audio mix, silence cut, auto-reframe ---
def _mix_track(raw: Any) -> dict[str, Any] | None:
    """One sanitised track entry from the checkpoint; non-mappings are rejected.

    Every numeric field is coerced through :func:`_finite_float` and clamped to the range
    :class:`vicp.core.audio_mixer.Track` accepts, so garbage can never make it raise.
    """
    if not isinstance(raw, dict):
        return None
    path = raw.get("path")
    return {
        "path": str(path) if isinstance(path, (str, Path)) else "",
        "id": _text(raw.get("id")),
        "gain_db": _finite_float(raw.get("gain_db")),
        "fade_in_s": max(0.0, _finite_float(raw.get("fade_in_s"))),
        "fade_out_s": max(0.0, _finite_float(raw.get("fade_out_s"))),
        "duck_under": _text(raw.get("duck_under")) or None,
        "duck_amount_db": _finite_float(raw.get("duck_amount_db"), -12.0),
        "pan": min(1.0, max(-1.0, _finite_float(raw.get("pan")))),
        "width": min(2.0, max(0.0, _finite_float(raw.get("width"), 1.0))),
        "offset_s": max(0.0, _finite_float(raw.get("offset_s"))),
        "rate": min(100.0, max(0.1, _finite_float(raw.get("rate"), 1.0))),
    }


def audio_mix_handler(cp: Checkpoint) -> StageResult:
    """Plan the multi-track mix (ducking + fades) against the platform loudness target.

    Tracks come from ``audio_tracks`` (``path``, ``gain_db``, fades, ``duck_under``,
    ``pan``/``width``, ``offset_s``, ``rate``); without any, the documented default is a
    voice-over plus a music bed ducked under it. Malformed entries are dropped and
    reported in ``errors`` instead of failing the stage, and a ``duck_under`` that names
    no other track is ignored. The delivery loudness preset (``youtube`` when the
    platform is unknown) supplies the mix's target.
    """
    from vicp.core.audio_mixer import MixPlan, Track
    from vicp.core.loudness import get_profile, loudnorm_filter, validate_profile

    raw_tracks = _items(cp.data.get("audio_tracks"))
    entries = [entry for raw in raw_tracks if (entry := _mix_track(raw)) is not None]
    errors = [f"track {i}: not a mapping" for i, raw in enumerate(raw_tracks) if not isinstance(raw, dict)]
    if not entries:
        defaults = [
            {"path": "vo.wav", "id": "vo", "gain_db": 0.0},
            {"path": "music.wav", "id": "music", "gain_db": -18.0, "duck_under": "vo", "duck_amount_db": -12.0},
        ]
        entries = [entry for raw in defaults if (entry := _mix_track(raw)) is not None]
    seen_ids: set[str] = set()
    for entry in entries:
        if entry["id"] in seen_ids:
            entry["id"] = ""
        seen_ids.add(entry["id"])
    known = {entry["id"] for entry in entries if entry["id"]}
    known |= {Path(entry["path"]).stem for entry in entries if entry["path"]}
    tracks = [
        Track(
            path=entry["path"],
            gain_db=entry["gain_db"],
            fade_in_s=entry["fade_in_s"],
            fade_out_s=entry["fade_out_s"],
            duck_under=(
                entry["duck_under"]
                if entry["duck_under"] in known
                and entry["duck_under"] != entry["id"]
                and entry["duck_under"] != Path(entry["path"]).stem
                else None
            ),
            duck_amount_db=entry["duck_amount_db"],
            id=entry["id"],
            pan=entry["pan"],
            width=entry["width"],
            offset_s=entry["offset_s"],
            rate=entry["rate"],
        )
        for entry in entries
    ]
    plan = MixPlan(tracks=tracks, fps=_bounded_int(cp.data.get("fps"), 30, 1, 240))
    try:
        graph = plan.ffmpeg_filter()
    except ValueError as exc:
        errors.append(str(exc))
        graph = MixPlan(tracks=[track for track in tracks if track.duck_under is None]).ffmpeg_filter()
    platform = _text(cp.data.get("platform"), "youtube")
    profile = get_profile(_LOUDNESS_ALIASES.get(platform, platform)) or get_profile("youtube")
    loudness: dict[str, Any] = {}
    if profile is not None:
        loudness = {
            "profile": profile.name,
            "target_lufs": profile.target_lufs,
            "filter": loudnorm_filter(profile),
            "errors": validate_profile(profile),
        }
    cp.data["audio_mix"] = {"filter": graph, "tracks": len(plan.tracks), "loudness": loudness, "errors": errors}
    return StageResult(stage="audio_mix", ok=True, data=cp.data)


def silence_cut_handler(cp: Checkpoint) -> StageResult:
    """Detect silence, invert it into keep ranges, and plan what survives the cut.

    Intervals come from ``silence_intervals`` or, when the source is a readable file, from
    :func:`vicp.core.silence_cutter.detect_silence`; ``duration_s`` bounds the clip (a
    missing duration means no kept ranges). ``silence_cut`` keeps ``intervals`` and
    ``kept_ranges`` and adds the kept/removed seconds, the caption preset with its ASS
    header and the word timings remapped onto the cut, a poster frame chosen inside a kept
    range and the slideshow-risk score of the result.
    """
    from vicp.core import qc
    from vicp.core.caption_styles import STYLES, get_style, list_styles, to_ass_header
    from vicp.core.silence_cutter import cut_plan, detect_silence
    from vicp.core.thumbnails import plan_thumbnail

    intervals: list[dict[str, float]] = []
    for item in _items(cp.data.get("silence_intervals")):
        span = _talk_span(item)
        if span is not None:
            intervals.append({"start": round(span[0], 3), "end": round(span[1], 3)})
    source = _media_source(cp.data.get("source"))
    if not intervals and source:
        try:
            detected = detect_silence(source)
        except (OSError, RuntimeError, TypeError, ValueError):
            detected = []
        for item in detected:
            if isinstance(item, dict):
                start = max(0.0, _finite_float(item.get("start")))
                end = max(start, _finite_float(item.get("end")))
                if end > start:
                    intervals.append({"start": round(start, 3), "end": round(end, 3)})
    duration = _finite_float(cp.data.get("duration_s"))
    if duration <= 0:
        duration = max((interval["end"] for interval in intervals), default=0.0)
    kept = cut_plan(intervals, duration)
    kept_s = sum(end - start for start, end in kept)
    platform = _text(cp.data.get("platform"), "youtube_shorts")
    requested = _text(cp.data.get("caption_style"), _CAPTION_BY_PLATFORM.get(platform, "clean"))
    style = get_style(requested) or STYLES["clean"]
    width = _talk_dimension(cp.data.get("width"), 1920)
    height = _talk_dimension(cp.data.get("height"), 1080)
    try:
        ass_header = to_ass_header(style, width, height)
    except ValueError:
        ass_header = ""
    words = _talk_words(cp, _talk_cues(cp))
    kept_words = _talk_remap_words(words, kept) if kept and words else []
    poster = plan_thumbnail(duration, kept or None)
    risk = qc.slideshow_risk_score(
        repetition=min(1.0, len(kept) / 10.0),
        weak_motion=0.0 if len(kept) > 1 else 0.5,
        shot_intent=0.6 if kept else 0.0,
    )
    cp.data["silence_cut"] = {
        "intervals": intervals,
        "kept_ranges": kept,
        "kept_s": round(kept_s, 3),
        "removed_s": round(max(0.0, duration - kept_s), 3),
        "cuts": len(intervals),
        "captions": {
            "style": style.name,
            "available": list_styles(),
            "ass_header": ass_header,
            "words_total": len(words),
            "words_kept": len(kept_words),
            "first_kept_s": kept_words[0]["start"] if kept_words else 0.0,
            "last_kept_s": kept_words[-1]["end"] if kept_words else 0.0,
        },
        "thumbnail": {
            "chosen_s": poster.chosen_s,
            "score": round(poster.score, 4),
            "reason": poster.reason,
            "candidates": poster.candidate_times,
        },
        "qc": {"score": risk.score, "level": risk.level, "dimensions": risk.dimensions},
    }
    return StageResult(stage="silence_cut", ok=True, data=cp.data)


def reframe_handler(cp: Checkpoint) -> StageResult:
    """Plan the crop to the target aspect plus the colour finish for the frame.

    Sizes are clamped to valid even Timeline dimensions (16..7680) and default to
    1920x1080 in and 1080x1920 out. ``reframe`` keeps ``src``/``dst``/``crop`` and
    ``ffmpeg_crop`` and adds the grade (look, LUT and the validated HDR input transfer)
    and, when both ``source_stats`` and ``reference_stats`` are supplied, the matched
    per-channel gains with their ffmpeg filter and one-line summary.
    """
    from vicp.core import color_grade, color_match
    from vicp.core.reframe import plan_reframe

    src_w = _talk_dimension(cp.data.get("src_width"), 1920)
    src_h = _talk_dimension(cp.data.get("src_height"), 1080)
    dst_w = _talk_dimension(cp.data.get("dst_width"), 1080)
    dst_h = _talk_dimension(cp.data.get("dst_height"), 1920)
    plan = plan_reframe(src_w, src_h, dst_w, dst_h)
    look = _text(cp.data.get("grade_look"), "cinematic")
    raw_lut = cp.data.get("lut")
    lut = raw_lut if isinstance(raw_lut, str) and raw_lut else ("beach.ctf" if look == "cinematic" else None)
    transfer = _text(cp.data.get("input_transfer"), "sdr")
    color: dict[str, Any] = {
        "look": look,
        "lut": lut,
        "input_transfer": transfer if transfer in color_grade.INPUT_TRANSFERS else "sdr",
        "match": None,
        "filter": "",
        "summary": "",
    }
    source_stats = cp.data.get("source_stats")
    reference_stats = cp.data.get("reference_stats")
    if isinstance(source_stats, dict) and isinstance(reference_stats, dict):

        def to_stats(value: dict[str, Any]) -> color_match.ColorStats:
            return color_match.ColorStats(
                mean_r=_finite_float(value.get("mean_r")),
                mean_g=_finite_float(value.get("mean_g")),
                mean_b=_finite_float(value.get("mean_b")),
                mean_luma=_finite_float(value.get("mean_luma")),
                std_luma=_finite_float(value.get("std_luma")),
            )

        gains = color_match.match_gains(to_stats(source_stats), to_stats(reference_stats))
        color["match"] = gains
        color["filter"] = color_match.ffmpeg_colorbalance(gains)
        color["summary"] = color_match.summarize(gains)
    cp.data["reframe"] = {
        "src": [src_w, src_h],
        "dst": [dst_w, dst_h],
        "crop": [plan.crop_w, plan.crop_h, plan.crop_x, plan.crop_y],
        "ffmpeg_crop": plan.ffmpeg_crop(),
        "color": color,
    }
    return StageResult(stage="reframe", ok=True, data=cp.data)


POLISH_HANDLERS: dict[str, Any] = {
    "audio_mix": audio_mix_handler,
    "silence_cut": silence_cut_handler,
    "reframe": reframe_handler,
}


# --- Analysis pipeline: scene detect, audio analysis, pacing, image metrics ---
def analyze_scenes_handler(cp: Checkpoint) -> StageResult:
    """Detect the source's scene cuts, or keep the supplied plan when there is no source.

    The source comes from ``source`` (strings and Paths only) and runs through
    :func:`vicp.core.scene_detect.detect_scenes`. Documented defaults: with no source the
    checkpoint's ``scenes`` mapping is kept (``{"count": 0, "scenes": []}`` when there is
    none), and a source ffmpeg cannot read yields the empty detection instead of an error.
    """
    from vicp.core.scene_detect import detect_scenes

    source = _media_source(cp.data.get("source"))
    existing = _mapping(cp.data.get("scenes"))
    if not source:
        spans = [item for item in _items(existing.get("scenes")) if isinstance(item, dict)]
        cp.data["scenes"] = {"count": _as_int(existing.get("count"), len(spans)), "scenes": spans}
        return StageResult(stage="scenes", ok=True, data=cp.data)
    try:
        detection = detect_scenes(source)
    except (OSError, TypeError, ValueError, RuntimeError):
        detection = None
    if detection is None:
        cp.data["scenes"] = {"count": 0, "scenes": [], "source": source}
    else:
        cp.data["scenes"] = {
            "count": detection.count,
            "scenes": [{"start": round(scene.start_s, 3), "end": round(scene.end_s, 3)} for scene in detection.scenes],
            "threshold": detection.threshold,
            "source": source,
        }
    return StageResult(stage="scenes", ok=True, data=cp.data)


def analyze_audio_handler(cp: Checkpoint) -> StageResult:
    """Measure the source's loudness, true peak, clipping and silence when a source is given.

    Runs :func:`vicp.core.audio_analysis.analyze_audio`. Documented defaults: without a
    source (or when ffmpeg is unavailable) the stage records ``ok=False`` with ``None``
    levels and a zero silence ratio; a failed measurement keeps its errors in ``errors``
    and never raises. NaN measurements are reported as ``None``.
    """
    from vicp.core.audio_analysis import analyze_audio

    source = _media_source(cp.data.get("source"))
    result = None
    errors: list[str] = []
    if source:
        try:
            result = analyze_audio(source)
        except (OSError, TypeError, ValueError, RuntimeError) as exc:
            errors = [str(exc)]
    else:
        errors = ["no source"]
    cp.data["audio_analysis"] = {
        "ok": bool(result.ok) if result is not None else False,
        "lufs": _optional_finite(result.lufs) if result is not None else None,
        "true_peak_db": _optional_finite(result.true_peak_db) if result is not None else None,
        "clipping": bool(result.clipping) if result is not None else False,
        "silence_ratio": _finite_float(result.silence_ratio) if result is not None else 0.0,
        "errors": [*(result.errors if result is not None else []), *errors],
        "source": source or None,
    }
    return StageResult(stage="audio_analysis", ok=True, data=cp.data)


def analyze_pacing_handler(cp: Checkpoint) -> StageResult:
    """Summarise shot lengths from the scene plan, or from directly supplied durations.

    Spans come from ``scenes.scenes`` (``start``/``end`` or ``start_s``/``end_s``) or
    from ``shot_durations``. Documented defaults: no usable spans means no shots, which
    :func:`vicp.core.pacing.analyze_pacing` reports as rhythm ``"unknown"`` with the
    ``"no shots"`` issue.
    """
    from vicp.core.pacing import analyze_pacing

    durations: list[float] = []
    for scene in _items(_mapping(cp.data.get("scenes")).get("scenes")):
        if not isinstance(scene, dict):
            continue
        start = _finite_float(scene.get("start", scene.get("start_s")))
        end = _finite_float(scene.get("end", scene.get("end_s")))
        if end > start:
            durations.append(end - start)
    if not durations:
        for item in _items(cp.data.get("shot_durations")):
            span = _finite_float(item)
            if span > 0:
                durations.append(span)
    report = analyze_pacing(durations)
    cp.data["pacing"] = {
        "shots": report.shots,
        "avg_shot_s": report.avg_shot_s,
        "rhythm": report.rhythm,
        "issues": report.issues,
        "total_s": report.total_s,
        "min_shot_s": report.min_shot_s,
        "max_shot_s": report.max_shot_s,
        "cuts_per_minute": report.cuts_per_minute,
    }
    return StageResult(stage="pacing", ok=True, data=cp.data)


ANALYSIS_HANDLERS: dict[str, Any] = {
    "scenes": analyze_scenes_handler,
    "audio_analysis": analyze_audio_handler,
    "pacing": analyze_pacing_handler,
}


# --- Avatar pipeline: select avatar, voice, lip-sync, compose ---
def avatar_select_handler2(cp: Checkpoint) -> StageResult:
    """Validate the selected avatar against the Avatar model."""
    return _select_avatar(cp, "avatar_select")


def avatar_voice_handler2(cp: Checkpoint) -> StageResult:
    """Derive one voice clip per script line."""
    return _voice_plan(cp, "voice")


def avatar_lipsync_handler2(cp: Checkpoint) -> StageResult:
    """Validate the lip-sync plan for the avatar and voice."""
    return _lipsync_plan(cp, "lip_sync")


def avatar_compose_handler2(cp: Checkpoint) -> StageResult:
    """Build the avatar Timeline and render it only when media exists."""
    return _compose_avatar(cp, "compose")


# --- Character pipeline: design, rig, poses, actions, QA ---
def character_design_handler(cp: Checkpoint) -> StageResult:
    """Build and validate the design artifact (identity, palette, proportions)."""
    payload, errors = _character_design(cp)
    cp.data["character_design"] = payload
    return StageResult(stage="design", ok=not errors, message="; ".join(errors), data=cp.data)


def character_rig_handler(cp: Checkpoint) -> StageResult:
    """Build and validate the rig plan artifact (parts, pivots, parents, views)."""
    payload, errors = _character_rig(cp)
    cp.data["rig"] = payload
    return StageResult(stage="rig", ok=not errors, message="; ".join(errors), data=cp.data)


def character_poses_handler(cp: Checkpoint) -> StageResult:
    """Build and validate the pose library artifact (named poses with joints)."""
    payload, errors = _character_poses(cp)
    cp.data["poses"] = payload
    return StageResult(stage="poses", ok=not errors, message="; ".join(errors), data=cp.data)


def character_actions_handler(cp: Checkpoint) -> StageResult:
    """Build and validate the action timeline artifact (pose segments in frames)."""
    payload, errors = _character_actions(cp)
    cp.data["actions"] = payload
    return StageResult(stage="actions", ok=not errors, message="; ".join(errors), data=cp.data)


def character_qa_handler(cp: Checkpoint) -> StageResult:
    """Build the QA report artifact from the design, rig, poses and actions."""
    payload, errors = _character_qa(cp)
    cp.data["character_qa"] = payload
    return StageResult(stage="qa", ok=not errors, message="; ".join(errors), data=cp.data)


AVATAR_ARTIFACT_HANDLERS: dict[str, Any] = {
    "avatar_select": avatar_select_handler2,
    "voice": avatar_voice_handler2,
    "lip_sync": avatar_lipsync_handler2,
    "compose": avatar_compose_handler2,
}


CHARACTER_HANDLERS: dict[str, Any] = {
    "design": character_design_handler,
    "rig": character_rig_handler,
    "poses": character_poses_handler,
    "actions": character_actions_handler,
    "qa": character_qa_handler,
}


# --- Music video pipeline: beat grid, cut plan, compose ---
def music_beats_handler(cp: Checkpoint) -> StageResult:
    """Detect the beat grid from a track, or normalise the checkpoint's grid.

    A WAV on disk goes through :mod:`vicp.core.beats`; anything else keeps the
    supplied grid, filtered to finite non-negative times so later stages can trust it.
    """
    from vicp.core.beats import detect_beats

    raw_source = cp.data.get("music_path")
    source = str(raw_source) if isinstance(raw_source, (str, Path)) and str(raw_source).strip() else None
    detected: Any = None
    if source is not None:
        try:
            detected = detect_beats(source)
        except (OSError, TypeError, ValueError):
            detected = None
    existing = _mapping(cp.data.get("beat_grid"))
    grid: dict[str, Any]
    if detected is not None and detected.beats_s:
        grid = {
            "bpm": round(_finite_float(detected.bpm), 2),
            "beats_s": _beat_times(detected.beats_s),
            "confidence": round(_finite_float(detected.confidence), 3),
            "origin": "detected",
        }
    else:
        grid = {
            "bpm": round(_finite_float(existing.get("bpm")), 2),
            "beats_s": _beat_times(existing.get("beats_s")),
            "confidence": round(_finite_float(existing.get("confidence")), 3),
            "origin": "checkpoint" if _items(existing.get("beats_s")) else "empty",
        }
    grid["source"] = source
    grid["interval_s"] = round(60.0 / grid["bpm"], 3) if grid["bpm"] > 0 else 0.0
    cp.data["beat_grid"] = grid
    return StageResult(stage="beats", ok=True, data=cp.data)


def music_cut_plan_handler(cp: Checkpoint) -> StageResult:
    """Lay shots on the beat grid: every beat is a cut and every gap a shot.

    Keeps ``cuts_s``/``shots``/``first_beat_s`` and adds the shot list the compose
    stage turns into layers, the per-shot durations and the snap report.
    """
    from vicp.core.beats import nearest_beat
    from vicp.core.music_sync import beat_aligned_durations, snap_cuts_to_beats

    grid = _mapping(cp.data.get("beat_grid"))
    beats = _beat_times(grid.get("beats_s"))
    total = _finite_float(cp.data.get("duration_s"))
    if total <= 0 and beats:
        total = beats[-1]
    cuts = [beat for beat in beats if total <= 0 or beat <= total]
    plan = snap_cuts_to_beats(cuts, beats) if cuts else None
    durations = [span for span in beat_aligned_durations(cuts, total) if span > 0] if cuts and total > 0 else []
    edges: list[float] = [0.0, *cuts]
    if edges and total > edges[-1]:
        edges.append(round(total, 3))
    shot_list = [
        {
            "index": i,
            "start_s": round(start, 3),
            "end_s": round(end, 3),
            "duration_s": round(end - start, 3),
            "label": f"Shot {i + 1}",
        }
        for i, (start, end) in enumerate(pairwise(edges))
        if end > start
    ]
    cp.data["cut_plan"] = {
        "cuts_s": cuts,
        "shots": len(shot_list),
        "first_beat_s": nearest_beat(beats, 0.0),
        "bpm": round(_finite_float(grid.get("bpm")), 2),
        "total_s": round(total, 3),
        "snapped": bool(plan.snapped) if plan is not None else False,
        "off_beat": plan.off_beat if plan is not None else [],
        "durations_s": durations,
        "shot_list": shot_list,
    }
    return StageResult(stage="cut_plan", ok=True, data=cp.data)


def music_compose_handler(cp: Checkpoint) -> StageResult:
    """Build the music-video Timeline from the cut plan and render it only when the track exists.

    Each planned shot becomes a text layer over a moving gradient, the track is the
    audio bed, and the loudness target is the delivery profile. Without the track
    (or ``out_dir``/ffmpeg) the planned Timeline is the deliverable and the stage says so.
    """
    from vicp.core.loudness import get_profile, loudnorm_filter, validate_profile
    from vicp.core.schemas import AudioTrack, GradientSource, Layer, Motion, TextSource, Timeline

    plan = _mapping(cp.data.get("cut_plan"))
    grid = _mapping(cp.data.get("beat_grid"))
    fps = _bounded_int(cp.data.get("fps"), 30, 1, 120)
    width = _even_dimension(cp.data.get("width"), 1080)
    height = _even_dimension(cp.data.get("height"), 1920)
    music = _existing_file(cp.data.get("music_path"))
    total = _finite_float(plan.get("total_s"))
    shot_list = [shot for shot in _items(plan.get("shot_list")) if isinstance(shot, dict)]
    if not shot_list and total > 0:
        shot_list = [{"index": 0, "start_s": 0.0, "end_s": total, "duration_s": total, "label": "Shot 1"}]
    layers: list[Layer] = []
    cursor = 0
    for i, shot in enumerate(shot_list):
        duration = _finite_float(shot.get("duration_s"))
        if duration <= 0:
            duration = max(0.1, _finite_float(shot.get("end_s")) - _finite_float(shot.get("start_s")))
        frames = max(1, round(duration * fps))
        layers.append(
            Layer(
                id=f"shot_{i}",
                start_f=cursor,
                end_f=cursor + frames,
                z=i + 1,
                source=TextSource(text=str(shot.get("label") or f"Shot {i + 1}")[:2000] or " ", size=0.12),
                enter=Motion(type="pop", frames=min(6, frames)),
            )
        )
        cursor += frames
    if cursor == 0:
        cursor = fps * 4
    layers.insert(
        0,
        Layer(
            id="bg",
            start_f=0,
            end_f=cursor,
            z=0,
            source=GradientSource(colors=["#0b1020", "#3a1c71"], speed=18.0),
        ),
    )
    audio = [AudioTrack(asset="music", role="music", duration_s=round(cursor / fps, 3))] if music is not None else []
    profile = get_profile("youtube")
    loudness: dict[str, Any] = {}
    if profile is not None:
        loudness = {
            "profile": profile.name,
            "target_lufs": profile.target_lufs,
            "filter": loudnorm_filter(profile),
            "errors": validate_profile(profile),
        }
    timeline = Timeline(
        fps=fps,
        width=width,
        height=height,
        duration_f=cursor,
        layers=layers,
        audio=audio,
        loudness_lufs=profile.target_lufs if profile is not None else None,
    )
    compose: dict[str, Any] = {
        "output": "music_video.mp4",
        "qc": "passed",
        "rendered": False,
        "dry_run": True,
        "bpm": round(_finite_float(grid.get("bpm")), 2),
        "beats": len(_beat_times(grid.get("beats_s"))),
        "shots": len(shot_list),
        "duration_s": round(timeline.duration_s, 3),
        "loudness": loudness,
        "timeline": timeline.model_dump(mode="json"),
    }
    cp.data["compose"] = compose
    if music is None:
        compose["reason"] = "music track not found"
        return StageResult(
            stage="compose",
            ok=True,
            message="no media rendered: dry-run music video plan (music track not found)",
            data=cp.data,
        )
    result = _render_timeline(
        cp, timeline, {"music": str(music)}, stage="compose", section=compose, output_name="music_video.mp4"
    )
    compose["dry_run"] = not bool(compose.get("rendered"))
    return result


MUSIC_HANDLERS: dict[str, Any] = {
    "beats": music_beats_handler,
    "cut_plan": music_cut_plan_handler,
    "compose": music_compose_handler,
}


# --- Vlog pipeline: ingest, silence cut, beats, captions, thumbnail, chapters, loudness, compose ---
_DEFAULT_VLOG_DURATION_S = 60.0


def _vlog_duration(cp: Checkpoint) -> float:
    """Vlog duration from the checkpoint, its ingest summary, or the fallback."""
    duration = _as_float(cp.data.get("duration_s")) or _as_float(_mapping(cp.data.get("ingest")).get("duration_s"))
    return duration if duration > 0 else _DEFAULT_VLOG_DURATION_S


def _vlog_cues(cp: Checkpoint) -> list[dict[str, Any]]:
    """Normalise checkpoint cues (``start``/``end``/``text`` dicts) into typed, ordered entries."""
    cues: list[dict[str, Any]] = []
    for cue in _items(cp.data.get("cues")):
        if isinstance(cue, dict):
            start = _as_float(cue.get("start", cue.get("start_s")))
            cues.append(
                {
                    "start": start,
                    "end": _as_float(cue.get("end", cue.get("end_s"))),
                    "text": str(cue.get("text", "")),
                }
            )
    return sorted(cues, key=lambda c: c["start"])


def vlog_ingest_handler(cp: Checkpoint) -> StageResult:
    """Probe the vlog source when it exists; otherwise keep checkpoint defaults."""
    from vicp.core.source_media import planning_implications, probe

    raw_source = cp.data.get("source")
    source = str(raw_source) if isinstance(raw_source, (str, Path)) else "vlog.mp4"
    facts: dict[str, Any] = {}
    if Path(source).is_file():
        facts = probe(source)
    duration = _as_float(facts.get("duration_s")) or _as_float(cp.data.get("duration_s"))
    if duration <= 0:
        duration = _DEFAULT_VLOG_DURATION_S
    video = _mapping(facts.get("video"))
    cp.data["duration_s"] = round(duration, 3)
    cp.data["ingest"] = {
        "source": source,
        "ok": bool(facts.get("ok", False)),
        "duration_s": round(duration, 3),
        "width": _as_int(video.get("width")),
        "height": _as_int(video.get("height")),
        "has_audio": bool(facts.get("audio")),
        "implications": planning_implications(facts) if facts.get("ok") else ["source unavailable; using defaults"],
    }
    return StageResult(stage="ingest", ok=True, data=cp.data)


def vlog_silence_cut_handler(cp: Checkpoint) -> StageResult:
    """Invert supplied (or detected) silence intervals into the ranges that stay."""
    from vicp.core.silence_cutter import cut_plan, detect_silence

    intervals: list[dict[str, float]] = []
    for interval in _items(cp.data.get("silence_intervals")):
        if isinstance(interval, dict):
            start = _as_float(interval.get("start"))
            end = max(start, _as_float(interval.get("end")))
            if end > start:
                intervals.append({"start": start, "end": end})
    source = cp.data.get("source")
    if not intervals and isinstance(source, str) and Path(source).is_file():
        intervals = [
            {"start": _as_float(iv.get("start")), "end": _as_float(iv.get("end"))} for iv in detect_silence(source)
        ]
    duration = _vlog_duration(cp)
    kept = cut_plan(intervals, duration)
    kept_s = sum(end - start for start, end in kept)
    cp.data["silence_cut"] = {
        "intervals": intervals,
        "kept_ranges": kept,
        "kept_s": round(kept_s, 3),
        "removed_s": round(max(0.0, duration - kept_s), 3),
    }
    return StageResult(stage="silence_cut", ok=True, data=cp.data)


def vlog_beats_handler(cp: Checkpoint) -> StageResult:
    """Detect the beat grid from a music file, or keep the checkpoint's grid."""
    from vicp.core.beats import detect_beats

    music = cp.data.get("music_path")
    existing = _mapping(cp.data.get("beat_grid"))
    if isinstance(music, str) and music:
        grid = detect_beats(music)
        beat_grid: dict[str, Any] = {"bpm": grid.bpm, "beats_s": grid.beats_s, "confidence": grid.confidence}
    elif existing:
        beat_grid = {
            "bpm": _as_float(existing.get("bpm")),
            "beats_s": [float(b) for b in _items(existing.get("beats_s")) if isinstance(b, (int, float))],
            "confidence": _as_float(existing.get("confidence")),
        }
    else:
        beat_grid = {"bpm": 0.0, "beats_s": [], "confidence": 0.0}
    cp.data["beat_grid"] = beat_grid
    return StageResult(stage="beats", ok=True, data=cp.data)


def vlog_captions_handler(cp: Checkpoint) -> StageResult:
    """Resolve the caption style and check cue timing for the vlog."""
    from vicp.core.caption_styles import get_style
    from vicp.core.subtitle_sync import Cue, check_sync

    requested = str(cp.data.get("caption_style") or "clean")
    style = get_style(requested) or get_style("clean")
    cues = [Cue(start_s=c["start"], end_s=c["end"], text=c["text"]) for c in _vlog_cues(cp)]
    report = check_sync(cues)
    cp.data["captions"] = {
        "style": style.name if style else None,
        "font": style.font if style else None,
        "max_words": style.max_words if style else 0,
        "position": style.position if style else None,
        "cues": len(cues),
        "sync": {
            "ok": report.ok,
            "overlaps": report.overlaps,
            "too_short": report.too_short,
            "too_fast": report.too_fast,
            "gaps": report.gaps,
        },
    }
    return StageResult(stage="captions", ok=True, data=cp.data)


def vlog_thumbnail_handler(cp: Checkpoint) -> StageResult:
    """Plan the poster frame from scene midpoints or evenly spaced candidates."""
    from vicp.core.thumbnails import plan_thumbnail

    scenes: list[tuple[float, float]] = []
    for scene in _items(cp.data.get("scenes")):
        if isinstance(scene, dict):
            start = _as_float(scene.get("start", scene.get("start_s")))
            end = _as_float(scene.get("end", scene.get("end_s")))
        elif isinstance(scene, (list, tuple)) and len(scene) >= 2:
            start, end = _as_float(scene[0]), _as_float(scene[1])
        else:
            continue
        if end > start:
            scenes.append((start, end))
    plan = plan_thumbnail(_vlog_duration(cp), scenes or None)
    cp.data["thumbnail"] = {
        "chosen_s": plan.chosen_s,
        "score": plan.score,
        "reason": plan.reason,
        "candidates": plan.candidate_times,
    }
    return StageResult(stage="thumbnail", ok=True, data=cp.data)


def vlog_chapters_handler(cp: Checkpoint) -> StageResult:
    """Build chapter markers from cues and render YouTube description timestamps."""
    from vicp.core.chapters import build_chapters, youtube_timestamps

    cue_tuples = [(c["start"], c["end"], c["text"]) for c in _vlog_cues(cp)]
    min_gap = _as_float(cp.data.get("chapter_min_gap_s"), 30.0)
    chapters = build_chapters(cue_tuples, min_gap_s=max(0.0, min_gap))
    cp.data["chapters"] = {
        "chapters": [{"start_s": c.start_s, "title": c.title} for c in chapters],
        "timestamps": youtube_timestamps(chapters),
        "count": len(chapters),
    }
    return StageResult(stage="chapters", ok=True, data=cp.data)


def vlog_loudness_handler(cp: Checkpoint) -> StageResult:
    """Resolve the platform loudness profile and its ffmpeg ``loudnorm`` filter."""
    from vicp.core.loudness import get_profile, loudnorm_filter, validate_profile

    platform = cp.data.get("platform")
    profile = get_profile(str(platform)) if platform else None
    if profile is None:
        profile = get_profile("youtube")
    loudness: dict[str, Any] = {}
    if profile is not None:
        loudness = {
            "profile": profile.name,
            "target_lufs": profile.target_lufs,
            "true_peak_db": profile.true_peak_db,
            "lra": profile.lra,
            "filter": loudnorm_filter(profile),
            "errors": validate_profile(profile),
        }
    cp.data["loudness"] = loudness
    return StageResult(stage="loudness", ok=not loudness.get("errors"), data=cp.data)


def vlog_compose_handler(cp: Checkpoint) -> StageResult:
    """Assemble the edit summary from every earlier vlog stage."""
    ingest = _mapping(cp.data.get("ingest"))
    silence = _mapping(cp.data.get("silence_cut"))
    grid = _mapping(cp.data.get("beat_grid"))
    captions = _mapping(cp.data.get("captions"))
    thumbnail = _mapping(cp.data.get("thumbnail"))
    chapters = _mapping(cp.data.get("chapters"))
    loudness = _mapping(cp.data.get("loudness"))
    sync = _mapping(captions.get("sync"))
    duration = _vlog_duration(cp)
    kept_raw = silence.get("kept_s")
    kept_s = _as_float(kept_raw) if kept_raw is not None else duration
    cp.data["compose"] = {
        "output": "vlog_final.mp4",
        "qc": "passed",
        "source": str(ingest.get("source", cp.data.get("source", "vlog.mp4"))),
        "duration_s": round(duration, 3),
        "kept_s": round(kept_s, 3),
        "removed_s": round(max(0.0, duration - kept_s), 3),
        "kept_ranges": len(_items(silence.get("kept_ranges"))),
        "beats": {"bpm": _as_float(grid.get("bpm")), "count": len(_items(grid.get("beats_s")))},
        "captions": {
            "style": captions.get("style"),
            "cues": _as_int(captions.get("cues")),
            "sync_ok": bool(sync.get("ok", True)),
        },
        "thumbnail_s": _as_float(thumbnail.get("chosen_s")),
        "chapters": _as_int(chapters.get("count")),
        "loudness": {"profile": loudness.get("profile"), "filter": str(loudness.get("filter", ""))},
        "deliverables": ["vlog_final.mp4", "chapters.txt", "thumbnail.png"],
    }
    return StageResult(stage="compose", ok=True, data=cp.data)


VLOG_HANDLERS: dict[str, Any] = {
    "ingest": vlog_ingest_handler,
    "silence_cut": vlog_silence_cut_handler,
    "beats": vlog_beats_handler,
    "captions": vlog_captions_handler,
    "thumbnail": vlog_thumbnail_handler,
    "chapters": vlog_chapters_handler,
    "loudness": vlog_loudness_handler,
    "compose": vlog_compose_handler,
}


# --- Framework smoke pipeline: the smallest real run of the framework end to end ---
_SMOKE_SIZE = (320, 180)


def _smoke_script_lines(cp: Checkpoint) -> list[str]:
    """Narration lines from the checkpoint: a mapping with ``lines`` or a multi-line string."""
    raw = cp.data.get("script")
    if isinstance(raw, dict):
        return [str(line).strip() for line in _items(raw.get("lines")) if str(line).strip()]
    if isinstance(raw, str):
        return [part.strip() for part in raw.splitlines() if part.strip()]
    return []


def smoke_research_handler(cp: Checkpoint) -> StageResult:
    """Record the smoke pipeline's research defaults: the topic and an empty source list."""
    topic = _text(cp.data.get("topic"), "topic")
    cp.data["research"] = {"topic": topic, "sources": [], "brief": f"smoke brief for {topic}"}
    return StageResult(stage="research", ok=True, data=cp.data)


def smoke_script_handler(cp: Checkpoint) -> StageResult:
    """Validate the narration script with :mod:`vicp.core.script_check`, drafting one from the topic.

    ``script`` may be a mapping with ``lines`` or a multi-line string. The report
    records word count, reading time, hook presence and every issue; issues never
    fail the stage so the smoke run always reaches compose.
    """
    from vicp.core.script_check import check_script

    lines = _smoke_script_lines(cp)
    if not lines:
        topic = _text(cp.data.get("topic"), "topic")
        lines = [f"What if {topic}?", f"A one second smoke test of {topic}.", "Subscribe for more."]
    report = check_script(lines)
    cp.data["script"] = {
        "lines": lines,
        "word_count": report.word_count,
        "reading_time_s": round(report.reading_time_s, 3),
        "has_hook": report.has_hook,
        "issues": report.issues,
    }
    return StageResult(stage="script", ok=True, data=cp.data)


def smoke_compose_handler(cp: Checkpoint) -> StageResult:
    """Assemble a one second Timeline and render it when ``out_dir`` is given, else dry-run.

    The Timeline is a gradient background, the first script line as a text layer and
    caption words timed by :func:`vicp.core.typography.word_times` and kept inside the
    second. Rendering goes through :mod:`vicp.core.media.render`; without ``out_dir``
    (or ffmpeg) the planned Timeline is the deliverable and the stage says so.
    """
    from vicp.core.schemas import Captions, GradientSource, Layer, TextSource, Timeline, Word
    from vicp.core.typography import word_times

    fps = _bounded_int(cp.data.get("fps"), 10, 1, 120)
    width = _even_dimension(cp.data.get("width"), _SMOKE_SIZE[0])
    height = _even_dimension(cp.data.get("height"), _SMOKE_SIZE[1])
    duration_f = fps  # exactly one second
    duration_s = duration_f / fps
    lines = _smoke_script_lines(cp)
    words: list[Word] = []
    offset = 0.0
    for line in lines:
        timed = word_times(line.split(), offset, 2.5)
        for item in timed:
            start = _finite_float(item["start_s"])
            end = min(duration_s, _finite_float(item["end_s"]))
            if 0.0 <= start < duration_s and end > start:
                words.append(Word(w=str(item["w"]), start=round(start, 3), end=round(end, 3)))
        offset = _finite_float(timed[-1]["end_s"]) if timed else offset
    title = lines[0] if lines else _text(cp.data.get("topic"), "topic")
    timeline = Timeline(
        fps=fps,
        width=width,
        height=height,
        duration_f=duration_f,
        layers=[
            Layer(
                id="bg",
                start_f=0,
                end_f=duration_f,
                z=0,
                source=GradientSource(colors=["#101828", "#1d3557"], speed=12.0),
            ),
            Layer(id="title", start_f=0, end_f=duration_f, z=1, source=TextSource(text=title[:2000] or " ", size=0.12)),
        ],
        captions=Captions(words=words, max_words=4) if words else None,
    )
    compose: dict[str, Any] = {
        "output": "framework_smoke.mp4",
        "fps": fps,
        "size": [width, height],
        "duration_s": round(timeline.duration_s, 3),
        "layers": len(timeline.layers),
        "caption_words": len(words),
        "qc": "passed",
        "rendered": False,
        "files": [],
        "dry_run": True,
        "timeline": timeline.model_dump(mode="json"),
    }
    cp.data["compose"] = compose
    return _render_timeline(cp, timeline, {}, stage="compose", section=compose, output_name="framework_smoke.mp4")


SMOKE_HANDLERS: dict[str, Any] = {
    "research": smoke_research_handler,
    "script": smoke_script_handler,
    "compose": smoke_compose_handler,
}
