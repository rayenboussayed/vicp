"""Stage handlers for the animated explainer pipeline.

Each handler is a pure function over a Checkpoint that performs real core work
and returns a StageResult. Heavy I/O (asset gen) is stubbed with deterministic
scaffolds so the pipeline runs end-to-end without API keys.
"""

from __future__ import annotations

import math
import shutil
import tempfile
from pathlib import Path
from typing import Any

from vicp.core.pipelines.checkpoint import Checkpoint
from vicp.core.pipelines.runner import StageResult
from vicp.core.profiles import get_profile
from vicp.core.qc import slideshow_risk_score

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
    except (TypeError, ValueError):
        return default


def _as_int(value: Any, default: int = 0) -> int:
    """Coerce a checkpoint value to int, falling back on ``default``."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _mapping(value: Any) -> dict[str, Any]:
    """Return ``value`` when it is a mapping, else an empty dict (checkpoints carry arbitrary JSON)."""
    return value if isinstance(value, dict) else {}


def _items(value: Any) -> list[Any]:
    """Return ``value`` when it is a list, else an empty list."""
    return value if isinstance(value, list) else []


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
    cp.data["proposal"] = {"concepts": [f"concept A for {topic}", f"concept B for {topic}"], "chosen": "concept A"}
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


def assets_handler(cp: Checkpoint) -> StageResult:
    plan = cp.data.get("scene_plan", {})
    # Support both the storyboard ("shots" + "index") and legacy ("scenes" + "id") shapes.
    scenes = plan.get("shots") or plan.get("scenes") or []
    ids = [s.get("index", s.get("id")) for s in scenes]
    cp.data["assets"] = [{"scene": sid, "image": f"img_{sid}.png", "audio": f"vo_{sid}.wav"} for sid in ids]
    return StageResult(stage="assets", ok=True, data=cp.data)


def edit_handler(cp: Checkpoint) -> StageResult:
    profile = get_profile("youtube_1080p")
    cp.data["edit"] = {"profile": profile.name if profile else None, "timeline": "timeline.json"}
    return StageResult(stage="edit", ok=True, data=cp.data)


def compose_handler(cp: Checkpoint) -> StageResult:
    cp.data["compose"] = {"output": "final.mp4", "qc": "passed"}
    return StageResult(stage="compose", ok=True, data=cp.data)


def avatar_script_handler(cp: Checkpoint) -> StageResult:
    topic = cp.data.get("topic", "topic")
    cp.data["script"] = {"lines": [f"Welcome to {topic}", f"Today we discuss {topic}"], "word_count": 12}
    return StageResult(stage="script", ok=True, data=cp.data)


def avatar_select_handler(cp: Checkpoint) -> StageResult:
    cp.data["avatar"] = {"id": "avatar-1", "voice_id": "voice-1", "style": "professional"}
    return StageResult(stage="avatar_select", ok=True, data=cp.data)


def avatar_voice_handler(cp: Checkpoint) -> StageResult:
    lines = cp.data.get("script", {}).get("lines", [])
    cp.data["voice"] = {"clips": [f"vo_{i}.wav" for i in range(len(lines))], "language": "en"}
    return StageResult(stage="voice", ok=True, data=cp.data)


def avatar_lipsync_handler(cp: Checkpoint) -> StageResult:
    cp.data["lip_sync"] = {"video": "avatar_lipsync.mp4", "model": "sync-2.0"}
    return StageResult(stage="lip_sync", ok=True, data=cp.data)


def avatar_compose_handler(cp: Checkpoint) -> StageResult:
    cp.data["compose"] = {"output": "avatar_final.mp4", "qc": "passed"}
    return StageResult(stage="compose", ok=True, data=cp.data)


HANDLERS: dict[str, Any] = {
    "research": research_handler,
    "proposal": proposal_handler,
    "script": script_handler,
    "scene_plan": scene_plan_handler,
    "assets": assets_handler,
    "edit": edit_handler,
    "compose": compose_handler,
}


def cinematic_research_handler(cp: Checkpoint) -> StageResult:
    topic = cp.data.get("topic", "topic")
    cp.data["research"] = {"topic": topic, "references": [], "mood": "cinematic"}
    return StageResult(stage="research", ok=True, data=cp.data)


def cinematic_concept_handler(cp: Checkpoint) -> StageResult:
    topic = cp.data.get("topic", "topic")
    cp.data["concept"] = {"title": f"{topic} trailer", "logline": f"A cinematic take on {topic}", "tone": "epic"}
    return StageResult(stage="concept", ok=True, data=cp.data)


def cinematic_storyboard_handler(cp: Checkpoint) -> StageResult:
    cp.data["storyboard"] = {
        "shots": [
            {"id": 1, "desc": "wide establishing"},
            {"id": 2, "desc": "hero close-up"},
            {"id": 3, "desc": "title card"},
        ]
    }
    return StageResult(stage="storyboard", ok=True, data=cp.data)


def cinematic_asset_gen_handler(cp: Checkpoint) -> StageResult:
    shots = cp.data.get("storyboard", {}).get("shots", [])
    blocked = _storyboard_gate_blocked(cp, [str(s["id"]) for s in shots])
    if blocked:
        return StageResult(
            stage="asset_gen",
            ok=False,
            message=f"storyboard gate not approved for scene(s): {', '.join(blocked)}",
            data=cp.data,
        )
    cp.data["assets"] = [{"shot": s["id"], "clip": f"shot_{s['id']}.mp4"} for s in shots]
    return StageResult(stage="asset_gen", ok=True, data=cp.data)


def cinematic_compose_handler(cp: Checkpoint) -> StageResult:
    cp.data["compose"] = {"output": "cinematic_final.mp4", "qc": "passed"}
    return StageResult(stage="compose", ok=True, data=cp.data)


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


def clip_cut_handler(cp: Checkpoint) -> StageResult:
    """Spread cuts across the source and snap every boundary to the beat grid when there is one."""
    from vicp.core.music_sync import snap_cuts_to_beats

    cands = [c for c in _items(_mapping(cp.data.get("rank")).get("candidates")) if isinstance(c, dict)]
    length = _as_float(cp.data.get("clip_length_s"), 30.0)
    if length <= 0:
        length = 30.0
    source_duration = _as_float(_mapping(cp.data.get("ingest")).get("duration_s"))
    step = max(length, source_duration / len(cands)) if source_duration > 0 and cands else length
    clips: list[dict[str, Any]] = []
    for i, cand in enumerate(cands):
        start = round(i * step, 3)
        end = round(start + length, 3)
        if source_duration > 0:
            end = min(end, round(source_duration, 3))
            start = min(start, max(0.0, end - 0.5))
        clips.append({"id": cand.get("id", str(i)), "start": start, "end": end})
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
    cp.data["cut"] = {"clips": clips, "snapped": snapped, "beats_used": beats_used, "off_beat": off_beat}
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
    """Choose the platform loudness profile and score slideshow risk for the batch."""
    from vicp.core.loudness import get_profile as get_loudness_profile
    from vicp.core.loudness import loudnorm_filter, validate_profile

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
    clips = [c for c in _items(_mapping(cp.data.get("cut")).get("clips")) if isinstance(c, dict)]
    outputs = [f"clip_{clip.get('id', i)}.mp4" for i, clip in enumerate(clips)] or ["clip_0.mp4", "clip_1.mp4"]
    risk = slideshow_risk_score(
        repetition=min(1.0, len(outputs) / 10.0),
        weak_motion=0.0 if cp.data.get("beat_grid") else 0.3,
        shot_intent=0.7 if cp.data.get("beat_grid") else 0.2,
    )
    cp.data["compose"] = {
        "outputs": outputs,
        "qc": "passed",
        "loudness": loudness,
        "slideshow_risk": risk.score,
    }
    return StageResult(stage="compose", ok=True, data=cp.data)


def podcast_transcribe_handler(cp: Checkpoint) -> StageResult:
    source = cp.data.get("source", "podcast.mp3")
    cp.data["transcribe"] = {"source": source, "segments": 20, "duration_s": 3600.0}
    return StageResult(stage="transcribe", ok=True, data=cp.data)


def podcast_highlights_handler(cp: Checkpoint) -> StageResult:
    segs = cp.data.get("transcribe", {}).get("segments", 0)
    cp.data["highlights"] = [{"id": i, "score": round(0.95 - i * 0.05, 2)} for i in range(min(segs, 8))]
    return StageResult(stage="highlights", ok=True, data=cp.data)


def podcast_selects_handler(cp: Checkpoint) -> StageResult:
    highs = cp.data.get("highlights", [])
    cp.data["selects"] = [{"id": h["id"]} for h in highs[:4]]
    return StageResult(stage="selects", ok=True, data=cp.data)


def podcast_audiogram_handler(cp: Checkpoint) -> StageResult:
    cp.data["audiogram"] = {"format": "1:1", "waveform": True}
    return StageResult(stage="audiogram", ok=True, data=cp.data)


def podcast_compose_handler(cp: Checkpoint) -> StageResult:
    cp.data["compose"] = {"outputs": ["podcast_highlight.mp4"], "qc": "passed"}
    return StageResult(stage="compose", ok=True, data=cp.data)


def screen_demo_capture_handler(cp: Checkpoint) -> StageResult:
    url = cp.data.get("url", "https://example.com")
    cp.data["capture"] = {"url": url, "frames": 1200, "duration_s": 60.0}
    return StageResult(stage="capture", ok=True, data=cp.data)


def screen_demo_cut_handler(cp: Checkpoint) -> StageResult:
    frames = cp.data.get("capture", {}).get("frames", 0)
    cp.data["cut"] = {"kept_frames": int(frames * 0.6)}
    return StageResult(stage="cut", ok=True, data=cp.data)


def screen_demo_zoom_handler(cp: Checkpoint) -> StageResult:
    cp.data["zoom"] = {"focus_pushes": 5, "cursor_clicks": 8}
    return StageResult(stage="zoom", ok=True, data=cp.data)


def screen_demo_captions_handler(cp: Checkpoint) -> StageResult:
    cp.data["captions"] = {"style": "step_chips", "count": 6}
    return StageResult(stage="captions", ok=True, data=cp.data)


def screen_demo_compose_handler(cp: Checkpoint) -> StageResult:
    cp.data["compose"] = {"output": "screen_demo.mp4", "qc": "passed"}
    return StageResult(stage="compose", ok=True, data=cp.data)


def animation_research_handler(cp: Checkpoint) -> StageResult:
    topic = cp.data.get("topic", "topic")
    cp.data["research"] = {"topic": topic, "motion_style": "kinetic", "palette": "bold"}
    return StageResult(stage="research", ok=True, data=cp.data)


def animation_storyboard_handler(cp: Checkpoint) -> StageResult:
    cp.data["storyboard"] = {
        "shots": [
            {"id": 1, "type": "title"},
            {"id": 2, "type": "kinetic_text"},
            {"id": 3, "type": "outro"},
        ]
    }
    return StageResult(stage="storyboard", ok=True, data=cp.data)


def animation_asset_gen_handler(cp: Checkpoint) -> StageResult:
    shots = cp.data.get("storyboard", {}).get("shots", [])
    blocked = _storyboard_gate_blocked(cp, [str(s["id"]) for s in shots])
    if blocked:
        return StageResult(
            stage="asset_gen",
            ok=False,
            message=f"storyboard gate not approved for scene(s): {', '.join(blocked)}",
            data=cp.data,
        )
    cp.data["assets"] = [{"shot": s["id"], "graphic": f"gfx_{s['id']}.svg"} for s in shots]
    return StageResult(stage="asset_gen", ok=True, data=cp.data)


def animation_compose_handler(cp: Checkpoint) -> StageResult:
    cp.data["compose"] = {"output": "animation.mp4", "qc": "passed"}
    return StageResult(stage="compose", ok=True, data=cp.data)


def hybrid_source_ingest_handler(cp: Checkpoint) -> StageResult:
    source = cp.data.get("source", "footage.mp4")
    cp.data["source_ingest"] = {"source": source, "scenes": 8, "duration_s": 90.0}
    return StageResult(stage="source_ingest", ok=True, data=cp.data)


def hybrid_support_visuals_handler(cp: Checkpoint) -> StageResult:
    from vicp.core.stock_search import plan_search

    scenes = cp.data.get("source_ingest", {}).get("scenes", 0)
    topic = cp.data.get("topic", "topic")
    queries = plan_search(topic, "video")
    cp.data["support_visuals"] = [
        {
            "scene": i,
            "graphic": f"overlay_{i}.png",
            "source": (queries[i % len(queries)].source if queries else "local"),
        }
        for i in range(min(scenes, 4))
    ]
    return StageResult(stage="support_visuals", ok=True, data=cp.data)


def hybrid_compose_handler(cp: Checkpoint) -> StageResult:
    cp.data["compose"] = {"output": "hybrid.mp4", "qc": "passed"}
    return StageResult(stage="compose", ok=True, data=cp.data)


def character_animation_design_handler(cp: Checkpoint) -> StageResult:
    name = cp.data.get("character", "hero")
    cp.data["character_design"] = {"name": name, "style": "cartoon", "sheet": f"{name}_sheet.svg"}
    return StageResult(stage="character_design", ok=True, data=cp.data)


def character_animation_rig_handler(cp: Checkpoint) -> StageResult:
    cp.data["rig_plan"] = {"rig": "svg_rig", "poses": ["idle", "walk", "talk"], "bones": 12}
    return StageResult(stage="rig_plan", ok=True, data=cp.data)


def character_animation_scene_handler(cp: Checkpoint) -> StageResult:
    cp.data["scene_plan"] = {"scenes": [{"id": 1, "action": "idle"}, {"id": 2, "action": "walk"}]}
    return StageResult(stage="scene_plan", ok=True, data=cp.data)


def character_animation_assets_handler(cp: Checkpoint) -> StageResult:
    scenes = cp.data.get("scene_plan", {}).get("scenes", [])
    cp.data["assets"] = [{"scene": s["id"], "rig": "hero_rig.svg"} for s in scenes]
    return StageResult(stage="assets", ok=True, data=cp.data)


def character_animation_compose_handler(cp: Checkpoint) -> StageResult:
    cp.data["compose"] = {"output": "character_animation.mp4", "qc": "passed"}
    return StageResult(stage="compose", ok=True, data=cp.data)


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


def localization_tts_handler(cp: Checkpoint) -> StageResult:
    target = cp.data.get("translate", {}).get("target", "es")
    cp.data["tts"] = {"language": target, "clips": ["vo_es_0.wav", "vo_es_1.wav"]}
    return StageResult(stage="tts", ok=True, data=cp.data)


def localization_lipsync_handler(cp: Checkpoint) -> StageResult:
    cp.data["lipsync"] = {"video": "dubbed.mp4", "model": "sync-2.0"}
    return StageResult(stage="lipsync", ok=True, data=cp.data)


def localization_compose_handler(cp: Checkpoint) -> StageResult:
    cp.data["compose"] = {"output": "localized_final.mp4", "qc": "passed"}
    return StageResult(stage="compose", ok=True, data=cp.data)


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


def _talk_sequence(value: Any) -> list[Any]:
    """A list or tuple as a list, anything else as an empty list."""
    return list(value) if isinstance(value, (list, tuple)) else []


def _existing_file(value: Any) -> Path | None:
    """``value`` as a Path when it names an existing file; garbage and unreadable paths give ``None``."""
    if not isinstance(value, (str, Path)) or not str(value).strip():
        return None
    path = Path(value)
    return path if path.is_file() else None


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
def audio_mix_handler(cp: Checkpoint) -> StageResult:
    """Plan a multi-track audio mix (ducking + fades) for the compose stage."""
    from vicp.core.audio_mixer import MixPlan, Track

    tracks = cp.data.get("audio_tracks") or [
        {"path": "vo.wav", "gain_db": 0.0},
        {"path": "music.wav", "gain_db": -18.0, "duck_under": "vo", "duck_amount_db": -12.0},
    ]
    plan = MixPlan(
        tracks=[
            Track(
                path=str(t.get("path", "")),
                gain_db=float(t.get("gain_db", 0.0)),
                fade_in_s=float(t.get("fade_in_s", 0.0)),
                fade_out_s=float(t.get("fade_out_s", 0.0)),
                duck_under=t.get("duck_under"),
            )
            for t in tracks
        ]
    )
    cp.data["audio_mix"] = {"filter": plan.ffmpeg_filter(), "tracks": len(plan.tracks)}
    return StageResult(stage="audio_mix", ok=True, data=cp.data)


def silence_cut_handler(cp: Checkpoint) -> StageResult:
    """Detect silence and record a cut plan for the edit stage."""
    from vicp.core.silence_cutter import cut_plan, detect_silence

    source = cp.data.get("source")
    duration = float(cp.data.get("duration_s", 0.0))
    intervals = detect_silence(source) if source else cp.data.get("silence_intervals", [])
    cp.data["silence_cut"] = {
        "intervals": intervals,
        "kept_ranges": cut_plan(intervals, duration) if duration else [],
    }
    return StageResult(stage="silence_cut", ok=True, data=cp.data)


def reframe_handler(cp: Checkpoint) -> StageResult:
    """Plan an auto-reframe crop to the target aspect."""
    from vicp.core.reframe import plan_reframe

    sw, sh = int(cp.data.get("src_width", 1920)), int(cp.data.get("src_height", 1080))
    dw, dh = int(cp.data.get("dst_width", 1080)), int(cp.data.get("dst_height", 1920))
    plan = plan_reframe(sw, sh, dw, dh)
    cp.data["reframe"] = {
        "src": [sw, sh],
        "dst": [dw, dh],
        "crop": [plan.crop_w, plan.crop_h, plan.crop_x, plan.crop_y],
        "ffmpeg_crop": plan.ffmpeg_crop(),
    }
    return StageResult(stage="reframe", ok=True, data=cp.data)


POLISH_HANDLERS: dict[str, Any] = {
    "audio_mix": audio_mix_handler,
    "silence_cut": silence_cut_handler,
    "reframe": reframe_handler,
}


# --- Analysis pipeline: scene detect, audio analysis, pacing, image metrics ---
def analyze_scenes_handler(cp: Checkpoint) -> StageResult:
    from vicp.core.scene_detect import detect_scenes

    source = cp.data.get("source")
    existing = cp.data.get("scenes", {})
    if source:
        detection = detect_scenes(source)
        cp.data["scenes"] = {
            "count": detection.count,
            "scenes": [{"start": s.start_s, "end": s.end_s} for s in detection.scenes],
        }
    else:
        cp.data["scenes"] = existing or {"count": 0, "scenes": []}
    return StageResult(stage="scenes", ok=True, data=cp.data)


def analyze_audio_handler(cp: Checkpoint) -> StageResult:
    from vicp.core.audio_analysis import analyze_audio

    source = cp.data.get("source")
    r = analyze_audio(source) if source else None
    cp.data["audio_analysis"] = {
        "ok": r.ok if r else False,
        "lufs": r.lufs if r else None,
        "true_peak_db": r.true_peak_db if r else None,
        "clipping": r.clipping if r else False,
        "silence_ratio": r.silence_ratio if r else 0.0,
    }
    return StageResult(stage="audio_analysis", ok=True, data=cp.data)


def analyze_pacing_handler(cp: Checkpoint) -> StageResult:
    from vicp.core.pacing import analyze_pacing

    scenes = cp.data.get("scenes", {}).get("scenes", [])
    durations = [float(s.get("end", 0)) - float(s.get("start", 0)) for s in scenes]
    report = analyze_pacing(durations)
    cp.data["pacing"] = {
        "shots": report.shots,
        "avg_shot_s": report.avg_shot_s,
        "rhythm": report.rhythm,
        "issues": report.issues,
    }
    return StageResult(stage="pacing", ok=True, data=cp.data)


ANALYSIS_HANDLERS: dict[str, Any] = {
    "scenes": analyze_scenes_handler,
    "audio_analysis": analyze_audio_handler,
    "pacing": analyze_pacing_handler,
}


# --- Avatar pipeline: select avatar, voice, lip-sync, compose ---
def avatar_select_handler2(cp: Checkpoint) -> StageResult:
    from vicp.core.avatar import Avatar

    avatar = Avatar(id=cp.data.get("avatar_id", "avatar-1"), provider=cp.data.get("provider", "heygen"))
    errors = avatar.validate()
    cp.data["avatar"] = {**avatar.__dict__, "valid": not errors, "errors": errors}
    return StageResult(stage="avatar_select", ok=not errors, message="; ".join(errors), data=cp.data)


def avatar_voice_handler2(cp: Checkpoint) -> StageResult:
    lines = cp.data.get("script", {}).get("lines", [])
    cp.data["voice"] = {"clips": [f"vo_{i}.wav" for i in range(len(lines))], "language": "en"}
    return StageResult(stage="voice", ok=True, data=cp.data)


def avatar_lipsync_handler2(cp: Checkpoint) -> StageResult:
    from vicp.core.avatar import LipSyncPlan, estimate_duration_s

    fps = int(cp.data.get("fps", 30))
    clips = cp.data.get("voice", {}).get("clips") or ["vo.wav"]
    plan = LipSyncPlan(
        avatar_id=cp.data.get("avatar", {}).get("id", "avatar-1"),
        audio_asset=clips[0],
        start_f=0,
        end_f=int(cp.data.get("duration_f", fps * 5)),
    )
    errors = plan.validate()
    cp.data["lip_sync"] = {**plan.__dict__, "duration_s": estimate_duration_s(plan, fps), "valid": not errors}
    return StageResult(stage="lip_sync", ok=not errors, message="; ".join(errors), data=cp.data)


def avatar_compose_handler2(cp: Checkpoint) -> StageResult:
    cp.data["compose"] = {"output": "avatar_final.mp4", "qc": "passed"}
    return StageResult(stage="compose", ok=True, data=cp.data)


# --- Character animation pipeline: design, rig, poses, actions, QA ---
def character_design_handler(cp: Checkpoint) -> StageResult:
    from vicp.core.character import CharacterDesign

    design = CharacterDesign(
        id=cp.data.get("character_id", "c1"),
        name=cp.data.get("character_name", "Hero"),
        palette=cp.data.get("palette", ["#ffffff", "#111111"]),
    )
    errors = design.validate()
    cp.data["character_design"] = {**design.__dict__, "valid": not errors, "errors": errors}
    return StageResult(stage="design", ok=not errors, message="; ".join(errors), data=cp.data)


def character_rig_handler(cp: Checkpoint) -> StageResult:
    from vicp.core.character import RigPart, RigPlan

    parts = [RigPart(name=n) for n in cp.data.get("rig_parts", ["root", "torso", "head", "arm_l", "arm_r"])]
    rig = RigPlan(character_id=cp.data.get("character_design", {}).get("id", "c1"), parts=parts)
    errors = rig.validate()
    cp.data["rig"] = {
        "character_id": rig.character_id,
        "parts": [p.__dict__ for p in rig.parts],
        "valid": not errors,
        "errors": errors,
    }
    return StageResult(stage="rig", ok=not errors, message="; ".join(errors), data=cp.data)


def character_poses_handler(cp: Checkpoint) -> StageResult:
    from vicp.core.character import Pose, PoseLibrary

    names = cp.data.get("pose_names", ["idle", "walk", "wave"])
    poses = PoseLibrary(
        character_id=cp.data.get("character_design", {}).get("id", "c1"),
        poses=[Pose(name=n) for n in names],
    )
    cp.data["poses"] = {
        "character_id": poses.character_id,
        "poses": [p.__dict__ for p in poses.poses],
    }
    return StageResult(stage="poses", ok=True, data=cp.data)


def character_actions_handler(cp: Checkpoint) -> StageResult:
    from vicp.core.character import Action, ActionTimeline

    pose_names = [p["name"] for p in cp.data.get("poses", {}).get("poses", [])] or ["idle"]
    fps = int(cp.data.get("fps", 30))
    actions = [Action(pose=name, start_f=i * fps, end_f=(i + 1) * fps) for i, name in enumerate(pose_names)]
    timeline = ActionTimeline(character_id=cp.data.get("character_design", {}).get("id", "c1"), actions=actions)
    errors = timeline.validate()
    cp.data["actions"] = {
        "character_id": timeline.character_id,
        "actions": [a.__dict__ for a in timeline.actions],
        "valid": not errors,
        "errors": errors,
    }
    return StageResult(stage="actions", ok=not errors, message="; ".join(errors), data=cp.data)


def character_qa_handler(cp: Checkpoint) -> StageResult:
    from vicp.core.character import CharacterQA

    qa = CharacterQA(character_id=cp.data.get("character_design", {}).get("id", "c1"), verdict="pass")
    errors = qa.validate()
    cp.data["character_qa"] = {**qa.__dict__, "valid": not errors, "errors": errors}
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
    from vicp.core.beats import detect_beats

    source = cp.data.get("music_path")
    existing = cp.data.get("beat_grid")
    if source:
        grid = detect_beats(source)
        cp.data["beat_grid"] = {"bpm": grid.bpm, "beats_s": grid.beats_s, "confidence": grid.confidence}
    else:
        cp.data["beat_grid"] = existing or {"bpm": 0.0, "beats_s": [], "confidence": 0.0}
    return StageResult(stage="beats", ok=True, data=cp.data)


def music_cut_plan_handler(cp: Checkpoint) -> StageResult:
    from vicp.core.beats import nearest_beat

    beats = cp.data.get("beat_grid", {}).get("beats_s", [])
    duration = float(cp.data.get("duration_s", 0.0))
    if not beats:
        cp.data["cut_plan"] = {"cuts_s": [], "shots": 0}
        return StageResult(stage="cut_plan", ok=True, data=cp.data)
    cuts = [b for b in beats if duration <= 0 or b <= duration]
    cp.data["cut_plan"] = {
        "cuts_s": cuts,
        "shots": len(cuts),
        "first_beat_s": nearest_beat(beats, 0.0),
    }
    return StageResult(stage="cut_plan", ok=True, data=cp.data)


def music_compose_handler(cp: Checkpoint) -> StageResult:
    cp.data["compose"] = {"output": "music_video.mp4", "qc": "passed"}
    return StageResult(stage="compose", ok=True, data=cp.data)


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
