"""Reference-driven creation: analyze a reference video -> differentiated concepts."""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vicp.core.analysis_tools import scene_summary
from vicp.core.scene_detect import detect_scenes
from vicp.core.transcript import parse_transcript
from vicp.core.video_analysis_brief import enrich_brief


@dataclass
class ReferenceAnalysis:
    path: str
    facts: dict[str, Any] = field(default_factory=dict)
    concepts: list[dict[str, Any]] = field(default_factory=list)
    estimated_cost_usd: float = 0.0


# Pacing thresholds behind the style tags (cuts per minute, words per minute, seconds per shot).
_FAST_CUT_CPM = 40.0
_SLOW_BURN_CPM = 10.0
_DIALOGUE_WPM = 120.0
_LONG_TAKE_S = 10.0
_MONTAGE_SCENES = 8


def _seconds(value: Any) -> float:
    """Coerce a cue/scene boundary or JSON number to float, defaulting to 0.0."""
    if isinstance(value, bool):
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return 0.0
    return 0.0


def _sidecar_cues(path: str | Path) -> list[tuple[float, float, str]]:
    """Read the SRT sidecar with the same stem as *path* (empty when absent)."""
    try:
        text = Path(path).with_suffix(".srt").read_text(encoding="utf-8", errors="replace")
    except (OSError, ValueError):
        return []
    return [(cue.start_s, cue.end_s, cue.text) for cue in parse_transcript(text)]


def _detected_scenes(path: str | Path) -> list[tuple[float, float]]:
    """Detect scene boundaries when both the media and ffmpeg are available."""
    if not Path(path).is_file() or shutil.which("ffmpeg") is None:
        return []
    return [(scene.start_s, scene.end_s) for scene in detect_scenes(path).scenes]


def _style_tags(
    *,
    cuts_per_minute: float,
    mean_shot_s: float,
    word_count: int,
    words_per_minute: float,
    has_scenes: bool,
) -> list[str]:
    """Deterministic style tags from measured pacing and speech density."""
    tags: list[str] = []
    if cuts_per_minute > _FAST_CUT_CPM:
        tags.append("fast-cut")
    elif 0.0 < cuts_per_minute < _SLOW_BURN_CPM:
        tags.append("slow-burn")
    if words_per_minute >= _DIALOGUE_WPM:
        tags.append("dialogue-heavy")
    elif word_count == 0 and has_scenes:
        tags.append("visual-only")
    if mean_shot_s >= _LONG_TAKE_S:
        tags.append("long-take")
    return tags


def analyze_reference(
    path: str | Path,
    *,
    transcript_cues: list[tuple[float, float, str]] | None = None,
) -> dict[str, Any]:
    """Analyze a reference video into an enriched brief.

    Probes the media when it exists, detects scenes when ffmpeg is available,
    reads transcript cues (explicit ones first, else an SRT sidecar with the
    same stem), derives pacing, keyframe timestamps (scene midpoints) and style
    tags, and hands everything to
    :func:`vicp.core.video_analysis_brief.enrich_brief`. A missing or
    unreadable file never raises: the brief is then built from the cues and
    scenes that are known, with ``probed`` set to ``False``.
    """
    source = str(path)
    cues = list(transcript_cues) if transcript_cues is not None else _sidecar_cues(source)
    scenes = _detected_scenes(source)

    stats = scene_summary(scenes)
    total_scene_s = float(stats["total_duration"])
    cuts_per_minute = int(stats["count"]) / (total_scene_s / 60.0) if total_scene_s > 0 else 0.0
    mean_shot_s = float(stats["avg_duration"])

    word_count = sum(len(text.split()) for _start, _end, text in cues)
    span_s = max([0.0, *(_seconds(end) for _start, end, _text in cues), *(_seconds(end) for _start, end in scenes)])
    words_per_minute = word_count / span_s * 60.0 if span_s > 0 else 0.0
    tags = _style_tags(
        cuts_per_minute=cuts_per_minute,
        mean_shot_s=mean_shot_s,
        word_count=word_count,
        words_per_minute=words_per_minute,
        has_scenes=bool(scenes),
    )

    keyframe_times_s = [round((start + end) / 2.0, 3) for start, end in scenes]
    brief = enrich_brief(
        source,
        transcript_cues=cues,
        scenes=scenes,
        keyframes=[f"{time:.3f}" for time in keyframe_times_s],
        style_tags=tags,
    )
    brief["keyframe_times_s"] = keyframe_times_s
    return brief


def _pacing_of(brief: dict[str, Any]) -> tuple[float, float, int]:
    """(cuts/min, mean shot s, scene count) from a brief's pacing block."""
    pacing = brief.get("pacing")
    data = pacing if isinstance(pacing, dict) else {}
    return (
        _seconds(data.get("cuts_per_minute")),
        _seconds(data.get("mean_shot_length_s")),
        int(_seconds(data.get("scene_count"))),
    )


def _pacing_concept(cuts_per_minute: float, mean_shot_s: float, scene_count: int) -> dict[str, str]:
    if cuts_per_minute > _FAST_CUT_CPM:
        return {
            "name": "ride-the-cuts",
            "angle": "mirror the rapid cutting on a new subject",
            "why": f"{cuts_per_minute:.1f} cuts/min at {mean_shot_s:.1f} s per shot",
        }
    if 0.0 < cuts_per_minute < _SLOW_BURN_CPM:
        return {
            "name": "let-it-breathe",
            "angle": "keep the long holds and rebuild the story around them",
            "why": f"only {cuts_per_minute:.1f} cuts/min, mean shot {mean_shot_s:.1f} s",
        }
    if scene_count:
        return {
            "name": "match-the-cut",
            "angle": "keep the reference rhythm and swap in a new topic",
            "why": f"{scene_count} scenes at {cuts_per_minute:.1f} cuts/min",
        }
    return {
        "name": "measure-first",
        "angle": "establish the rhythm before remixing it",
        "why": "no scenes measured in the reference yet",
    }


def _speech_concept(word_count: int, speaking_rate: float) -> dict[str, str]:
    if word_count:
        return {
            "name": "talk-led",
            "angle": "keep the spoken beats and restage what is on screen",
            "why": f"{word_count} transcript words at {speaking_rate:.0f} wpm",
        }
    return {
        "name": "picture-led",
        "angle": "carry the story with images, captions and sound only",
        "why": "the reference has no transcript",
    }


def _duration_concept(duration_s: float) -> dict[str, str]:
    if duration_s >= 120.0:
        return {
            "name": "chapter-it",
            "angle": "keep the arc but split it into chapters",
            "why": f"{duration_s:.0f} s reference is long-form",
        }
    if duration_s >= 60.0:
        return {
            "name": "keep-the-arc",
            "angle": "keep the full-length structure and tighten every beat",
            "why": f"{duration_s:.0f} s reference",
        }
    if duration_s > 0:
        return {
            "name": "compress-and-punch",
            "angle": "keep the structure and deliver it in a shorter runtime",
            "why": f"{duration_s:.0f} s reference fits a short",
        }
    return {
        "name": "hook-first",
        "angle": "open on the strongest moment and earn the next one",
        "why": "duration unknown, so lead with the hook",
    }


def propose_concepts(brief: dict[str, Any], n: int = 3) -> list[dict[str, str]]:
    """Return ``n`` differentiated concepts derived deterministically from *brief*.

    Each concept has a ``name``, an ``angle`` (what to do differently) and a
    ``why`` quoting the brief facts that motivated it. No LLM and no
    randomness: the same brief always yields the same concepts.
    """
    if n <= 0:
        return []
    cuts_per_minute, mean_shot_s, scene_count = _pacing_of(brief)
    duration_s = _seconds(brief.get("duration_s"))
    word_count = int(_seconds(brief.get("word_count")))
    speaking_rate = _seconds(brief.get("speaking_rate_wpm"))
    raw_tags = brief.get("style_tags")
    tags = [str(tag) for tag in raw_tags] if isinstance(raw_tags, list) else []

    candidates: list[dict[str, str] | None] = [
        _pacing_concept(cuts_per_minute, mean_shot_s, scene_count),
        _speech_concept(word_count, speaking_rate),
        {
            "name": "style-lock",
            "angle": "keep the reference's visual language while changing the content",
            "why": f"reference style: {', '.join(tags)}",
        }
        if tags
        else None,
        {
            "name": "trim-the-lines",
            "angle": "cut every line down to its strongest sentence",
            "why": "the reference is dialogue-heavy",
        }
        if "dialogue-heavy" in tags or speaking_rate >= _DIALOGUE_WPM
        else None,
        {
            "name": "scene-remix",
            "angle": "rebuild the scene order around a new argument",
            "why": f"{scene_count} scenes to remix",
        }
        if scene_count >= _MONTAGE_SCENES
        else None,
        _duration_concept(duration_s),
        {
            "name": "budget-pass",
            "angle": "keep the structure with cheaper visuals",
            "why": "same shape, lower production cost",
        },
    ]

    concepts: list[dict[str, str]] = []
    seen: set[str] = set()
    for candidate in candidates:
        if candidate is None or candidate["name"] in seen:
            continue
        concepts.append(candidate)
        seen.add(candidate["name"])
        if len(concepts) == n:
            return concepts
    variant = 1
    while len(concepts) < n:
        concepts.append(
            {
                "name": f"variation-{variant}",
                "angle": f"remix pass {variant}: change the subject, keep the grammar",
                "why": "fills the requested concept count",
            }
        )
        variant += 1
    return concepts
