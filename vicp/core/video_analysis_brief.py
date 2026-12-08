"""Video analysis brief (OpenMontage): structured reference-video analysis."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from vicp.core.analysis_tools import scene_summary, transcript_stats
from vicp.core.qc import inspect_media


@dataclass
class VideoAnalysisBrief:
    path: str
    facts: dict[str, Any] = field(default_factory=dict)
    transcript: str = ""
    pacing: dict[str, Any] = field(default_factory=dict)
    scenes: list[dict[str, Any]] = field(default_factory=list)
    style_notes: list[str] = field(default_factory=list)


def analyze(path: str) -> VideoAnalysisBrief:
    facts = inspect_media(path)
    return VideoAnalysisBrief(path=path, facts=facts)


def _as_float(value: Any) -> float:
    """Coerce a probe/JSON value to float, defaulting to 0.0."""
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


def _parse_fps(value: Any) -> float:
    """Parse an ffprobe frame rate such as ``30000/1001`` into fps."""
    if not isinstance(value, str) or not value.strip():
        return 0.0
    numerator, _, denominator = value.strip().partition("/")
    if not denominator:
        return _as_float(numerator)
    den = _as_float(denominator)
    return _as_float(numerator) / den if den else 0.0


def _video_stream(facts: dict[str, Any]) -> dict[str, Any]:
    streams = facts.get("streams")
    if isinstance(streams, list):
        for stream in streams:
            if isinstance(stream, dict) and stream.get("codec_type") == "video":
                return stream
    return {}


def _probe_duration(facts: dict[str, Any]) -> float:
    fmt = facts.get("format")
    return _as_float(fmt.get("duration")) if isinstance(fmt, dict) else 0.0


def _normalise_scenes(scenes: list[tuple[float, float]] | None) -> list[dict[str, Any]]:
    """Turn ``(start, end)`` pairs into ordered scene dicts with durations."""
    normalised: list[dict[str, Any]] = []
    for start, end in sorted(scenes or [], key=lambda scene: scene[0]):
        start_s = _as_float(start)
        end_s = _as_float(end)
        normalised.append(
            {
                "index": len(normalised),
                "start_s": round(start_s, 3),
                "end_s": round(end_s, 3),
                "duration_s": round(max(0.0, end_s - start_s), 3),
            }
        )
    return normalised


def _join_cues(cues: list[tuple[float, float, str]] | None) -> str:
    return " ".join(text.strip() for _start, _end, text in cues or [] if text.strip())


def _speech_seconds(cues: list[tuple[float, float, str]] | None) -> float:
    """Total spoken time across cues (silences between cues excluded)."""
    return sum(max(0.0, _as_float(end) - _as_float(start)) for start, end, _text in cues or [])


def _clean_tags(tags: list[str] | None) -> list[str]:
    seen: set[str] = set()
    cleaned: list[str] = []
    for tag in tags or []:
        value = tag.strip()
        if value and value not in seen:
            seen.add(value)
            cleaned.append(value)
    return cleaned


def _plural(count: int, word: str) -> str:
    return f"{count} {word}{'' if count == 1 else 's'}"


def _summary(
    *,
    probed: bool,
    duration_s: float,
    width: int,
    height: int,
    fps: float,
    codec: str,
    word_count: int,
    speaking_rate: float,
    scene_count: int,
    cuts_per_minute: float,
    mean_shot_length: float,
    style_tags: list[str],
    keyframe_count: int,
) -> str:
    """Deterministic one-paragraph summary of the brief's facts."""
    if probed:
        source = f"{duration_s:.1f} s video"
        if width and height:
            source += f" ({width}x{height})"
        if fps:
            source += f" at {fps:g} fps"
        if codec:
            source += f", {codec}"
    else:
        source = "unprobed source"
        if duration_s:
            source += f" ({duration_s:.1f} s from supplied cues/scenes)"
    transcript = (
        f"{_plural(word_count, 'transcript word')} at {speaking_rate:.1f} wpm" if word_count else "no transcript"
    )
    pacing = (
        f"{_plural(scene_count, 'scene')}, mean shot {mean_shot_length:.1f} s ({cuts_per_minute:.1f} cuts/min)"
        if scene_count
        else "no scenes"
    )
    style = f"style: {', '.join(style_tags)}" if style_tags else "no style tags"
    keyframes = _plural(keyframe_count, "keyframe") if keyframe_count else "no keyframes"
    sentence = f"{source}; {transcript}; {pacing}; {style}; {keyframes}."
    return sentence[:1].upper() + sentence[1:]


def enrich_brief(
    source: str,
    transcript_cues: list[tuple[float, float, str]] | None = None,
    scenes: list[tuple[float, float]] | None = None,
    keyframes: list[str] | None = None,
    style_tags: list[str] | None = None,
) -> dict[str, Any]:
    """Build a complete analysis brief from a source and optional analysis inputs.

    The source is probed when it exists; transcript, scenes, keyframes and
    style come from the supplied inputs, so a brief is still produced for a
    source that is not on disk (``probed`` is then ``False``).
    """
    facts = inspect_media(source) if Path(source).exists() else {}
    probed = bool(facts)
    stream = _video_stream(facts)
    duration_s = _probe_duration(facts)

    scene_list = _normalise_scenes(scenes)
    if duration_s <= 0 and scene_list:
        duration_s = max(float(scene["end_s"]) for scene in scene_list)
    if duration_s <= 0 and transcript_cues:
        duration_s = max(_as_float(end) for _start, end, _text in transcript_cues)

    text = _join_cues(transcript_cues)
    word_count = int(transcript_stats(text)["word_count"])
    speech_s = _speech_seconds(transcript_cues)
    speaking_rate = word_count / speech_s * 60.0 if speech_s > 0 else 0.0

    scene_stats = scene_summary(scene_list)
    scene_count = int(scene_stats["count"])
    total_scene_s = float(scene_stats["total_duration"])
    mean_shot_length = float(scene_stats["avg_duration"])
    cuts_per_minute = scene_count / (total_scene_s / 60.0) if total_scene_s > 0 else 0.0

    tags = _clean_tags(style_tags)
    frames = list(keyframes or [])
    width = int(_as_float(stream.get("width")))
    height = int(_as_float(stream.get("height")))
    fps = _parse_fps(stream.get("r_frame_rate"))
    codec_value = stream.get("codec_name")
    codec = codec_value if isinstance(codec_value, str) else ""

    brief = VideoAnalysisBrief(
        path=source,
        facts=facts,
        transcript=text,
        pacing={
            "scene_count": scene_count,
            "total_scene_duration_s": round(total_scene_s, 3),
            "cuts_per_minute": round(cuts_per_minute, 3),
            "mean_shot_length_s": round(mean_shot_length, 3),
        },
        scenes=scene_list,
        style_notes=tags,
    )
    data = asdict(brief)
    data.update(
        {
            "probed": probed,
            "duration_s": round(duration_s, 3),
            "word_count": word_count,
            "speaking_rate_wpm": round(speaking_rate, 3),
            "keyframes": frames,
            "style_tags": tags,
            "summary": _summary(
                probed=probed,
                duration_s=duration_s,
                width=width,
                height=height,
                fps=fps,
                codec=codec,
                word_count=word_count,
                speaking_rate=speaking_rate,
                scene_count=scene_count,
                cuts_per_minute=cuts_per_minute,
                mean_shot_length=mean_shot_length,
                style_tags=tags,
                keyframe_count=len(frames),
            ),
        }
    )
    return data
