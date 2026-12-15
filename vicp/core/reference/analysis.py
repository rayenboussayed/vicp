"""Reference-driven creation: analyze a reference video -> differentiated concepts.

``analyze_reference`` probes the file, detects its scenes (pacing), samples
keyframes across the runtime for palette/luma style facts, and - when the
caller supplies STT words - measures speech pace. Missing/unreadable media
yields empty facts (the previous scaffold behaviour); every measurement that
cannot be made is absent rather than fabricated. ``propose_concepts`` then
grounds its deterministic concepts in those measured facts when present.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from PIL import Image

from vicp.core.qc.probe import inspect_media
from vicp.core.scene_detect import detect_scenes


@dataclass
class ReferenceAnalysis:
    path: str
    facts: dict[str, Any] = field(default_factory=dict)
    concepts: list[dict[str, Any]] = field(default_factory=list)
    estimated_cost_usd: float = 0.0


def _duration_s(facts: dict[str, Any]) -> float:
    try:
        return float((facts.get("format") or {}).get("duration") or 0)
    except (TypeError, ValueError):
        return 0.0


def _frame_stats(image_path: Path) -> tuple[list[str], Counter[str], float]:
    """Dominant palette (top colours), their counts, and mean luma of one frame."""
    with Image.open(image_path) as img:
        small = img.convert("RGB").resize((16, 16))
        counts: Counter[str] = Counter()
        # Typeshed types get_flattened_data() as flat floats; Pillow returns
        # per-pixel tuples for RGB (the cast precedent is in enhance/tools.py).
        for r, g, b in cast(list[tuple[int, int, int]], small.get_flattened_data()):
            counts[f"#{r:02x}{g:02x}{b:02x}"] += 1
        luma_img = img.convert("L").resize((16, 16))
        pixels = cast(list[int], luma_img.get_flattened_data())
        luma = sum(pixels) / len(pixels) if pixels else 0.0
    return [color for color, _ in counts.most_common(3)], counts, round(luma, 3)


def _sample_keyframes(path: str | Path, duration: float) -> tuple[list[dict[str, Any]], Counter[str]]:
    """Extract frames at 10%/50%/90% of the runtime; failures skip that frame."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None or duration <= 0:
        return [], Counter()
    entries: list[dict[str, Any]] = []
    overall: Counter[str] = Counter()
    with tempfile.TemporaryDirectory(prefix="vicp-ref-") as tmp:
        for fraction in (0.1, 0.5, 0.9):
            at = round(duration * fraction, 3)
            frame = Path(tmp) / f"frame-{fraction}.png"
            subprocess.run(
                [ffmpeg, "-y", "-v", "error", "-ss", str(at), "-i", str(path), "-frames:v", "1", str(frame)],
                capture_output=True,
                timeout=60,
                check=False,
            )
            if not frame.is_file():
                continue
            palette, counts, luma = _frame_stats(frame)
            overall.update(counts)
            entries.append({"at_s": at, "palette": palette, "mean_luma": luma})
    return entries, overall


def _transcript_facts(words: list[dict[str, Any]]) -> dict[str, Any]:
    """Speech pace from STT words ({start, end, ...} dicts, as ``Service.stt`` returns)."""
    usable = [w for w in words if isinstance(w, dict) and "start" in w and "end" in w]
    if not usable:
        return {"words": 0, "wpm": None, "span_s": None}
    span = max(0.0, float(usable[-1]["end"]) - float(usable[0]["start"]))
    return {
        "words": len(usable),
        "wpm": round(len(usable) / (span / 60), 1) if span > 0 else None,
        "span_s": round(span, 3),
    }


def analyze_reference(path: str | Path, *, words: list[dict[str, Any]] | None = None) -> ReferenceAnalysis:
    """Measure a reference video: probe facts, scene pacing, keyframe style, speech pace.

    ``words`` are optional STT words (``{"start": float, "end": float, ...}``)
    from a prior transcription of the same media; stored timestamps make the
    pace measurement exact instead of guessed.
    """
    facts = inspect_media(path)
    if not facts:
        return ReferenceAnalysis(path=str(path), facts=facts)
    duration = _duration_s(facts)
    detection = detect_scenes(path)
    facts["scenes"] = {
        "count": detection.count,
        "avg_shot_s": round(duration / detection.count, 3) if detection.count and duration > 0 else None,
        "cuts_s": [round(scene.start_s, 3) for scene in detection.scenes],
    }
    keyframes, overall = _sample_keyframes(path, duration)
    facts["keyframes"] = keyframes
    facts["palette"] = [color for color, _ in overall.most_common(3)]
    if words is not None:
        facts["transcript"] = _transcript_facts(words)
    return ReferenceAnalysis(path=str(path), facts=facts)


def propose_concepts(analysis: ReferenceAnalysis, topic: str) -> list[dict[str, Any]]:
    """Return 2-3 differentiated concepts. LLM-driven in production; here a deterministic scaffold.

    Measured facts (average shot length, palette) are carried into the keep-pacing
    concept when the analysis measured them, so downstream planning can match the
    reference's rhythm and colours instead of guessing.
    """
    keep_pacing: dict[str, Any] = {
        "id": "keep_pacing",
        "title": f"{topic}: keep pacing, change topic",
        "changes": ["topic", "visuals"],
        "keeps": ["pacing", "hook", "structure"],
    }
    scenes = analysis.facts.get("scenes") or {}
    if scenes.get("avg_shot_s") is not None:
        keep_pacing["avg_shot_s"] = scenes["avg_shot_s"]
    if analysis.facts.get("palette"):
        keep_pacing["palette"] = analysis.facts["palette"]
    return [
        keep_pacing,
        {
            "id": "new_angle",
            "title": f"{topic}: new angle, same energy",
            "changes": ["angle", "narration"],
            "keeps": ["energy", "tone"],
        },
        {
            "id": "budget",
            "title": f"{topic}: budget path",
            "changes": ["providers"],
            "keeps": ["structure"],
            "cost_usd": 0.0,
        },
    ]
