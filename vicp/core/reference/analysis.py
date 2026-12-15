"""Reference-driven creation: analyze a reference video -> differentiated concepts.

``analyze_reference`` probes the file, detects its scenes (pacing), samples
keyframes across the runtime for palette/luma style facts, and - when the
caller supplies STT words - measures speech pace. Missing/unreadable media
yields empty facts (the previous scaffold behaviour); every measurement that
cannot be made is absent rather than fabricated. ``propose_concepts`` then
grounds its concepts in those measured facts: an optional LLM callable (see
:func:`env_llm`) may generate them from the facts, and any failure falls back
to the deterministic scaffold rather than returning invented structure.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from collections import Counter
from collections.abc import Callable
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


def _scaffold_concepts(analysis: ReferenceAnalysis, topic: str) -> list[dict[str, Any]]:
    """Deterministic concepts grounded in the measured facts (the no-LLM fallback)."""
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


# An LLM concept maker: prompt in, raw completion text (or None) out.
ConceptMaker = Callable[[str], str | None]


def _str_list(value: Any) -> list[str]:
    return [item for item in value if isinstance(item, str)] if isinstance(value, list) else []


def _parse_concepts(raw: str | None) -> list[dict[str, Any]] | None:
    """Validate an LLM's JSON concepts; any malformed item rejects the whole batch."""
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(data, list) or not data:
        return None
    concepts: list[dict[str, Any]] = []
    for item in data:
        if not isinstance(item, dict):
            return None
        concept_id, title = item.get("id"), item.get("title")
        if not isinstance(concept_id, str) or not concept_id.strip():
            return None
        if not isinstance(title, str) or not title.strip():
            return None
        concepts.append(
            {
                "id": concept_id.strip(),
                "title": title.strip(),
                "changes": _str_list(item.get("changes")),
                "keeps": _str_list(item.get("keeps")),
            }
        )
    return concepts


def _concept_prompt(analysis: ReferenceAnalysis, topic: str) -> str:
    facts = json.dumps(analysis.facts, default=str)[:4000]
    return (
        f"Topic: {topic}\n"
        f"Measured facts about a reference video (JSON): {facts}\n"
        "Propose 2-3 differentiated video concepts that keep or deliberately change "
        "the measured pacing, palette and structure. Return ONLY a JSON array of "
        'objects with keys "id", "title", "changes" (list of strings) and '
        '"keeps" (list of strings). No prose outside the JSON.'
    )


def propose_concepts(
    analysis: ReferenceAnalysis, topic: str, *, llm: ConceptMaker | None = None
) -> list[dict[str, Any]]:
    """Return differentiated concepts for ``topic`` grounded in the measured facts.

    With ``llm`` set, concepts are generated from a prompt carrying the measured
    facts and validated item by item; any transport/parse failure falls back to
    the deterministic scaffold (:func:`_scaffold_concepts`) so callers always
    get usable concepts. Without ``llm`` the scaffold is returned directly.
    """
    if llm is None:
        return _scaffold_concepts(analysis, topic)
    try:
        raw = llm(_concept_prompt(analysis, topic))
    except Exception:  # a dead LLM endpoint must not kill concept generation
        return _scaffold_concepts(analysis, topic)
    parsed = _parse_concepts(raw)
    return parsed if parsed is not None else _scaffold_concepts(analysis, topic)


def env_llm() -> ConceptMaker | None:
    """Build the environment-configured LLM callable, or None when unconfigured.

    Reads ``OPENAI_API_KEY`` (required), ``VICP_LLM_BASE_URL`` (OpenAI-compatible
    base, default ``https://api.openai.com``) and ``VICP_LLM_MODEL`` (default
    ``gpt-4o-mini``) - the same operator-configured pattern as web research.
    """
    if not os.environ.get("OPENAI_API_KEY"):
        return None
    from vicp.core.providers.http_adapters import openai_adapter, openai_chat

    adapter = openai_adapter(base_url=os.environ.get("VICP_LLM_BASE_URL") or "https://api.openai.com")
    model = os.environ.get("VICP_LLM_MODEL") or "gpt-4o-mini"

    def call(prompt: str) -> str | None:
        response = openai_chat(adapter, prompt, model=model)
        choices = response.get("choices") or []
        if not choices:
            return None
        content = (choices[0].get("message") or {}).get("content")
        return content if isinstance(content, str) else None

    return call
