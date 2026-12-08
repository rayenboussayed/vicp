"""Quality control: slideshow risk scoring, source media inspection."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class SlideshowRisk:
    score: float  # 0..1, higher = more slideshow-like
    dimensions: dict[str, float]
    level: str  # low | medium | high | critical


def slideshow_risk_score(
    *,
    repetition: float = 0.0,
    decorative_visuals: float = 0.0,
    weak_motion: float = 0.0,
    shot_intent: float = 0.0,
    typography_overreliance: float = 0.0,
    unsupported_cinematic_claims: float = 0.0,
) -> SlideshowRisk:
    """6-dimension slideshow risk (OpenMontage). Higher shot_intent reduces risk."""
    dims = {
        "repetition": repetition,
        "decorative_visuals": decorative_visuals,
        "weak_motion": weak_motion,
        "shot_intent": shot_intent,
        "typography_overreliance": typography_overreliance,
        "unsupported_cinematic_claims": unsupported_cinematic_claims,
    }
    # risk rises with bad dims, falls with shot_intent
    risk = (
        repetition + decorative_visuals + weak_motion + typography_overreliance + unsupported_cinematic_claims
    ) / 5.0
    risk = max(0.0, risk - 0.3 * shot_intent)
    risk = min(1.0, risk)
    if risk >= 0.75:
        level = "critical"
    elif risk >= 0.5:
        level = "high"
    elif risk >= 0.25:
        level = "medium"
    else:
        level = "low"
    return SlideshowRisk(score=round(risk, 3), dimensions=dims, level=level)


def inspect_media(path: str | Path, ffprobe: str | None = None) -> dict[str, Any]:
    """Probe a media file via ffprobe. Returns {} on failure.

    ``ffprobe`` overrides the executable resolved from ``PATH``.
    """
    import shutil
    import subprocess

    exe = ffprobe or shutil.which("ffprobe")
    if exe is None:
        return {}
    try:
        out = subprocess.run(
            [exe, "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if out.returncode != 0:
            return {}
        result = json.loads(out.stdout or "{}")
        return result if isinstance(result, dict) else {}
    except (OSError, json.JSONDecodeError, subprocess.TimeoutExpired):
        return {}
