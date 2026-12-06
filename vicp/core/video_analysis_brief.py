"""Video analysis brief (OpenMontage): structured reference-video analysis."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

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
