"""Reference-driven creation: analyze a reference video -> differentiated concepts."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vicp.core.qc.probe import inspect_media


@dataclass
class ReferenceAnalysis:
    path: str
    facts: dict[str, Any] = field(default_factory=dict)
    concepts: list[dict[str, Any]] = field(default_factory=list)
    estimated_cost_usd: float = 0.0


def analyze_reference(path: str | Path) -> ReferenceAnalysis:
    facts = inspect_media(path)
    return ReferenceAnalysis(path=str(path), facts=facts)


def propose_concepts(analysis: ReferenceAnalysis, topic: str) -> list[dict[str, Any]]:
    """Return 2-3 differentiated concepts. LLM-driven in production; here a deterministic scaffold."""
    _ = analysis
    return [
        {
            "id": "keep_pacing",
            "title": f"{topic}: keep pacing, change topic",
            "changes": ["topic", "visuals"],
            "keeps": ["pacing", "hook", "structure"],
        },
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
