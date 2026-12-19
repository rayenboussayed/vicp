"""Paste-a-video start (OpenMontage): analyze reference -> differentiated concepts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from vicp.core.reference import ReferenceAnalysis, env_llm, propose_concepts


@dataclass
class PasteVideoInput:
    path: str
    topic: str = ""
    target_duration_s: float = 60.0


@dataclass
class PasteVideoPlan:
    keeps: list[str] = field(default_factory=list)
    changes: list[str] = field(default_factory=list)
    cost_usd: float = 0.0
    look: str = ""
    tool_path: str = ""
    target_duration_s: float = 0.0


def plan_from_reference(ref_analysis: dict[str, Any], topic: str, target_duration_s: float = 60.0) -> PasteVideoPlan:
    """Build a deterministic scaffold plan from a reference video analysis."""
    analysis = ReferenceAnalysis(
        path=str(ref_analysis.get("path", "")),
        facts=dict(ref_analysis),
    )
    concepts = propose_concepts(analysis, topic, llm=env_llm())

    keeps: list[str] = []
    changes: list[str] = []
    for concept in concepts:
        for item in concept.get("keeps", []) or []:
            if item not in keeps:
                keeps.append(str(item))
        for item in concept.get("changes", []) or []:
            if item not in changes:
                changes.append(str(item))

    look = str(ref_analysis.get("look") or ref_analysis.get("style") or "reference-matched")
    tool_path = "video_analyzer -> paste_video -> render"

    return PasteVideoPlan(
        keeps=keeps,
        changes=changes,
        cost_usd=round(float(target_duration_s) * 0.01, 4),
        look=look,
        tool_path=tool_path,
        target_duration_s=float(target_duration_s),
    )


def estimate_cost(plan: PasteVideoPlan, provider_cost_per_s: float) -> float:
    """Estimate production cost from the plan's target duration and a rate."""
    target = float(plan.target_duration_s or 0.0)
    if target <= 0:
        target = float(len(plan.keeps))
    return round(target * float(provider_cost_per_s), 6)
