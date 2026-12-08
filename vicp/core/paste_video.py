"""Paste-a-video start (OpenMontage): analyze reference -> differentiated concepts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from vicp.core.reference import propose_concepts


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


def plan_from_reference(ref_analysis: dict[str, Any], topic: str, target_duration_s: float = 60.0) -> PasteVideoPlan:
    """Build a deterministic scaffold plan from a reference video analysis."""
    concepts = propose_concepts(ref_analysis, n=3)

    keeps: list[str] = []
    raw_tags = ref_analysis.get("style_tags")
    for tag in raw_tags if isinstance(raw_tags, list) else []:
        value = str(tag)
        if value and value not in keeps:
            keeps.append(value)
    for fact in ("pacing", "transcript"):
        if ref_analysis.get(fact) and fact not in keeps:
            keeps.append(fact)
    if not keeps:
        keeps.append("structure")

    changes: list[str] = []
    for concept in concepts:
        value = f"{topic}: {concept['name']}" if topic else concept["name"]
        if value not in changes:
            changes.append(value)

    look = str(ref_analysis.get("look") or ref_analysis.get("style") or "reference-matched")
    tool_path = "video_analyzer -> paste_video -> render"

    plan = PasteVideoPlan(
        keeps=keeps, changes=changes, cost_usd=round(float(target_duration_s) * 0.01, 4), look=look, tool_path=tool_path
    )
    plan.__dict__["_target_duration_s"] = float(target_duration_s)
    return plan


def estimate_cost(plan: PasteVideoPlan, provider_cost_per_s: float) -> float:
    """Estimate production cost from the plan's target duration and a rate."""
    target = float(getattr(plan, "_target_duration_s", 0.0) or 0.0)
    if target <= 0:
        target = float(len(plan.keeps))
    return round(target * float(provider_cost_per_s), 6)
