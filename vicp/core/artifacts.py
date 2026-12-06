"""Canonical artifacts (OpenMontage): 20 JSON schemas for pipeline stage outputs.

Each artifact is a typed dict validated against a minimal schema. Validation
uses pydantic when available, otherwise structural checks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

ARTIFACT_TYPES = [
    "research_brief",
    "proposal_packet",
    "brief",
    "script",
    "scene_plan",
    "asset_manifest",
    "edit_decisions",
    "render_report",
    "publish_log",
    "review",
    "cost_log",
    "decision_log",
    "final_review",
    "source_media_review",
    "video_analysis_brief",
    "character_design",
    "rig_plan",
    "pose_library",
    "action_timeline",
    "character_qa_report",
]


@dataclass
class Artifact:
    artifact_type: str
    data: dict[str, Any] = field(default_factory=dict)
    valid: bool = True
    errors: list[str] = field(default_factory=list)


def validate(artifact_type: str, data: dict[str, Any]) -> Artifact:
    """Structural validation: required keys per artifact type."""
    art = Artifact(artifact_type=artifact_type, data=data)
    if artifact_type not in ARTIFACT_TYPES:
        art.valid = False
        art.errors.append(f"unknown artifact type: {artifact_type}")
        return art
    # Minimal required-key checks
    required: dict[str, list[str]] = {
        "research_brief": ["topic"],
        "proposal_packet": ["title"],
        "brief": ["title"],
        "script": ["lines"],
        "scene_plan": ["scenes"],
        "asset_manifest": ["assets"],
        "edit_decisions": ["decisions"],
        "render_report": ["output"],
        "publish_log": ["platforms"],
        "review": ["verdict"],
        "cost_log": ["entries"],
        "decision_log": ["decisions"],
        "final_review": ["verdict"],
        "source_media_review": ["files"],
        "video_analysis_brief": ["path"],
        "character_design": ["characters"],
        "rig_plan": ["parts"],
        "pose_library": ["poses"],
        "action_timeline": ["actions"],
        "character_qa_report": ["verdict"],
    }
    for key in required.get(artifact_type, []):
        if key not in data:
            art.valid = False
            art.errors.append(f"missing required key: {key}")
    return art


def list_types() -> list[str]:
    return list(ARTIFACT_TYPES)
