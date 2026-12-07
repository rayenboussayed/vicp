"""Character animation artifacts (OpenMontage #79-83): design, rig, poses, actions, QA.

Pure data models + validators. Rendering is delegated to the existing
compositor/Blender engine; these artifacts are the shared contract between the
character pipeline stages and the editor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class CharacterDesign:
    id: str
    name: str
    height_px: int = 512
    palette: list[str] = field(default_factory=list)
    features: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> list[str]:
        errors: list[str] = []
        if not self.id:
            errors.append("missing id")
        if not self.name:
            errors.append("missing name")
        if self.height_px <= 0:
            errors.append("height_px must be positive")
        return errors


@dataclass
class RigPart:
    name: str
    parent: str | None = None
    pivot: tuple[float, float] = (0.0, 0.0)


@dataclass
class RigPlan:
    character_id: str
    parts: list[RigPart] = field(default_factory=list)
    constraints: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> list[str]:
        errors: list[str] = []
        names = {p.name for p in self.parts}
        for part in self.parts:
            if part.parent is not None and part.parent not in names:
                errors.append(f"part {part.name}: unknown parent {part.parent}")
        if not self.parts:
            errors.append("rig has no parts")
        return errors


@dataclass
class Pose:
    name: str
    rotations: dict[str, float] = field(default_factory=dict)
    expression: str = "neutral"


@dataclass
class PoseLibrary:
    character_id: str
    poses: list[Pose] = field(default_factory=list)

    def get(self, name: str) -> Pose | None:
        return next((p for p in self.poses if p.name == name), None)


@dataclass
class Action:
    pose: str
    start_f: int
    end_f: int
    ease: str = "smoothstep"


@dataclass
class ActionTimeline:
    character_id: str
    actions: list[Action] = field(default_factory=list)

    def validate(self) -> list[str]:
        errors: list[str] = []
        for a in self.actions:
            if a.end_f <= a.start_f:
                errors.append(f"action {a.pose}: end_f <= start_f")
        return errors


@dataclass
class CharacterQA:
    character_id: str
    verdict: str = "pass"  # pass | revise | fail
    notes: list[str] = field(default_factory=list)

    def validate(self) -> list[str]:
        return [] if self.verdict in {"pass", "revise", "fail"} else ["invalid verdict"]


def build_character_bundle(
    design: CharacterDesign,
    rig: RigPlan,
    poses: PoseLibrary,
    timeline: ActionTimeline,
) -> dict[str, Any]:
    """Validate and bundle the character artifacts for the pipeline."""
    errors: list[str] = []
    errors.extend(design.validate())
    errors.extend(rig.validate())
    errors.extend(timeline.validate())
    if poses.character_id != design.id:
        errors.append("pose library character_id mismatch")
    return {
        "ok": not errors,
        "errors": errors,
        "design": design.__dict__,
        "rig": {"character_id": rig.character_id, "parts": [p.__dict__ for p in rig.parts]},
        "poses": {"character_id": poses.character_id, "poses": [p.__dict__ for p in poses.poses]},
        "actions": {"character_id": timeline.character_id, "actions": [a.__dict__ for a in timeline.actions]},
    }
