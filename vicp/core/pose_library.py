"""Pose library artifact (OpenMontage #81).

A pure-data description of a character's named poses: each pose holds a
mapping of joint name -> ``(x, y)`` position, an optional facial expression
and a hint for transitioning into the pose. No I/O, no framework deps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Pose:
    """A single named pose for a character.

    Attributes:
        name: Unique (within a library) pose name.
        joints: Mapping of joint name to ``(x, y)`` position.
        expression: Optional facial expression label.
        transition_hint: Optional hint for transitioning into this pose.
    """

    name: str
    joints: dict[str, tuple[float, float]] = field(default_factory=dict)
    expression: str = ""
    transition_hint: str = ""


@dataclass
class PoseLibrary:
    """Collection of poses belonging to one character.

    Attributes:
        character_id: Identifier of the owning character.
        poses: Ordered list of poses.
    """

    character_id: str
    poses: list[Pose] = field(default_factory=list)


def validate(lib: PoseLibrary) -> list[str]:
    """Return a list of validation errors for ``lib`` (empty when valid).

    Checks: non-empty ``character_id``, no duplicate pose names and non-empty
    ``joints`` on every pose.
    """
    errors: list[str] = []
    if not lib.character_id or not lib.character_id.strip():
        errors.append("character_id must not be empty")
    seen: set[str] = set()
    for pose in lib.poses:
        if not pose.name or not pose.name.strip():
            errors.append("pose name must not be empty")
            continue
        if pose.name in seen:
            errors.append(f"duplicate pose name: {pose.name}")
        seen.add(pose.name)
        if not pose.joints:
            errors.append(f"pose {pose.name!r}: joints must not be empty")
    return errors


def get_pose(lib: PoseLibrary, name: str) -> Pose | None:
    """Return the pose named ``name`` from ``lib``, or ``None`` if absent."""
    for pose in lib.poses:
        if pose.name == name:
            return pose
    return None


def to_dict(lib: PoseLibrary) -> dict[str, Any]:
    """Serialize ``lib`` to a plain, JSON-friendly dictionary."""
    return {
        "character_id": lib.character_id,
        "poses": [
            {
                "name": pose.name,
                "joints": {joint: [float(x), float(y)] for joint, (x, y) in pose.joints.items()},
                "expression": pose.expression,
                "transition_hint": pose.transition_hint,
            }
            for pose in lib.poses
        ],
    }


def from_dict(data: dict[str, Any]) -> PoseLibrary:
    """Deserialize a :class:`PoseLibrary` from a plain dictionary.

    Missing optional fields fall back to their defaults.
    """
    if not isinstance(data, dict):
        raise ValueError("data must be a dict")
    character_id = data.get("character_id", "")
    if not isinstance(character_id, str):
        character_id = str(character_id)
    raw_poses = data.get("poses", [])
    if not isinstance(raw_poses, list):
        raise ValueError("poses must be a list")
    poses: list[Pose] = []
    for item in raw_poses:
        if not isinstance(item, dict):
            raise ValueError("each pose must be a dict")
        name = item.get("name", "")
        if not isinstance(name, str):
            name = str(name)
        raw_joints = item.get("joints", {})
        if not isinstance(raw_joints, dict):
            raise ValueError("joints must be a dict")
        joints: dict[str, tuple[float, float]] = {}
        for joint, value in raw_joints.items():
            if not (isinstance(value, (list, tuple)) and len(value) == 2):
                raise ValueError(f"joint {joint!r} must be a 2-tuple")
            x, y = value
            joints[str(joint)] = (float(x), float(y))
        expression = item.get("expression", "")
        if not isinstance(expression, str):
            expression = str(expression)
        transition_hint = item.get("transition_hint", "")
        if not isinstance(transition_hint, str):
            transition_hint = str(transition_hint)
        poses.append(
            Pose(
                name=name,
                joints=joints,
                expression=expression,
                transition_hint=transition_hint,
            )
        )
    return PoseLibrary(character_id=character_id, poses=poses)
