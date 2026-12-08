"""Rig plan artifact (OpenMontage #80).

Pure data model + validators for a character rig plan: named parts with
pivots, parent links, and constraints, across a set of views. No framework
dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__ = ["RigPart", "RigPlan", "from_dict", "to_dict", "validate"]


@dataclass
class RigPart:
    """One part in a character rig."""

    name: str
    pivot: tuple[float, float]
    parent: str | None = None
    constraints: list[str] = field(default_factory=list)


@dataclass
class RigPlan:
    """Rig plan for a single character."""

    character_id: str
    parts: list[RigPart] = field(default_factory=list)
    views: list[str] = field(default_factory=list)


def validate(rig: RigPlan) -> list[str]:
    """Return a list of validation errors for ``rig`` (empty means valid)."""
    errors: list[str] = []
    if not rig.character_id or not rig.character_id.strip():
        errors.append("character_id must not be empty")

    names = [part.name for part in rig.parts]
    seen: set[str] = set()
    for name in names:
        if name in seen:
            errors.append(f"duplicate part name {name!r}")
        seen.add(name)

    known = set(names)
    for part in rig.parts:
        if part.parent is not None and part.parent not in known:
            errors.append(f"unknown parent {part.parent!r} for part {part.name!r}")

    if not rig.views:
        errors.append("views must not be empty")

    return errors


def to_dict(rig: RigPlan) -> dict[str, Any]:
    """Serialize ``rig`` to a plain, JSON-ready mapping (copied collections)."""
    return {
        "character_id": rig.character_id,
        "parts": [
            {
                "name": part.name,
                "pivot": [float(part.pivot[0]), float(part.pivot[1])],
                "parent": part.parent,
                "constraints": list(part.constraints),
            }
            for part in rig.parts
        ],
        "views": list(rig.views),
    }


def from_dict(data: dict[str, Any]) -> RigPlan:
    """Build a :class:`RigPlan` from a mapping produced by :func:`to_dict`."""
    raw_parts = data.get("parts", [])
    parts: list[RigPart] = []
    if isinstance(raw_parts, list):
        for item in raw_parts:
            if not isinstance(item, dict):
                continue
            raw_pivot = item.get("pivot", (0.0, 0.0))
            try:
                pivot = (float(raw_pivot[0]), float(raw_pivot[1]))
            except (TypeError, ValueError, IndexError):
                pivot = (0.0, 0.0)
            parts.append(
                RigPart(
                    name=str(item.get("name", "")),
                    pivot=pivot,
                    parent=item.get("parent", None),
                    constraints=list(item.get("constraints", [])),
                )
            )
    return RigPlan(
        character_id=str(data.get("character_id", "")),
        parts=parts,
        views=list(data.get("views", [])),
    )
