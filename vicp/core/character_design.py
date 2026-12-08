"""Character design artifact (OpenMontage #79).

Pure data model + validators for a character's visual design: identity,
palette, style, silhouette, proportions and free-form notes. No framework
dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__ = ["CharacterDesign", "from_dict", "to_dict", "validate"]


@dataclass
class CharacterDesign:
    """Visual design specification for a single character.

    Attributes:
        id: Stable unique identifier for the design.
        name: Human-readable character name.
        palette: List of hex color strings making up the character's palette.
        style: Named style descriptor (e.g. ``"toon"``, ``"realistic"``).
        silhouette: Description of the character's silhouette.
        proportions: Mapping of body-part name to a positive scale factor.
        notes: Free-form designer notes.
    """

    id: str
    name: str
    palette: list[str] = field(default_factory=list)
    style: str = ""
    silhouette: str = ""
    proportions: dict[str, float] = field(default_factory=dict)
    notes: str = ""


def validate(design: CharacterDesign) -> list[str]:
    """Return a list of validation errors for ``design`` (empty means valid).

    Checks:
        * ``id`` and ``name`` must be non-empty.
        * ``palette`` must contain at least one color.
        * Every value in ``proportions`` must be strictly positive.
    """
    errors: list[str] = []
    if not design.id:
        errors.append("missing id")
    if not design.name:
        errors.append("missing name")
    if not design.palette:
        errors.append("empty palette")
    for key, value in design.proportions.items():
        if value <= 0:
            errors.append(f"invalid proportion {key!r}: must be positive")
    return errors


def to_dict(design: CharacterDesign) -> dict[str, Any]:
    """Serialize ``design`` to a plain, JSON-ready mapping (copied collections)."""
    return {
        "id": design.id,
        "name": design.name,
        "palette": list(design.palette),
        "style": design.style,
        "silhouette": design.silhouette,
        "proportions": dict(design.proportions),
        "notes": design.notes,
    }


def from_dict(data: dict[str, Any]) -> CharacterDesign:
    """Build a :class:`CharacterDesign` from a mapping produced by :func:`to_dict`.

    Missing keys fall back to empty defaults so partial payloads still load.
    """
    return CharacterDesign(
        id=str(data.get("id", "")),
        name=str(data.get("name", "")),
        palette=list(data.get("palette", [])),
        style=str(data.get("style", "")),
        silhouette=str(data.get("silhouette", "")),
        proportions=dict(data.get("proportions", {})),
        notes=str(data.get("notes", "")),
    )
