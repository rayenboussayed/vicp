"""Shot-list validator (OpenMontage storyboard #17).

Pure-Python, framework-free validation for the shot dicts produced by the
storyboard pipeline. :func:`validate_shot` checks a single shot, while
:func:`validate_shot_list` aggregates per-shot issues (prefixed with the shot
index) into a single report. :func:`fix_shot` fills sensible defaults so a
partially-specified shot can be repaired without raising.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

SHOT_TYPES: frozenset[str] = frozenset(
    {
        "wide",
        "medium",
        "close",
        "detail",
        "action",
        "extreme_wide",
        "extreme_close",
        "establishing",
        "insert",
        "cutaway",
        "two_shot",
        "group",
        "macro",
        "aerial",
        "over_shoulder",
        "pov",
        "tracking",
        "static",
    }
)


@dataclass
class ShotValidation:
    """Result of validating a single shot.

    Attributes:
        ok: True when no errors were found.
        errors: Hard validation failures.
        warnings: Non-fatal issues.
    """

    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def validate_shot(shot: Any) -> ShotValidation:
    """Validate a single shot dict.

    Required key: ``description``. Optional keys validated when present:
    ``shot_type`` (must be a known type), ``duration_s`` (must be > 0),
    ``start`` and ``end`` (must be >= 0).
    """
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(shot, dict):
        return ShotValidation(ok=False, errors=["shot must be a dict"], warnings=warnings)

    if "description" not in shot:
        errors.append("missing required key 'description'")
    else:
        desc = shot.get("description")
        if not isinstance(desc, str) or not desc.strip():
            errors.append("'description' must be a non-empty string")

    if "shot_type" in shot and shot.get("shot_type") is not None:
        st = shot.get("shot_type")
        if not isinstance(st, str) or st not in SHOT_TYPES:
            errors.append(f"invalid shot_type {st!r}; expected one of {sorted(SHOT_TYPES)}")

    if "duration_s" in shot and shot.get("duration_s") is not None:
        dur = shot.get("duration_s")
        if isinstance(dur, bool) or not isinstance(dur, (int, float)) or dur <= 0:
            errors.append(f"duration_s must be a positive number, got {dur!r}")

    for key in ("start", "end"):
        if key in shot and shot.get(key) is not None:
            val = shot.get(key)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or val < 0:
                errors.append(f"{key} must be a non-negative number, got {val!r}")

    return ShotValidation(ok=not errors, errors=errors, warnings=warnings)


def validate_shot_list(shots: Any) -> dict[str, Any]:
    """Aggregate validation results across a list of shots.

    Returns a dict with ``ok``, ``errors`` (index-prefixed), ``warnings``
    (index-prefixed) and ``count``.
    """
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(shots, list):
        return {"ok": False, "errors": ["shots must be a list"], "warnings": warnings, "count": 0}

    for i, shot in enumerate(shots):
        if not isinstance(shot, dict):
            errors.append(f"shot[{i}]: shot must be a dict")
            continue
        result = validate_shot(shot)
        for msg in result.errors:
            errors.append(f"shot[{i}]: {msg}")
        for msg in result.warnings:
            warnings.append(f"shot[{i}]: {msg}")

    return {"ok": not errors, "errors": errors, "warnings": warnings, "count": len(shots)}


def fix_shot(shot: Any) -> dict[str, Any]:
    """Return a copy of ``shot`` with sensible defaults filled in."""
    if not isinstance(shot, dict):
        shot = {}
    out: dict[str, Any] = dict(shot)

    desc = out.get("description")
    if not isinstance(desc, str) or not desc.strip():
        out["description"] = "untitled"

    st = out.get("shot_type")
    if not isinstance(st, str) or st not in SHOT_TYPES:
        out["shot_type"] = "medium"

    dur = out.get("duration_s")
    if isinstance(dur, bool) or not isinstance(dur, (int, float)) or dur <= 0:
        out["duration_s"] = 3.0

    return out
