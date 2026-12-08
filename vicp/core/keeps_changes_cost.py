"""Keeps / changes / cost artifact (OpenMontage #46).

Describes what a remake keeps from a reference, what changes, the estimated
cost at the target duration and what the result looks like. Pure data model
plus validators and (de)serialisers; no framework dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = ["KeepsChangesCost", "build", "from_dict", "to_dict", "validate"]


@dataclass
class KeepsChangesCost:
    """Keeps/changes/cost summary for a remake at a target duration.

    Attributes:
        keeps: Things kept from the reference.
        changes: Things that change in the remake.
        cost_usd: Estimated cost in USD at ``target_duration_s``.
        target_duration_s: Target duration in seconds.
        look: Short description of what the result looks like.
    """

    keeps: list[str]
    changes: list[str]
    cost_usd: float
    target_duration_s: float
    look: str = ""


def build(
    keeps: list[str],
    changes: list[str],
    cost_usd: float,
    target_duration_s: float,
    look: str = "",
) -> KeepsChangesCost:
    """Build a :class:`KeepsChangesCost` from its components."""
    return KeepsChangesCost(
        keeps=list(keeps),
        changes=list(changes),
        cost_usd=float(cost_usd),
        target_duration_s=float(target_duration_s),
        look=look,
    )


def validate(kcc: KeepsChangesCost) -> list[str]:
    """Return validation errors for ``kcc`` (empty list means valid)."""
    errors: list[str] = []
    if not kcc.keeps:
        errors.append("keeps must not be empty")
    if not kcc.changes:
        errors.append("changes must not be empty")
    if isinstance(kcc.cost_usd, bool) or not isinstance(kcc.cost_usd, (int, float)):
        errors.append("cost_usd must be a number")
    elif kcc.cost_usd < 0:
        errors.append("cost_usd must be non-negative")
    if isinstance(kcc.target_duration_s, bool) or not isinstance(kcc.target_duration_s, (int, float)):
        errors.append("target_duration_s must be a number")
    elif kcc.target_duration_s < 0:
        errors.append("target_duration_s must be non-negative")
    return errors


def to_dict(kcc: KeepsChangesCost) -> dict[str, Any]:
    """Serialize ``kcc`` to a plain, JSON-ready mapping."""
    return {
        "keeps": list(kcc.keeps),
        "changes": list(kcc.changes),
        "cost_usd": kcc.cost_usd,
        "target_duration_s": kcc.target_duration_s,
        "look": kcc.look,
    }


def from_dict(data: dict[str, Any]) -> KeepsChangesCost:
    """Build a :class:`KeepsChangesCost` from a mapping produced by :func:`to_dict`."""
    return KeepsChangesCost(
        keeps=list(data.get("keeps", [])),
        changes=list(data.get("changes", [])),
        cost_usd=float(data.get("cost_usd", 0.0)),
        target_duration_s=float(data.get("target_duration_s", 0.0)),
        look=str(data.get("look", "")),
    )
