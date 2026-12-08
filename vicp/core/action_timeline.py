"""Action timeline artifact (OpenMontage #82).

A small, framework-free data model describing the sequence of poses a
character performs over time, expressed in frames. The module exposes the
model, a validator and (de)serialisation helpers so timelines can be stored
as JSON artifacts and round-tripped without losing information.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .media.easing import EASES


@dataclass
class Action:
    """One pose segment on a timeline.

    Attributes:
        pose: Name of the pose to hold (must exist in the pose library).
        start_f: First frame of the segment (inclusive).
        end_f: Last frame of the segment (exclusive).
        easing: Name of the easing curve applied to the transition.
    """

    pose: str
    start_f: int
    end_f: int
    easing: str = "smoothstep"


@dataclass
class ActionTimeline:
    """Ordered list of :class:`Action` segments for one character.

    Attributes:
        character_id: Identifier of the character the timeline belongs to.
        actions: Pose segments making up the timeline.
        fps: Frames per second the timeline is authored at.
    """

    character_id: str
    actions: list[Action] = field(default_factory=list)
    fps: int = 30


def validate(tl: ActionTimeline) -> list[str]:
    """Return a list of human-readable validation errors.

    An empty list means the timeline is valid. Checks performed:

    * ``character_id`` must be non-empty.
    * every action must have a strictly positive duration (``end_f > start_f``).
    * actions must not overlap in time.
    * ``easing`` must name a known curve (see ``vicp.core.media.easing.EASES``).
    """
    errors: list[str] = []
    if not tl.character_id or not tl.character_id.strip():
        errors.append("character_id must not be empty")

    for action in tl.actions:
        if action.end_f <= action.start_f:
            errors.append(f"action {action.pose!r}: non-positive duration ({action.start_f}..{action.end_f})")
        if action.easing not in EASES:
            errors.append(f"action {action.pose!r}: unknown easing {action.easing!r}")

    # Overlap detection (adjacent segments sharing an endpoint are allowed).
    sorted_actions = sorted(tl.actions, key=lambda a: (a.start_f, a.end_f))
    for i, left in enumerate(sorted_actions):
        for right in sorted_actions[i + 1 :]:
            if right.start_f >= left.end_f:
                break
            if left.end_f > right.start_f:
                errors.append(
                    f"actions overlap: {left.pose!r} [{left.start_f}, {left.end_f}) "
                    f"and {right.pose!r} [{right.start_f}, {right.end_f})"
                )

    return errors


def total_duration_f(tl: ActionTimeline) -> int:
    """Return the timeline duration in frames.

    The duration is the last frame reached by any action (``max(end_f)``);
    an empty timeline has duration ``0``.
    """
    if not tl.actions:
        return 0
    return int(max(a.end_f for a in tl.actions))


def to_dict(tl: ActionTimeline) -> dict[str, Any]:
    """Serialise ``tl`` to a plain, JSON-friendly dict."""
    return {
        "character_id": tl.character_id,
        "actions": [asdict(a) for a in tl.actions],
        "fps": tl.fps,
    }


def from_dict(data: dict[str, Any]) -> ActionTimeline:
    """Build an :class:`ActionTimeline` from a dict produced by :func:`to_dict`."""
    raw_actions = data.get("actions", [])
    actions: list[Action] = []
    for item in raw_actions if isinstance(raw_actions, list) else []:
        if not isinstance(item, dict):
            continue
        actions.append(
            Action(
                pose=str(item.get("pose", "")),
                start_f=int(item.get("start_f", 0)),
                end_f=int(item.get("end_f", 0)),
                easing=str(item.get("easing", "smoothstep")),
            )
        )
    return ActionTimeline(
        character_id=str(data.get("character_id", "")),
        actions=actions,
        fps=int(data.get("fps", 30)),
    )
