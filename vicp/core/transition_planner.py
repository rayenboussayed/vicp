"""Transition planning for cut assembly (OpenMontage/OpenFilm transition grammar).

Given a list of shot dicts, pick a transition for every adjacent pair based on
content: an explicit ``transition`` key wins, topic changes (different ``tags``)
get a whip pan, same-topic pairs take the default, and the final cut fades to
black.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, get_args

from vicp.core.schemas import TransitionType
from vicp.core.transition_lib import TRANSITIONS

_KNOWN: set[str] = set(TRANSITIONS) | set(get_args(TransitionType)) | {"fade_black"}


def _tags(shot: Any) -> tuple[str, ...]:
    """Return a shot's tags as a sorted, hashable tuple."""
    raw = shot.get("tags", []) if isinstance(shot, dict) else []
    if not isinstance(raw, (list, tuple)):
        raw = [raw]
    return tuple(sorted(str(t) for t in raw))


def _duration_for(name: str) -> int:
    """Best-effort frame duration for ``name``."""
    spec = TRANSITIONS.get(name)
    if spec is not None:
        return int(spec.duration_f)
    if name == "fade_black":
        return 16
    return 12


@dataclass
class TransitionChoice:
    """One chosen transition between two adjacent shots.

    Attributes:
        from_shot: The outgoing shot (the dict passed in).
        to_shot: The incoming shot.
        transition: Chosen transition name.
        duration_f: Duration in frames.
        reason: Short human-readable rationale.
    """

    from_shot: Any
    to_shot: Any
    transition: str
    duration_f: int
    reason: str


def plan_transitions(shots: list[dict[str, Any]], default: str = "crossfade") -> list[TransitionChoice]:
    """Choose a transition for every adjacent pair of ``shots``.

    Priority per pair:
      1. an explicit ``transition`` key on either shot;
      2. ``whip_pan`` when the two shots have different ``tags``;
      3. ``fade_black`` for the final pair (into the last shot);
      4. ``default`` otherwise.
    """
    result: list[TransitionChoice] = []
    n = len(shots)
    for i in range(n - 1):
        a = shots[i]
        b = shots[i + 1]
        if isinstance(a, dict) and a.get("transition"):
            transition = str(a["transition"])
            reason = "shot-specified"
        elif isinstance(b, dict) and b.get("transition"):
            transition = str(b["transition"])
            reason = "shot-specified"
        elif _tags(a) != _tags(b):
            transition = "whip_pan"
            reason = "topic change"
        elif i == n - 2:
            transition = "fade_black"
            reason = "last shot"
        else:
            transition = default
            reason = "same topic"
        result.append(
            TransitionChoice(
                from_shot=a,
                to_shot=b,
                transition=transition,
                duration_f=_duration_for(transition),
                reason=reason,
            )
        )
    return result


def validate_choices(choices: list[TransitionChoice]) -> list[str]:
    """Return a list of problems found in ``choices``.

    Checks that every transition name is known and every duration is positive.
    An empty list means the choices are valid.
    """
    errors: list[str] = []
    for index, choice in enumerate(choices):
        if choice.transition not in _KNOWN:
            errors.append(f"choice {index}: unknown transition {choice.transition!r}")
        if choice.duration_f <= 0:
            errors.append(f"choice {index}: non-positive duration {choice.duration_f!r}")
    return errors


def by_name(name: str) -> str:
    """Return ``name`` if it is a known transition, otherwise ``crossfade``."""
    return name if name in _KNOWN else "crossfade"
