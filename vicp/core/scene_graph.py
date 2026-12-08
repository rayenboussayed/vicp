"""Scene graph for long videos (fframes ``Scene`` parity).

A video is laid out as a list of :class:`Scene` spans on a seconds timeline.
:func:`plan_scenes` places them one after another, optionally overlapping
adjacent scenes for a cross-fade: with ``overlap_s`` each scene starts that
much before the previous one ends, so the plan is one overlap shorter per
join than the sum of the scene lengths.

:func:`scene_at` answers which scene covers a time, :func:`auto_duration`
is the ``Duration::Auto`` analog, :func:`validate` reports unusable plans and
:func:`to_dict` serialises one. Framework-free: only the standard library.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field


@dataclass
class Scene:
    """One scene on the timeline.

    Attributes:
        name: Stable label, used in cross-fades and error messages.
        start_s: Start time in seconds, inclusive.
        end_s: End time in seconds, inclusive.
    """

    name: str
    start_s: float
    end_s: float


@dataclass
class ScenePlan:
    """Scenes laid out on one timeline.

    Attributes:
        scenes: Scenes in playback order.
        overlaps_s: Cross-fade length applied at every join.
        total_s: Length of the whole plan: the sum of the scene lengths
            minus one overlap per join.
        crossfades: ``(from_name, to_name, duration_s)`` for every adjacent
            pair; empty when there is no overlap.
    """

    scenes: list[Scene] = field(default_factory=list)
    overlaps_s: float = 0.0
    total_s: float = 0.0
    crossfades: list[tuple[str, str, float]] = field(default_factory=list)


def plan_scenes(
    lengths_s: list[float],
    *,
    names: list[str] | None = None,
    overlap_s: float = 0.0,
) -> ScenePlan:
    """Lay scenes with the given lengths end to end.

    Args:
        lengths_s: Length of each scene in seconds, in playback order.
        names: Optional labels; defaults to ``scene_1`` … ``scene_N``.
        overlap_s: Cross-fade at every join; each scene starts this many
            seconds before the previous one ends.

    Returns:
        The laid-out :class:`ScenePlan`.

    Raises:
        ValueError: ``overlap_s`` is negative, or ``names`` has a different
            number of entries than ``lengths_s``.
    """
    if overlap_s < 0:
        raise ValueError(f"overlap_s must be >= 0, got {overlap_s}")
    if names is not None and len(names) != len(lengths_s):
        raise ValueError(f"names has {len(names)} entries for {len(lengths_s)} scenes")
    labels = names if names is not None else [f"scene_{i + 1}" for i in range(len(lengths_s))]
    scenes: list[Scene] = []
    cursor = 0.0
    for name, length in zip(labels, lengths_s, strict=True):
        scenes.append(Scene(name=name, start_s=cursor, end_s=cursor + float(length)))
        cursor = scenes[-1].end_s - overlap_s
    crossfades: list[tuple[str, str, float]] = []
    if overlap_s > 0:
        crossfades = [(a.name, b.name, overlap_s) for a, b in itertools.pairwise(scenes)]
    return ScenePlan(
        scenes=scenes,
        overlaps_s=overlap_s,
        total_s=scenes[-1].end_s if scenes else 0.0,
        crossfades=crossfades,
    )


def scene_at(plan: ScenePlan, t: float) -> Scene | None:
    """Return the scene covering ``t`` seconds, or ``None`` outside the plan.

    Both ends of a scene are inclusive, so a time exactly on a join belongs
    to both neighbours; the later scene wins, as it does in a cross-fade.
    """
    for scene in reversed(plan.scenes):
        if scene.start_s <= t <= scene.end_s:
            return scene
    return None


def auto_duration(plan: ScenePlan) -> float:
    """Length of the plan as the sum of its scene lengths.

    This is the ``Duration::Auto`` analog: the length inferred from the
    scenes alone. With overlaps the timeline is shorter, so this equals
    :attr:`ScenePlan.total_s` plus one overlap per cross-fade.
    """
    return sum(scene.end_s - scene.start_s for scene in plan.scenes)


def validate(plan: ScenePlan) -> list[str]:
    """Return the problems that make ``plan`` unusable, as messages.

    Reports an empty plan, negative scene lengths, an overlap that swallows
    the shortest scene, and scenes whose starts are out of order. An empty
    list means the plan is valid.
    """
    errors: list[str] = []
    if not plan.scenes:
        return ["plan has no scenes"]
    for scene in plan.scenes:
        length = scene.end_s - scene.start_s
        if length < 0:
            errors.append(f"scene {scene.name!r} has negative length {length:g}s")
    if len(plan.scenes) >= 2 and plan.overlaps_s > 0:
        shortest = min(scene.end_s - scene.start_s for scene in plan.scenes)
        if plan.overlaps_s >= shortest:
            errors.append(f"overlap {plan.overlaps_s:g}s >= shortest scene length {shortest:g}s")
    for previous, scene in itertools.pairwise(plan.scenes):
        if scene.start_s < previous.start_s:
            errors.append(
                f"scene {scene.name!r} starts at {scene.start_s:g}s before {previous.name!r} at {previous.start_s:g}s"
            )
    return errors


def to_dict(plan: ScenePlan) -> dict[str, object]:
    """Serialise ``plan`` to a plain, JSON-friendly dict."""
    return {
        "scenes": [{"name": scene.name, "start_s": scene.start_s, "end_s": scene.end_s} for scene in plan.scenes],
        "overlaps_s": plan.overlaps_s,
        "total_s": plan.total_s,
        "crossfades": [{"from": a, "to": b, "duration_s": d} for a, b, d in plan.crossfades],
    }
