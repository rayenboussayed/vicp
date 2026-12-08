"""Scene graph for long videos (fframes ``Scene`` parity).

A video is laid out as a list of :class:`Scene` spans on a seconds timeline.
:func:`plan_scenes` places them one after another, optionally overlapping
adjacent scenes for a cross-fade: with ``overlap_s`` each scene starts that
much before the previous one ends, so the plan is one overlap shorter per
join than the sum of the scene lengths.

:func:`scene_at` answers which scene covers a time, :func:`auto_duration`
is the ``Duration::Auto`` analog, :func:`validate` reports unusable plans and
:func:`to_dict` serialises one. :func:`get_scene_info` describes the scene
under a time and :func:`render_scenes` draws every scene of a plan through a
compositor, cross-fading the overlaps.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any

from PIL import Image

from .schemas import Timeline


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


def get_scene_info(plan: ScenePlan, t: float) -> dict[str, object]:
    """Describe the scene covering ``t`` seconds, or return ``{}`` outside the plan.

    The dict holds ``name``, ``index``, ``start_s``, ``end_s``, ``local_t``
    (seconds since the scene started) and ``progress`` (0..1 through it).
    Both scene ends are inclusive and the later scene wins on a join, as in
    :func:`scene_at`.
    """
    scene = scene_at(plan, t)
    if scene is None:
        return {}
    index = next(i for i in range(len(plan.scenes) - 1, -1, -1) if plan.scenes[i] is scene)
    length = scene.end_s - scene.start_s
    local_t = t - scene.start_s
    progress = 0.0 if length <= 0 else min(1.0, max(0.0, local_t / length))
    return {
        "name": scene.name,
        "index": index,
        "start_s": scene.start_s,
        "end_s": scene.end_s,
        "local_t": local_t,
        "progress": progress,
    }


def render_scenes(compositor: Any, plan: ScenePlan, *, crossfade: bool = True) -> list[Image.Image]:
    """Render every scene of ``plan`` through ``compositor``, cross-fading the overlaps.

    Each scene renders over its own frame range. The compositor has no range setter of its
    own, so this slices ``compositor.tl`` into a narrowed view for the scene, assigns it
    while the scene's frames are drawn and restores the original timeline afterwards (in a
    ``finally``). Frame numbers are not renumbered, so keyframes, idle motion, video times,
    captions and the compositor's frame-keyed caches stay valid inside a scene.

    Adjacent scenes share their overlap frames. With ``crossfade`` every shared frame is a
    PIL alpha blend weighted by its position inside the overlap, so neither scene is ever
    shown pure there; without it the later scene wins, as in :func:`scene_at`. Frames no
    scene covers are skipped, so the result has one image per covered frame, in timeline order.

    Args:
        compositor: Anything with ``frame(f)`` returning a PIL image or RGB array and a
            ``tl`` timeline carrying ``fps``.
        plan: The scenes to render.
        crossfade: Blend the overlaps instead of hard-cutting them.

    Returns:
        The rendered frames in playback order.
    """
    tl = compositor.tl
    ranges = [_scene_range(scene, tl.fps) for scene in plan.scenes]
    drawn: dict[int, Image.Image] = {}
    owner: dict[int, int] = {}
    for index, (start_f, end_f) in enumerate(ranges):
        compositor.tl = _scene_view(tl, start_f, end_f)
        try:
            frames = [_image(compositor.frame(f)) for f in range(start_f, end_f)]
        finally:
            compositor.tl = tl
        for offset, img in enumerate(frames):
            f = start_f + offset
            previous = owner.get(f)
            if previous is None:
                drawn[f] = img
            elif crossfade:
                overlap = max(1, min(ranges[previous][1], end_f) - start_f)
                drawn[f] = _blend(drawn[f], img, (offset + 1) / (overlap + 1))
            else:
                drawn[f] = img
            owner[f] = index
    return [drawn[f] for f in sorted(drawn)]


def _scene_range(scene: Scene, fps: int) -> tuple[int, int]:
    """The scene's frame range ``[start, end)``, never shorter than one frame."""
    start_f = round(scene.start_s * fps)
    return start_f, max(start_f + 1, round(scene.end_s * fps))


def _scene_view(tl: Timeline, start_f: int, end_f: int) -> Timeline:
    """The timeline narrowed to one scene's frame range, without renumbering.

    Layer and transition frame numbers stay absolute, so keyframes, idle motion, video
    times, captions and the compositor's frame-keyed caches stay valid; only content that
    cannot appear in the range survives and ``duration_f`` ends at the scene's last frame
    (frame numbers are absolute, so the view cannot shorten below ``end_f``).
    """
    return tl.model_copy(
        update={
            "duration_f": end_f,
            "layers": [layer for layer in tl.layers if layer.start_f < end_f and layer.end_f > start_f],
            "transitions": [transition for transition in tl.transitions if start_f <= transition.at_f < end_f],
        }
    )


def _image(frame: Any) -> Image.Image:
    """One compositor frame as a PIL image; the media compositor returns an RGB array."""
    return frame if isinstance(frame, Image.Image) else Image.fromarray(frame)


def _blend(base: Image.Image, top: Image.Image, alpha: float) -> Image.Image:
    """``top`` over ``base`` at ``alpha`` (0 keeps base, 1 keeps top), composited in RGBA."""
    base, layer = base.convert("RGBA"), top.convert("RGBA")
    layer.putalpha(layer.getchannel("A").point(lambda a: round(a * alpha)))
    return Image.alpha_composite(base, layer)
