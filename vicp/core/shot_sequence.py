"""Shot sequences: arrange several recipe shots into one full-film timeline.

video-shotcraft's ``sequences/promo-energy-arc`` describes a full promo as an
energy curve - low brand opening, a single hero shot, a climbing feature
section and a peak launch - rather than one card. This module clones that
skeleton in Python: each :class:`SequenceSlot` reserves a share of the total
duration, a recipe is picked (explicitly or from the slot's category) and the
staged shot timelines from :func:`vicp.core.shot_compose.compose_shot` are
rescaled, offset and concatenated with transitions between shots.

The result is a normal :class:`~vicp.core.schemas.Timeline`, so it renders,
exports and edits like any other timeline. The mapping is pure and
deterministic: same inputs in, same timeline out.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import get_args

from .schemas import Layer, Timeline, Transition, TransitionType
from .shot_compose import compose_shot
from .shot_recipes import RECIPES, ShotRecipe, get

_MIN_FRAMES_PER_SHOT = 12


@dataclass(frozen=True)
class SequenceSlot:
    """One segment of a sequence arc."""

    role: str
    share: float  # fraction of the total duration
    category: str  # recipe category used when no explicit ids are given
    energy: str  # human label, kept in the docs only


# The default promo skeleton (opening -> hero -> feature climb -> launch),
# mirroring video-shotcraft's promo-energy-arc table.
PROMO_ENERGY_ARC: tuple[SequenceSlot, ...] = (
    SequenceSlot("brand-open", 0.10, "opening", "low"),
    SequenceSlot("hero", 0.13, "camera", "medium"),
    SequenceSlot("feature-climb", 0.60, "ui-entrance", "high"),
    SequenceSlot("launch", 0.17, "outro", "peak"),
)

# Named arc catalogue. Each is a full-film skeleton built from the same slot
# vocabulary, so a caller picks one by id instead of importing a tuple.
ARCS: dict[str, tuple[SequenceSlot, ...]] = {
    "promo-energy-arc": PROMO_ENERGY_ARC,
    "launch-teaser": (
        SequenceSlot("brand-open", 0.12, "opening", "low"),
        SequenceSlot("hook", 0.18, "effects", "medium"),
        SequenceSlot("feature-climb", 0.52, "ui-entrance", "high"),
        SequenceSlot("launch", 0.18, "outro", "peak"),
    ),
    "explainer": (
        SequenceSlot("intro", 0.10, "opening", "low"),
        SequenceSlot("concept", 0.30, "typography", "medium"),
        SequenceSlot("evidence", 0.32, "data", "high"),
        SequenceSlot("walkthrough", 0.18, "interaction", "high"),
        SequenceSlot("outro", 0.10, "outro", "medium"),
    ),
    "social-teaser": (
        SequenceSlot("hook", 0.15, "opening", "medium"),
        SequenceSlot("punch", 0.35, "effects", "high"),
        SequenceSlot("seam", 0.20, "transition", "high"),
        SequenceSlot("payoff", 0.30, "outro", "peak"),
    ),
}


def resolve_arc(arc: tuple[SequenceSlot, ...] | str) -> tuple[SequenceSlot, ...]:
    """Resolve a named arc to its slots, passing tuples through unchanged."""
    if not isinstance(arc, str):
        return arc
    try:
        return ARCS[arc]
    except KeyError:
        raise ValueError(f"unknown sequence arc: {arc!r} (known: {', '.join(ARCS)})") from None


def arc_recipes(arc: tuple[SequenceSlot, ...] = PROMO_ENERGY_ARC) -> list[ShotRecipe]:
    """First recipe (catalogue order) of each slot's category; deterministic."""
    chosen: list[ShotRecipe] = []
    for slot in arc:
        match = next((recipe for recipe in RECIPES if recipe.category == slot.category), None)
        if match is None:
            raise ValueError(f"no shot recipe in category {slot.category!r} for slot {slot.role!r}")
        chosen.append(match)
    return chosen


def allocate_frames(shares: list[float], total_frames: int) -> list[int]:
    """Split ``total_frames`` by ``shares``; the sum is exactly ``total_frames``.

    Every slot gets at least ``_MIN_FRAMES_PER_SHOT``; the rest is distributed
    proportionally with largest-remainder rounding so the invariant holds for
    skewed shares too.
    """
    if not shares or any(not math.isfinite(share) or share <= 0 for share in shares):
        raise ValueError("shares must be non-empty and positive")
    if isinstance(total_frames, bool) or not isinstance(total_frames, int):
        raise ValueError("total_frames must be an integer")
    minimum = _MIN_FRAMES_PER_SHOT * len(shares)
    if total_frames < minimum:
        raise ValueError(f"total_frames must be at least {minimum}")
    extra = total_frames - minimum
    # Exact rationals: float shares overflow to inf (or lose precision past
    # 2**53) on adversarial totals, breaking the exact-sum contract.
    weight = sum(Fraction(share) for share in shares)
    exact = [Fraction(extra) * Fraction(share) / weight for share in shares]
    allocated = [_MIN_FRAMES_PER_SHOT + int(value) for value in exact]
    remainder = total_frames - sum(allocated)
    by_fraction = sorted(range(len(shares)), key=lambda index: exact[index] - int(exact[index]), reverse=True)
    for position in range(remainder):
        allocated[by_fraction[position % len(by_fraction)]] += 1
    assert sum(allocated) == total_frames
    return allocated


def _rescale(shot: Timeline, frames: int, offset: int, prefix: str) -> list[Layer]:
    """Rescale one shot to ``frames`` and shift it to ``offset``, prefixing ids.

    Every layer-relative frame field (keyframes, enter/exit, mobject animation,
    loop) is scaled with the layer, otherwise animations would not finish (or
    would finish early) after a duration change. The result is re-validated
    through ``Layer`` because ``model_copy`` skips validators.
    """
    ratio = frames / shot.duration_f
    layers: list[Layer] = []
    for layer in shot.layers:
        start = offset + round(layer.start_f * ratio)
        # Independent rounding must never collapse a layer to zero length.
        end = max(start + 1, offset + round(layer.end_f * ratio))
        span = end - start
        updates: dict[str, object] = {"id": f"{prefix}-{layer.id}", "start_f": start, "end_f": end}
        if layer.keyframes:
            updates["keyframes"] = [
                {**keyframe.model_dump(), "f": min(span, round(keyframe.f * ratio))} for keyframe in layer.keyframes
            ]
        for motion_name in ("enter", "exit"):
            motion = getattr(layer, motion_name)
            if motion is not None:
                # Motion.frames is bounded by the schema (<= 600), so clamp to both.
                updates[motion_name] = {
                    **motion.model_dump(),
                    "frames": max(1, min(span, 600, round(motion.frames * ratio))),
                }
        if layer.animation is not None:
            animation = layer.animation
            updates["animation"] = {
                **animation.model_dump(),
                "start_f": min(max(0, span - 1), round(animation.start_f * ratio)),
                "end_f": min(span, round(animation.end_f * ratio)) if animation.end_f is not None else None,
            }
        if layer.loop_f:
            updates["loop_f"] = max(1, round(layer.loop_f * ratio))
        # Revalidate from a dict: pydantic does not revalidate already-built models.
        layers.append(Layer.model_validate({**layer.model_dump(), **updates}))
    return layers


def compose_sequence(
    recipe_ids: list[str] | None = None,
    *,
    total_frames: int = 900,
    fps: int = 30,
    arc: tuple[SequenceSlot, ...] | str = PROMO_ENERGY_ARC,
    transition: TransitionType = "whip",
    slot_recipes: list[str] | None = None,
) -> Timeline:
    """Build one timeline from a sequence arc or an explicit recipe list.

    With ``recipe_ids`` the duration is split evenly across the given shots (the
    arc's shares are ignored); otherwise the arc picks a recipe per slot and
    uses its shares. ``slot_recipes`` overrides the recipe of each arc slot
    while keeping the arc's shares. Every shot is rescaled to its allocated frames and a short
    transition (default whip) marks each seam.
    """
    if recipe_ids is not None and not recipe_ids:
        raise ValueError("recipe_ids must be non-empty")
    if recipe_ids and slot_recipes is not None:
        raise ValueError("slot_recipes only applies to arcs (omit recipe_ids)")
    if transition not in get_args(TransitionType):
        raise ValueError(f"unknown transition: {transition!r}")
    if recipe_ids:
        recipes: list[ShotRecipe] = []
        for recipe_id in recipe_ids:
            recipe = get(recipe_id)
            if recipe is None:
                raise ValueError(f"unknown shot recipe: {recipe_id}")
            recipes.append(recipe)
        shares = [1.0] * len(recipes)
    else:
        arc = resolve_arc(arc)
        recipes = arc_recipes(arc)
        shares = [slot.share for slot in arc]
        if slot_recipes is not None:
            # Keep the arc's shape but choose the recipe per slot.
            if len(slot_recipes) != len(recipes):
                raise ValueError(f"slot_recipes must have one id per slot ({len(recipes)})")
            chosen: list[ShotRecipe] = []
            for recipe_id in slot_recipes:
                recipe = get(recipe_id)
                if recipe is None:
                    raise ValueError(f"unknown shot recipe: {recipe_id}")
                chosen.append(recipe)
            recipes = chosen
    allocated = allocate_frames(shares, total_frames)

    layers: list[Layer] = []
    transitions: list[Transition] = []
    offset = 0
    for index, (recipe, frames) in enumerate(zip(recipes, allocated, strict=True)):
        layers.extend(_rescale(compose_shot(recipe, fps=fps), frames, offset, str(index)))
        if index:
            transitions.append(Transition(at_f=offset, type=transition, frames=8))
        offset += frames
    return Timeline(fps=fps, width=1280, height=720, duration_f=offset, layers=layers, transitions=transitions)
