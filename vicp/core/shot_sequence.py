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

from dataclasses import dataclass

from .schemas import Layer, Timeline, Transition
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
    """Split ``total_frames`` by ``shares``; the remainder goes to the last slot."""
    if not shares or any(share <= 0 for share in shares):
        raise ValueError("shares must be non-empty and positive")
    if total_frames < _MIN_FRAMES_PER_SHOT * len(shares):
        raise ValueError(f"total_frames must be at least {_MIN_FRAMES_PER_SHOT * len(shares)}")
    weight = sum(shares)
    allocated = [max(_MIN_FRAMES_PER_SHOT, round(total_frames * share / weight)) for share in shares]
    allocated[-1] = max(_MIN_FRAMES_PER_SHOT, total_frames - sum(allocated[:-1]))
    return allocated


def _rescale(shot: Timeline, frames: int, offset: int, prefix: str) -> list[Layer]:
    """Rescale one shot to ``frames`` and shift it to ``offset``, prefixing ids."""
    ratio = frames / shot.duration_f
    layers: list[Layer] = []
    for layer in shot.layers:
        start = offset + round(layer.start_f * ratio)
        end = offset + max(1, round(layer.end_f * ratio))
        layers.append(
            layer.model_copy(update={"id": f"{prefix}-{layer.id}", "start_f": start, "end_f": max(start + 1, end)})
        )
    return layers


def compose_sequence(
    recipe_ids: list[str] | None = None,
    *,
    total_frames: int = 900,
    fps: int = 30,
    arc: tuple[SequenceSlot, ...] = PROMO_ENERGY_ARC,
) -> Timeline:
    """Build one timeline from a sequence arc or an explicit recipe list.

    With ``recipe_ids`` the duration is split evenly across the given shots (the
    arc's shares are ignored); otherwise the arc picks a recipe per slot and
    uses its shares. Every shot is rescaled to its allocated frames and a short
    whip transition marks each seam.
    """
    if recipe_ids:
        recipes: list[ShotRecipe] = []
        for recipe_id in recipe_ids:
            recipe = get(recipe_id)
            if recipe is None:
                raise ValueError(f"unknown shot recipe: {recipe_id}")
            recipes.append(recipe)
        shares = [1.0] * len(recipes)
    else:
        recipes = arc_recipes(arc)
        shares = [slot.share for slot in arc]
    allocated = allocate_frames(shares, total_frames)

    layers: list[Layer] = []
    transitions: list[Transition] = []
    offset = 0
    for index, (recipe, frames) in enumerate(zip(recipes, allocated, strict=True)):
        layers.extend(_rescale(compose_shot(recipe, fps=fps), frames, offset, str(index)))
        if index:
            transitions.append(Transition(at_f=offset, type="whip", frames=8))
        offset += frames
    return Timeline(fps=fps, width=1280, height=720, duration_f=offset, layers=layers, transitions=transitions)
