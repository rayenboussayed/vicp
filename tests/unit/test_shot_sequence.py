"""Shot sequences: arc allocation and multi-shot timeline composition."""

from __future__ import annotations

import pytest

from vicp.core.shot_recipes import RECIPES
from vicp.core.shot_sequence import (
    PROMO_ENERGY_ARC,
    SequenceSlot,
    allocate_frames,
    arc_recipes,
    compose_sequence,
)


def test_allocate_frames_splits_total() -> None:
    assert allocate_frames([0.5, 0.5], 300) == [150, 150]
    assert sum(allocate_frames([0.1, 0.13, 0.6, 0.17], 901)) == 901
    # The remainder lands on the last slot.
    parts = allocate_frames([1, 1, 1], 100)
    assert sum(parts) == 100 and parts[-1] == 100 - parts[0] - parts[1]


def test_allocate_frames_validates() -> None:
    with pytest.raises(ValueError, match="positive"):
        allocate_frames([], 100)
    with pytest.raises(ValueError, match="at least"):
        allocate_frames([1.0], 5)


def test_arc_recipes_follows_slot_categories() -> None:
    recipes = arc_recipes()
    assert [r.category for r in recipes] == [slot.category for slot in PROMO_ENERGY_ARC]
    assert all(r in RECIPES for r in recipes)
    with pytest.raises(ValueError, match="no shot recipe"):
        arc_recipes((SequenceSlot("x", 1.0, "missing-category", "low"),))


def test_compose_sequence_from_arc() -> None:
    timeline = compose_sequence(total_frames=300)
    assert timeline.duration_f == 300
    assert len(timeline.transitions) == len(PROMO_ENERGY_ARC) - 1
    ids = [layer.id for layer in timeline.layers]
    assert len(ids) == len(set(ids))  # prefixed per shot
    assert timeline.transitions[0].at_f > 0


def test_compose_sequence_from_explicit_ids() -> None:
    timeline = compose_sequence(["crash-zoom-punch", "radial-wave"], total_frames=120)
    assert timeline.duration_f == 120
    assert all(layer.id.startswith(("0-", "1-")) for layer in timeline.layers)
    with pytest.raises(ValueError, match="unknown shot recipe"):
        compose_sequence(["nope"], total_frames=120)
