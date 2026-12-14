"""Shot sequences: arc allocation and multi-shot timeline composition."""

from __future__ import annotations

import pytest

from vicp.core.shot_recipes import RECIPES
from vicp.core.shot_sequence import (
    ARCS,
    PROMO_ENERGY_ARC,
    SequenceSlot,
    allocate_frames,
    arc_recipes,
    compose_sequence,
    resolve_arc,
)


def test_allocate_frames_splits_total() -> None:
    assert allocate_frames([0.5, 0.5], 300) == [150, 150]
    assert sum(allocate_frames([0.1, 0.13, 0.6, 0.17], 901)) == 901
    # Largest remainder: ties keep slot order, so the extra goes to the first slot.
    assert allocate_frames([1, 1, 1], 100) == [34, 33, 33]
    # The minimum floor distorts small shares on purpose (12 frames each, rest proportional).
    assert allocate_frames([10, 1], 100) == [81, 19]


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


def test_named_arcs_resolve_and_validate() -> None:
    assert resolve_arc("promo-energy-arc") is PROMO_ENERGY_ARC
    custom = (SequenceSlot("x", 1.0, "opening", "low"),)
    assert resolve_arc(custom) is custom
    with pytest.raises(ValueError, match="unknown sequence arc"):
        resolve_arc("nope")
    # Every named arc maps onto real recipe categories and positive shares.
    for name, arc in ARCS.items():
        assert len(arc_recipes(arc)) == len(arc), name
        assert all(slot.share > 0 for slot in arc), name


def test_compose_sequence_by_arc_name() -> None:
    timeline = compose_sequence(total_frames=240, arc="social-teaser")
    assert timeline.duration_f == 240
    assert len(timeline.transitions) == len(ARCS["social-teaser"]) - 1
    assert all(transition.type == "whip" for transition in timeline.transitions)  # default seam
    wiped = compose_sequence(total_frames=240, arc="social-teaser", transition="wipe")
    assert all(transition.type == "wipe" for transition in wiped.transitions)


def test_compose_sequence_validates_options() -> None:
    with pytest.raises(ValueError, match="only applies to arcs"):
        compose_sequence(["crash-zoom-punch"], total_frames=120, slot_recipes=["crash-zoom-punch"])
    with pytest.raises(ValueError, match="unknown transition"):
        compose_sequence(total_frames=120, transition="bogus")  # type: ignore[arg-type]


def test_compose_sequence_from_arc() -> None:
    timeline = compose_sequence(total_frames=300)
    assert timeline.duration_f == 300
    assert len(timeline.transitions) == len(PROMO_ENERGY_ARC) - 1
    ids = [layer.id for layer in timeline.layers]
    assert len(ids) == len(set(ids))  # prefixed per shot
    assert timeline.transitions[0].at_f > 0


def test_compose_sequence_slot_recipes() -> None:
    default = compose_sequence(total_frames=240)
    same = compose_sequence(total_frames=240, slot_recipes=[recipe.id for recipe in arc_recipes()])
    assert same.model_dump() == default.model_dump()  # the same ids keep the default staging
    custom = compose_sequence(total_frames=240, slot_recipes=["crash-zoom-punch"] * len(PROMO_ENERGY_ARC))
    assert custom.duration_f == 240 and custom.model_dump() != default.model_dump()
    with pytest.raises(ValueError, match="one id per slot"):
        compose_sequence(total_frames=240, slot_recipes=["crash-zoom-punch"])
    with pytest.raises(ValueError, match="unknown shot recipe"):
        compose_sequence(total_frames=240, slot_recipes=["nope"] * len(PROMO_ENERGY_ARC))


def test_compose_sequence_from_explicit_ids() -> None:
    timeline = compose_sequence(["crash-zoom-punch", "radial-wave"], total_frames=120)
    assert timeline.duration_f == 120
    assert all(layer.id.startswith(("0-", "1-")) for layer in timeline.layers)
    with pytest.raises(ValueError, match="unknown shot recipe"):
        compose_sequence(["nope"], total_frames=120)


def test_allocate_frames_is_exact_for_skewed_shares() -> None:
    assert sum(allocate_frames([10.0, 1.0], 100)) == 100
    assert sum(allocate_frames([0.1, 0.13, 0.6, 0.17], 48)) == 48
    assert min(allocate_frames([10.0, 1.0], 100)) >= 12


def test_allocate_frames_rejects_non_finite_and_non_int() -> None:
    with pytest.raises(ValueError, match="positive"):
        allocate_frames([float("nan"), 1.0], 100)
    with pytest.raises(ValueError, match="integer"):
        allocate_frames([1.0], 100.5)  # type: ignore[arg-type]


def test_compose_sequence_rejects_empty_list() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        compose_sequence([], total_frames=120)


@pytest.mark.parametrize("total", [24, 53, 97, 480])
def test_compose_sequence_rescales_relative_times(total: int) -> None:
    # Compressed shots must keep animations inside their rescaled layer windows;
    # rounding used to push them one frame past on many totals (e.g. 53).
    timeline = compose_sequence(["crash-zoom-punch", "grain-dissolve"], total_frames=total)
    for layer in timeline.layers:
        span = layer.end_f - layer.start_f
        if layer.animation is not None and layer.animation.end_f is not None:
            assert layer.animation.end_f <= span
        for keyframe in layer.keyframes:
            assert keyframe.f <= span


def test_rescale_scales_keyframes_and_loop() -> None:
    from vicp.core.schemas import Layer, TextSource, Timeline
    from vicp.core.shot_sequence import _rescale

    shot = Timeline(
        width=320,
        height=180,
        duration_f=30,
        layers=[
            Layer(
                id="a",
                start_f=0,
                end_f=30,
                source=TextSource(text="x"),
                keyframes=[{"f": 15, "x": 0.7}],
                loop_f=10,
            )
        ],
    )
    layer = _rescale(shot, 15, 5, "0")[0]
    assert layer.keyframes[0].f == 8
    assert layer.loop_f == 5
