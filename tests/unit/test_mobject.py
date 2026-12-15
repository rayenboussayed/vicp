"""Manim-style mobject animations: pure frame math and compositor integration."""

from __future__ import annotations

import numpy as np
import pytest

from vicp.core import mobject
from vicp.core.schemas import Layer, MobjectAnimation, Timeline


def test_frame_at_kinds() -> None:
    fade_in = MobjectAnimation(kind="fade_in")
    assert mobject.frame_at(fade_in, 0.0).opacity == 0.0
    assert mobject.frame_at(fade_in, 1.0).opacity == 1.0
    assert mobject.frame_at(MobjectAnimation(kind="fade_out"), 0.25).opacity == pytest.approx(0.75)
    write = mobject.frame_at(MobjectAnimation(kind="write"), 0.5)
    assert write.reveal == 0.5 and write.reveal_dir == "right"
    grow = mobject.frame_at(MobjectAnimation(kind="grow_from_center"), 0.5)
    assert grow.scale == 0.5 and grow.opacity == 1.0
    grow_early = mobject.frame_at(MobjectAnimation(kind="grow_from_center"), 0.1)
    assert grow_early.scale == 0.1 and grow_early.opacity == pytest.approx(0.2)
    transform = mobject.frame_at(
        MobjectAnimation(kind="transform", target_scale=2.0, target_rotation=90.0, target_opacity=0.5), 0.5
    )
    assert transform.scale == 1.5
    assert transform.rotation == 45.0
    assert transform.opacity == 0.75


def test_frame_at_extended_kinds() -> None:
    import math

    flash = mobject.frame_at(MobjectAnimation(kind="flash"), 0.5)
    assert flash.flash == pytest.approx(1.0)
    assert mobject.frame_at(MobjectAnimation(kind="flash"), 0.0).flash == pytest.approx(0.0)
    wiggle = mobject.frame_at(MobjectAnimation(kind="wiggle"), 0.25)
    assert wiggle.rotation != 0.0 and wiggle.dx != 0.0
    indicate = mobject.frame_at(MobjectAnimation(kind="indicate"), 0.5)
    assert indicate.scale == pytest.approx(1.2)
    assert mobject.frame_at(MobjectAnimation(kind="indicate"), 1.0).scale == pytest.approx(1.0)
    edge = mobject.frame_at(MobjectAnimation(kind="grow_from_edge", edge="up"), 0.4)
    assert edge.reveal == pytest.approx(0.4) and edge.reveal_dir == "down"  # grows from the top edge downward
    path = mobject.frame_at(MobjectAnimation(kind="move_along_path", path=[(0.0, 0.0), (0.1, 0.2)]), 0.5)
    assert path.dx == pytest.approx(0.05) and path.dy == pytest.approx(0.1)
    three = mobject.frame_at(MobjectAnimation(kind="move_along_path", path=[(0.0, 0.0), (0.1, 0.0), (0.1, 0.2)]), 0.75)
    assert three.dx == pytest.approx(0.1) and three.dy == pytest.approx(0.1)
    assert math.isclose(mobject.frame_at(MobjectAnimation(kind="flash"), 2.0).flash, 0.0, abs_tol=1e-9)


def test_frame_at_further_kinds() -> None:
    import math

    rotate = mobject.frame_at(MobjectAnimation(kind="rotate"), 0.25)
    assert rotate.rotation == pytest.approx(90.0)
    half = mobject.frame_at(MobjectAnimation(kind="rotate", target_rotation=180.0), 0.5)
    assert half.rotation == pytest.approx(90.0)
    scale = mobject.frame_at(MobjectAnimation(kind="scale_in_place", target_scale=2.0), 0.5)
    assert scale.scale == pytest.approx(1.5)
    shift = mobject.frame_at(MobjectAnimation(kind="shift", path=[(0.0, 0.0), (0.0, -0.1)]), 1.0)
    assert shift.dy == pytest.approx(-0.1)
    passing = mobject.frame_at(MobjectAnimation(kind="show_passing_flash"), 0.5)
    assert passing.flash == pytest.approx(1.0)
    assert math.isclose(mobject.frame_at(MobjectAnimation(kind="show_passing_flash"), 0.0).flash, 0.0)


def test_frame_at_manim_extras() -> None:
    spin = mobject.frame_at(MobjectAnimation(kind="spin_in"), 0.5)
    assert spin.scale == pytest.approx(0.5)
    assert spin.rotation == pytest.approx(-180.0)
    assert spin.opacity == pytest.approx(1.0)
    assert mobject.frame_at(MobjectAnimation(kind="spin_in"), 0.25).opacity == pytest.approx(0.5)

    border = mobject.frame_at(MobjectAnimation(kind="draw_border_then_fill"), 0.3)
    assert border.reveal == pytest.approx(0.5) and border.reveal_dir == "right"
    assert border.opacity == pytest.approx(1.0)  # the wipe must stay visible
    fill = mobject.frame_at(MobjectAnimation(kind="draw_border_then_fill"), 0.8)
    assert fill.reveal == pytest.approx(1.0) and fill.opacity == pytest.approx(1.0)

    assert mobject.frame_at(MobjectAnimation(kind="blink"), 0.0).opacity == pytest.approx(1.0)
    assert mobject.frame_at(MobjectAnimation(kind="blink"), 1 / 6).opacity == pytest.approx(0.0)
    assert mobject.frame_at(MobjectAnimation(kind="blink"), 1.0).opacity == pytest.approx(1.0)

    wave = mobject.frame_at(MobjectAnimation(kind="broadcast"), 0.5)
    assert wave.scale == pytest.approx(1.75) and wave.opacity == pytest.approx(0.5)
    end = mobject.frame_at(MobjectAnimation(kind="broadcast"), 1.0)
    assert end.scale == pytest.approx(2.5) and end.opacity == pytest.approx(0.0)


def test_frame_at_grow_from_point_and_fade_transform() -> None:
    point = mobject.frame_at(MobjectAnimation(kind="grow_from_point", path=[(0.2, -0.1)]), 0.5)
    assert point.scale == pytest.approx(0.5) and point.opacity == pytest.approx(1.0)
    # Scaling around a point is a scale plus a compensating offset.
    assert point.dx == pytest.approx(0.1) and point.dy == pytest.approx(-0.05)
    centered = mobject.frame_at(MobjectAnimation(kind="grow_from_point"), 0.5)
    assert centered.dx == pytest.approx(0.0) and centered.dy == pytest.approx(0.0)

    anim = MobjectAnimation(kind="fade_transform", target_scale=2.0, target_rotation=90.0, target_opacity=0.5)
    assert mobject.frame_at(anim, 0.0).opacity == pytest.approx(1.0)
    mid = mobject.frame_at(anim, 0.5)
    assert mid.opacity == pytest.approx(0.0)  # fully crossfaded at the midpoint
    assert mid.scale == pytest.approx(1.5) and mid.rotation == pytest.approx(45.0)
    end = mobject.frame_at(anim, 1.0)
    assert end.opacity == pytest.approx(0.5) and end.scale == pytest.approx(2.0)
    # Opacity is physically bounded: overshooting easings clamp it to [0, 1].
    assert mobject.frame_at(MobjectAnimation(kind="fade_transform", target_opacity=0.0), 1.1).opacity == pytest.approx(
        0.0
    )
    assert mobject.frame_at(MobjectAnimation(kind="transform", target_opacity=1.0), 1.5).opacity == pytest.approx(1.0)


def test_frame_at_fade_point_kinds() -> None:
    fade_in = mobject.frame_at(MobjectAnimation(kind="fade_in_from_point", path=[(0.2, -0.1)]), 0.5)
    assert fade_in.opacity == pytest.approx(0.5)
    assert fade_in.dx == pytest.approx(0.1) and fade_in.dy == pytest.approx(-0.05)
    centered = mobject.frame_at(MobjectAnimation(kind="fade_in_from_point"), 0.0)
    assert centered.dx == pytest.approx(0.0) and centered.dy == pytest.approx(0.0)

    fade_out = mobject.frame_at(MobjectAnimation(kind="fade_out_to_point", path=[(0.2, -0.1)]), 0.5)
    assert fade_out.opacity == pytest.approx(0.5)
    assert fade_out.dx == pytest.approx(0.1) and fade_out.dy == pytest.approx(-0.05)
    assert mobject.frame_at(MobjectAnimation(kind="fade_out_to_point"), 1.0).opacity == pytest.approx(0.0)

    creation = mobject.frame_at(MobjectAnimation(kind="show_creation_then_fade_out"), 0.3)
    assert creation.reveal == pytest.approx(0.5) and creation.opacity == pytest.approx(1.0)
    fading = mobject.frame_at(MobjectAnimation(kind="show_creation_then_fade_out"), 0.8)
    assert fading.reveal == pytest.approx(1.0) and fading.opacity == pytest.approx(0.5)


def test_show_partial_band() -> None:
    anim = MobjectAnimation(kind="show_partial", partial_start=0.2, partial_end=0.8)
    mid = mobject.frame_at(anim, 0.5)
    assert mid.reveal_start == pytest.approx(0.2) and mid.reveal == pytest.approx(0.5)
    assert mobject.frame_at(anim, 1.0).reveal == pytest.approx(0.8)
    # Groups intersect their bands: the latest start wins.
    merged = mobject.compose_frames([mobject.MobjectFrame(reveal_start=0.2), mobject.MobjectFrame(reveal_start=0.4)])
    assert merged.reveal_start == pytest.approx(0.4)
    with pytest.raises(ValueError, match="partial_end"):
        MobjectAnimation(kind="show_partial", partial_start=0.5, partial_end=0.5)


def test_group_composes_children() -> None:
    group = MobjectAnimation(
        group=[MobjectAnimation(kind="fade_in", ease="linear"), MobjectAnimation(kind="indicate", ease="linear")]
    )
    frame = mobject.frame_at(group, 0.5)
    assert frame.opacity == pytest.approx(0.5)
    assert frame.scale == pytest.approx(1.2)
    reveal = mobject.frame_at(
        MobjectAnimation(group=[MobjectAnimation(kind="write"), MobjectAnimation(kind="fade_in")]), 0.5
    )
    assert reveal.reveal == pytest.approx(0.5) and reveal.reveal_dir == "right"
    assert reveal.opacity == pytest.approx(0.5)


def test_group_lagged_start_staggers() -> None:
    group = MobjectAnimation(
        group=[MobjectAnimation(kind="fade_in", ease="linear"), MobjectAnimation(kind="indicate", ease="linear")],
        lag=1.0,
    )
    first = mobject.frame_at(group, 0.25)  # child0 at 0.5, child1 still at 0
    assert first.opacity == pytest.approx(0.5)
    assert first.scale == pytest.approx(1.0)
    last = mobject.frame_at(group, 0.75)  # child0 done, child1 at 0.5
    assert last.opacity == pytest.approx(1.0)
    assert last.scale == pytest.approx(1.2)


def test_group_succession_runs_children_in_order() -> None:
    group = MobjectAnimation(
        group=[MobjectAnimation(kind="fade_in", ease="linear"), MobjectAnimation(kind="indicate", ease="linear")],
        group_mode="succession",
    )
    first = mobject.frame_at(group, 0.25)  # child0 at 0.5, child1 not started
    assert first.opacity == pytest.approx(0.5)
    assert first.scale == pytest.approx(1.0)
    second = mobject.frame_at(group, 0.75)  # child0 done, child1 at 0.5
    assert second.opacity == pytest.approx(1.0)
    assert second.scale == pytest.approx(1.2)
    assert mobject.frame_at(group, 0.5).opacity == pytest.approx(1.0)  # seam: child0 exactly done


def test_succession_honours_child_ease() -> None:
    group = MobjectAnimation(
        group=[MobjectAnimation(kind="fade_in", ease="inQuad"), MobjectAnimation(kind="fade_in", ease="inQuad")],
        group_mode="succession",
    )
    # First child is half-way through its window; inQuad(0.5) is 0.25, not 0.5.
    assert mobject.frame_at(group, 0.25).opacity == pytest.approx(0.25)


def test_group_rejects_nesting() -> None:
    child = MobjectAnimation(group=[MobjectAnimation(kind="fade_in")])
    with pytest.raises(ValueError, match="must not be groups"):
        MobjectAnimation(group=[child])


def test_group_rejects_explicit_kind() -> None:
    with pytest.raises(ValueError, match="kind is ignored"):
        MobjectAnimation(kind="write", group=[MobjectAnimation(kind="fade_in")])
    # The default kind round-trips: dumps always emit kind, so a stored group
    # must validate again (shot rescaling depends on this).
    grouped = MobjectAnimation(group=[MobjectAnimation(kind="fade_in")])
    assert MobjectAnimation.model_validate(grouped.model_dump()).group == grouped.group
    assert MobjectAnimation(kind="fade_in", group=[MobjectAnimation(kind="write")]).kind == "fade_in"


def test_move_along_path_validates() -> None:
    with pytest.raises(ValueError, match="at least two"):
        MobjectAnimation(kind="move_along_path", path=[(0.0, 0.0)])
    # A path shorter than two points never reaches _along_path via the schema,
    # but the pure helper stays total.
    assert mobject._along_path([], 0.5) == mobject.MobjectFrame()


def test_frame_at_clamps() -> None:
    anim = MobjectAnimation(kind="fade_in")
    assert mobject.frame_at(anim, -5).opacity == 0.0
    assert mobject.frame_at(anim, 5).opacity == 1.0


def test_progress_windows() -> None:
    anim = MobjectAnimation(kind="fade_in", start_f=10, end_f=20, ease="linear")
    assert mobject.progress(anim, 5, 100) == 0.0  # before window
    assert mobject.progress(anim, 10, 100) == 0.0
    assert mobject.progress(anim, 15, 100) == pytest.approx(5 / 9)  # half-open window: last frame reaches 1
    assert mobject.progress(anim, 20, 100) == 1.0  # after window
    assert mobject.progress(MobjectAnimation(kind="fade_in", start_f=5, end_f=5), 5, 100) is None


def test_frame_for_defaults_and_identity() -> None:
    assert mobject.frame_for(None, 0, 30) == mobject.MobjectFrame()
    assert mobject.frame_for(MobjectAnimation(kind="fade_in"), 0, 0) == mobject.MobjectFrame()
    anim = MobjectAnimation(kind="fade_in", ease="linear")
    assert mobject.frame_for(anim, 15, 30).opacity == pytest.approx(15 / 29)


def test_layer_schema_accepts_animation() -> None:
    layer = Layer.model_validate(
        {"id": "a", "start_f": 0, "end_f": 30, "source": {"kind": "text", "text": "hi"}, "animation": {"kind": "write"}}
    )
    assert layer.animation is not None and layer.animation.kind == "write"
    plain = Layer.model_validate({"id": "b", "start_f": 0, "end_f": 30, "source": {"kind": "text", "text": "hi"}})
    assert plain.animation is None
    with pytest.raises(ValueError):
        MobjectAnimation(kind="fade_in", end_f=0)


def _timeline(animation: dict[str, object]) -> Timeline:
    return Timeline.model_validate(
        {
            "width": 320,
            "height": 180,
            "duration_f": 30,
            "layers": [
                {
                    "id": "t",
                    "start_f": 0,
                    "end_f": 30,
                    "source": {"kind": "text", "text": "Hello", "size": 0.2},
                    "animation": animation,
                }
            ],
        }
    )


def test_compositor_applies_animation() -> None:
    from vicp.core.media.compositor import Compositor

    t = _timeline({"kind": "fade_in", "ease": "linear"})
    c = Compositor(t, lambda _r: None)
    first = c.frame(0)
    last = c.frame(29)
    assert first.shape == (180, 320, 3) and last.shape == (180, 320, 3)
    # Fully faded-in frame has at least as much ink as the first frame.
    assert int(np.asarray(last).sum()) >= int(np.asarray(first).sum())


def test_compositor_write_reveals() -> None:
    from vicp.core.media.compositor import Compositor

    t = _timeline({"kind": "write", "ease": "linear"})
    c = Compositor(t, lambda _r: None)
    early = c.frame(2)
    late = c.frame(27)
    assert int(np.asarray(late).sum()) > int(np.asarray(early).sum())


def test_compositor_draw_border_is_visible_early() -> None:
    from vicp.core.media.compositor import Compositor

    t = _timeline({"kind": "draw_border_then_fill", "ease": "linear"})
    c = Compositor(t, lambda _r: None)
    early = c.frame(2)  # outline phase: previously fully transparent
    late = c.frame(27)
    assert int(np.asarray(early).sum()) > 0
    assert int(np.asarray(late).sum()) >= int(np.asarray(early).sum())


def test_compositor_show_partial_band() -> None:
    from vicp.core.media.compositor import Compositor

    t = _timeline({"kind": "show_partial", "partial_start": 0.3, "partial_end": 0.7, "ease": "linear"})
    c = Compositor(t, lambda _r: None)
    first, early, late = (int(np.asarray(c.frame(f)).sum()) for f in (0, 2, 27))
    assert first < early < late  # zero-width band at u=0, then a growing window


def test_compositor_flash_brightens() -> None:
    from vicp.core.media.compositor import Compositor

    t = _timeline({"kind": "flash", "ease": "linear"})
    c = Compositor(t, lambda _r: None)
    middle = int(np.asarray(c.frame(15)).sum())
    edge = int(np.asarray(c.frame(0)).sum())
    assert middle > edge


def test_last_window_frame_reaches_full_progress() -> None:
    # Half-open window: frame end-1 must show the final pose (regression for the
    # off-by-one where a whole-layer fade_out never reached 0).
    anim = MobjectAnimation(kind="fade_out", ease="linear")
    assert mobject.frame_for(anim, 29, 30).opacity == pytest.approx(0.0)


def test_succession_keeps_future_children_untouched() -> None:
    group = MobjectAnimation(
        group=[MobjectAnimation(kind="fade_in", ease="linear"), MobjectAnimation(kind="fade_in", ease="linear")],
        group_mode="succession",
    )
    # First child halfway; the second must not multiply the opacity by 0.
    assert mobject.frame_at(group, 0.25).opacity == pytest.approx(0.5)
    assert mobject.frame_at(group, 0.0).opacity == pytest.approx(0.0)


def test_overshooting_ease_is_not_clamped():
    # outBack overshoots past 1; the clamp must not flatten it.
    from vicp.core.media.easing import ease

    u = ease("outBack", 0.6)
    assert u > 1.0
    assert mobject.frame_at(MobjectAnimation(kind="scale_in_place", target_scale=2.0), u).scale > 2.0


def test_grow_from_edge_maps_to_travel_direction() -> None:
    # Manim's GrowFromEdge(LEFT) anchors left and the front travels right.
    assert mobject.frame_at(MobjectAnimation(kind="grow_from_edge", edge="left"), 0.5).reveal_dir == "right"
    assert mobject.frame_at(MobjectAnimation(kind="grow_from_edge", edge="up"), 0.5).reveal_dir == "down"


def test_unknown_kind_is_an_assertion_not_a_silent_transform() -> None:
    bogus = MobjectAnimation.model_construct(kind="bogus")
    with pytest.raises(AssertionError):
        mobject.frame_at(bogus, 0.5)


def test_frame_at_more_kinds() -> None:
    import math

    spiral = mobject.frame_at(MobjectAnimation(kind="spiral_in"), 0.5)
    assert spiral.rotation == pytest.approx(180.0)
    assert spiral.opacity == pytest.approx(0.5)
    assert (spiral.dx, spiral.dy) != (0.0, 0.0)
    assert mobject.frame_at(MobjectAnimation(kind="spiral_in"), 1.0).dx == pytest.approx(0.0)
    shrink = mobject.frame_at(MobjectAnimation(kind="shrink_to_center"), 0.25)
    assert shrink.scale == pytest.approx(0.75) and shrink.opacity == pytest.approx(0.75)
    assert mobject.frame_at(MobjectAnimation(kind="shrink_to_center"), 2.0).scale == 0.0
    focus = mobject.frame_at(MobjectAnimation(kind="focus_on"), 0.5)
    assert focus.scale == pytest.approx(1.1) and focus.flash == pytest.approx(1.0)
    assert math.isclose(mobject.frame_at(MobjectAnimation(kind="focus_on"), 1.0).flash, 0.0, abs_tol=1e-9)
    unwrite = mobject.frame_at(MobjectAnimation(kind="unwrite"), 0.25)
    assert unwrite.reveal == pytest.approx(0.75) and unwrite.reveal_dir == "right"
    assert mobject.frame_at(MobjectAnimation(kind="unwrite"), 2.0).reveal == 0.0
