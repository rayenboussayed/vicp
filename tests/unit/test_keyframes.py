"""Tests for the keyframe override model."""

from __future__ import annotations

import math
from itertools import pairwise

import pytest

from vicp.core.keyframes import (
    EASINGS,
    Keyframe,
    KeyframeTrack,
    animate,
    cubic_bezier,
    interpolate,
    settle_time,
    spring,
    to_dict,
    track,
    validate,
)


def _sample_track(easing_left: str = "linear", easing_right: str = "ease_out") -> KeyframeTrack:
    """Track of ``x`` from 10 at t=1 to 30 at t=3."""
    return track("x", [Keyframe(1.0, 10.0, easing_left), Keyframe(3.0, 30.0, easing_right)])


@pytest.mark.parametrize("name", sorted(EASINGS))
def test_easing_endpoints(name: str) -> None:
    curve = EASINGS[name]
    assert curve(0.0) == pytest.approx(0.0)
    assert curve(1.0) == pytest.approx(1.0)


def test_easing_values() -> None:
    assert EASINGS["linear"](0.25) == pytest.approx(0.25)
    assert EASINGS["ease_in"](0.5) == pytest.approx(0.125)
    assert EASINGS["ease_out"](0.5) == pytest.approx(0.875)
    assert EASINGS["ease_in_out"](0.25) == pytest.approx(0.0625)
    assert EASINGS["ease_in_out"](0.5) == pytest.approx(0.5)
    assert EASINGS["ease_in_out"](0.75) == pytest.approx(0.9375)
    assert EASINGS["step"](0.99) == 0.0
    assert EASINGS["step"](1.0) == 1.0


def test_interpolate_clamped_before_range() -> None:
    kf_track = _sample_track()
    assert interpolate(kf_track, 0.0) == pytest.approx(10.0)
    assert interpolate(kf_track, 1.0) == pytest.approx(10.0)


def test_interpolate_linear_inside() -> None:
    assert interpolate(_sample_track(), 2.0) == pytest.approx(20.0)


def test_interpolate_clamped_after_range() -> None:
    kf_track = _sample_track()
    assert interpolate(kf_track, 3.0) == pytest.approx(30.0)
    assert interpolate(kf_track, 4.0) == pytest.approx(30.0)


def test_interpolate_uses_left_keyframe_easing() -> None:
    # ease_in at u=0.5 gives 0.125; the right keyframe's easing must be ignored.
    kf_track = _sample_track(easing_left="ease_in", easing_right="linear")
    assert interpolate(kf_track, 2.0) == pytest.approx(10.0 + 20.0 * 0.125)


def test_interpolate_multiple_segments() -> None:
    kf_track = track("x", [Keyframe(0.0, 0.0), Keyframe(1.0, 10.0, "ease_in"), Keyframe(2.0, 20.0)])
    assert interpolate(kf_track, 0.5) == pytest.approx(5.0)
    # The ease_in on the middle keyframe shapes the second segment only.
    assert interpolate(kf_track, 1.5) == pytest.approx(10.0 + 10.0 * 0.125)


def test_interpolate_single_keyframe() -> None:
    kf_track = track("x", [Keyframe(1.0, 42.0)])
    assert interpolate(kf_track, -1.0) == pytest.approx(42.0)
    assert interpolate(kf_track, 1.0) == pytest.approx(42.0)
    assert interpolate(kf_track, 5.0) == pytest.approx(42.0)


def test_interpolate_empty_raises() -> None:
    with pytest.raises(ValueError, match="no keyframes"):
        interpolate(track("x", []), 0.0)


def test_interpolate_unknown_easing_raises() -> None:
    kf_track = _sample_track(easing_left="nope")
    with pytest.raises(ValueError, match="unknown easing"):
        interpolate(kf_track, 2.0)


def test_track_sorts_by_time() -> None:
    kf_track = track("opacity", [Keyframe(2.0, 1.0), Keyframe(0.0, 0.0), Keyframe(1.0, 0.5)])
    assert [k.t for k in kf_track.keyframes] == [0.0, 1.0, 2.0]
    assert kf_track.property_name == "opacity"


def test_track_rejects_duplicate_times() -> None:
    with pytest.raises(ValueError, match=r"duplicate keyframe time 1\.0"):
        track("x", [Keyframe(1.0, 0.0), Keyframe(1.0, 1.0)])


def test_animate_frame_count_and_values() -> None:
    kf_track = _sample_track()
    frames = animate(kf_track, 2.0, fps=30)
    assert len(frames) == 60
    assert [f for f, _ in frames] == list(range(60))
    for frame, value in frames:
        assert value == pytest.approx(interpolate(kf_track, frame / 30))


def test_animate_custom_fps() -> None:
    frames = animate(_sample_track(), 1.0, fps=10)
    assert len(frames) == 10
    assert frames[-1][0] == 9


def test_animate_zero_duration() -> None:
    assert animate(_sample_track(), 0.0) == []


def test_animate_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError, match="fps"):
        animate(_sample_track(), 1.0, fps=0)
    with pytest.raises(ValueError, match="duration_s"):
        animate(_sample_track(), -1.0)


def test_validate_ok() -> None:
    assert validate(_sample_track()) == []


def test_validate_empty_track() -> None:
    errors = validate(track("x", []))
    assert len(errors) == 1
    assert "no keyframes" in errors[0]


def test_validate_unordered_times() -> None:
    kf_track = KeyframeTrack(keyframes=[Keyframe(1.0, 0.0), Keyframe(0.5, 1.0)], property_name="x")
    errors = validate(kf_track)
    assert any("is before" in error for error in errors)


def test_validate_duplicate_times() -> None:
    kf_track = KeyframeTrack(keyframes=[Keyframe(1.0, 0.0), Keyframe(1.0, 1.0)], property_name="x")
    errors = validate(kf_track)
    assert any("duplicate time" in error for error in errors)


def test_validate_unknown_easing() -> None:
    kf_track = track("x", [Keyframe(0.0, 0.0, "bogus"), Keyframe(1.0, 1.0)])
    errors = validate(kf_track)
    assert len(errors) == 1
    assert "unknown easing 'bogus'" in errors[0]


def test_to_dict() -> None:
    kf_track = track("scale", [Keyframe(1.0, 2.0, "ease_in"), Keyframe(0.0, 1.0)])
    assert to_dict(kf_track) == {
        "property_name": "scale",
        "keyframes": [
            {"t": 0.0, "value": 1.0, "easing": "linear"},
            {"t": 1.0, "value": 2.0, "easing": "ease_in"},
        ],
    }


def test_easings_registry_has_parameterised_defaults() -> None:
    assert EASINGS["spring"] is not None
    assert EASINGS["cubic_bezier"] is not None


def test_cubic_bezier_endpoints() -> None:
    curve = cubic_bezier(0.25, 0.1, 0.25, 1.0)
    assert curve(0.0) == 0.0
    assert curve(1.0) == 1.0


def test_cubic_bezier_identity() -> None:
    # Equal x and y control values make the curve the identity: a strong check
    # of the numerical u -> t inversion.
    curve = cubic_bezier(0.5, 0.5, 0.5, 0.5)
    for i in range(11):
        u = i / 10
        assert curve(u) == pytest.approx(u, abs=1e-9)


def test_cubic_bezier_monotone() -> None:
    curves = [
        cubic_bezier(0.25, 0.1, 0.25, 1.0),
        cubic_bezier(0.0, 0.0, 1.0, 1.0),
        cubic_bezier(0.42, 0.0, 0.58, 1.0),
    ]
    for curve in curves:
        values = [curve(i / 100) for i in range(101)]
        assert all(right >= left for left, right in pairwise(values))


@pytest.mark.parametrize(("x1", "x2"), [(-0.1, 0.5), (0.5, 1.1)])
def test_cubic_bezier_rejects_x_outside_unit_interval(x1: float, x2: float) -> None:
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        cubic_bezier(x1, 0.0, x2, 1.0)


def test_cubic_bezier_y_unrestricted() -> None:
    curve = cubic_bezier(0.3, -2.0, 0.7, 3.0)
    assert curve(0.0) == 0.0
    assert curve(1.0) == 1.0
    assert math.isfinite(curve(0.5))


def test_cubic_bezier_solver_falls_back_to_bisection() -> None:
    # x1 = x2 = 0 makes x(t) = t^3: the slope vanishes near 0, so Newton bails out.
    flat = cubic_bezier(0.0, 0.0, 0.0, 0.0)
    assert flat(1e-8) == pytest.approx(1e-8, abs=1e-12)
    # x1 = x2 = 1 pushes a Newton step outside [0, 1], which also falls back.
    steep = cubic_bezier(1.0, 1.0, 1.0, 1.0)
    assert steep(0.9) == pytest.approx(0.9, abs=1e-9)
    # x1 = 1, x2 = 0 puts a vanishing slope exactly at the inflection point.
    symmetric = cubic_bezier(1.0, 1.0, 0.0, 0.0)
    assert symmetric(0.5) == pytest.approx(0.5)
    # Newton runs out of its eight iterations here, so bisection finishes the job.
    slow = cubic_bezier(0.0, 0.0, 0.2, 0.2)
    assert slow(0.01) == pytest.approx(0.01, abs=1e-9)


def test_spring_endpoints() -> None:
    curve = spring()
    assert curve(0.0) == 0.0
    assert curve(1.0) == 1.0


def test_spring_settles_near_one_by_the_end() -> None:
    for curve in (spring(stiffness=100.0, damping=10.0), spring(stiffness=300.0, damping=26.0)):
        assert curve(0.99) == pytest.approx(1.0, abs=0.01)


def test_spring_overshoots_when_underdamped() -> None:
    curve = spring(stiffness=220.0, damping=12.0)
    assert max(curve(i / 100) for i in range(101)) > 1.0


def test_spring_tail_within_settle_threshold() -> None:
    # The unit interval spans settle_time, so just before 1 the curve is
    # inside the 0.1% settle band (plus the envelope's tiny drift).
    for curve in (spring(), spring(stiffness=100.0, damping=10.0)):
        assert curve(0.999) == pytest.approx(1.0, abs=0.002)


def test_settle_time_positive_and_finite() -> None:
    assert settle_time() > 0.0
    assert math.isfinite(settle_time())


def test_settle_time_shorter_with_more_damping() -> None:
    assert settle_time(damping=20.0) < settle_time(damping=10.0)


def test_settle_time_shorter_with_more_stiffness() -> None:
    assert settle_time(stiffness=300.0) < settle_time(stiffness=100.0)


def test_settle_time_undamped_is_infinite() -> None:
    assert settle_time(damping=0.0) == math.inf


def test_spring_undamped_uses_first_arrival() -> None:
    # An undamped spring never settles, so the unit interval spans the quarter
    # period where it first reaches the target: cos(pi/2) = 0.
    curve = spring(damping=0.0)
    assert curve(0.0) == 0.0
    assert curve(0.5) == pytest.approx(1.0 - math.sqrt(0.5))
    assert curve(1.0) == 1.0


def test_spring_critically_and_overdamped() -> None:
    critical = 2.0 * math.sqrt(170.0)
    for damping in (critical, 40.0):
        curve = spring(damping=damping)
        assert curve(0.0) == 0.0
        assert curve(1.0) == 1.0
        assert 0.0 < curve(0.5) < 1.0
        assert math.isfinite(settle_time(damping=damping))


def test_spring_validation() -> None:
    with pytest.raises(ValueError, match="mass"):
        spring(mass=0.0)
    with pytest.raises(ValueError, match="mass"):
        spring(mass=-1.0)
    with pytest.raises(ValueError, match="stiffness"):
        spring(stiffness=0.0)
    with pytest.raises(ValueError, match="stiffness"):
        settle_time(stiffness=-5.0)
    with pytest.raises(ValueError, match="damping"):
        spring(damping=-0.5)
    with pytest.raises(ValueError, match="damping"):
        settle_time(damping=-0.5)


def test_interpolate_with_spring_and_cubic_bezier() -> None:
    kf_track = track(
        "x",
        [
            Keyframe(0.0, 0.0, "cubic_bezier"),
            Keyframe(1.0, 10.0, "spring"),
            Keyframe(2.0, 20.0),
        ],
    )
    assert validate(kf_track) == []
    assert interpolate(kf_track, 0.5) == pytest.approx(10.0 * EASINGS["cubic_bezier"](0.5))
    assert interpolate(kf_track, 1.5) == pytest.approx(10.0 + 10.0 * EASINGS["spring"](0.5))
