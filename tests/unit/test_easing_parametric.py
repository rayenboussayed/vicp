"""Parametric easings: cubic-bezier and damped-spring specs (fframes contract)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from vicp.core.media.compositor import interpolate
from vicp.core.media.easing import cubic_bezier_y, ease, spring_progress, spring_settle_time
from vicp.core.schemas import CubicBezierEase, Keyframe, Motion, SpringEase


def test_cubic_bezier_identity() -> None:
    for u in (0.1, 0.25, 0.5, 0.75, 0.9):
        assert cubic_bezier_y(0.0, 0.0, 1.0, 1.0, u) == pytest.approx(u, abs=1e-6)


def test_cubic_bezier_symmetric_midpoint_and_endpoints() -> None:
    spec = CubicBezierEase(x1=0.42, y1=0.0, x2=0.58, y2=1.0)
    assert ease(spec, 0.0) == 0.0
    assert ease(spec, 1.0) == 1.0
    assert ease(spec, 0.5) == pytest.approx(0.5, abs=1e-9)
    assert ease(spec, -1.0) == 0.0  # clamped below the domain
    assert ease(spec, 2.0) == 1.0  # clamped above the domain
    assert cubic_bezier_y(spec.x1, spec.y1, spec.x2, spec.y2, -0.5) == 0.0
    assert cubic_bezier_y(spec.x1, spec.y1, spec.x2, spec.y2, 1.5) == 1.0


def test_cubic_bezier_overshoot_and_solver_fallbacks() -> None:
    spec = CubicBezierEase(x1=0.34, y1=1.56, x2=0.64, y2=1.0)
    assert max(ease(spec, i / 100) for i in range(101)) > 1.0
    # x1 == x2 == 0 forces Newton steps outside the bracket (bisection fallback)
    # and, for tiny u, a near-zero derivative (midpoint fallback).
    t = 0.5 ** (1 / 3)  # x(t) = t**3 when x1 == x2 == 0, so t solves x(t) = 0.5
    assert cubic_bezier_y(0.0, 0.0, 0.0, 1.0, 0.5) == pytest.approx(3 * (1 - t) * t * t + t**3, abs=1e-6)
    assert cubic_bezier_y(0.0, 0.0, 0.0, 1.0, 1e-6) == pytest.approx(0.0, abs=1e-3)


def test_spring_underdamped_overshoots_and_settles() -> None:
    # mass 1, stiffness 100, damping 2 -> zeta 0.1 (lightly damped)
    assert spring_progress(0.0, 1.0, 100.0, 2.0) == 0.0
    assert max(spring_progress(i / 100, 1.0, 100.0, 2.0) for i in range(101)) > 1.0
    settle = spring_settle_time(1.0, 100.0, 2.0)
    assert settle > 0
    assert abs(spring_progress(settle, 1.0, 100.0, 2.0) - 1.0) <= 1.1e-3


def test_spring_critically_damped_never_overshoots() -> None:
    # damping == 2*sqrt(mass*stiffness) == 20 exactly -> zeta == 1
    samples = [spring_progress(i / 100, 1.0, 100.0, 20.0) for i in range(201)]
    assert max(samples) <= 1.0 + 1e-12
    assert samples == sorted(samples)
    settle = spring_settle_time(1.0, 100.0, 20.0)
    assert abs(spring_progress(settle, 1.0, 100.0, 20.0) - 1.0) <= 1.1e-3


def test_spring_overdamped_never_overshoots() -> None:
    samples = [spring_progress(i / 50, 1.0, 100.0, 40.0) for i in range(101)]
    assert max(samples) <= 1.0 + 1e-12
    settle = spring_settle_time(1.0, 100.0, 40.0)
    assert abs(spring_progress(settle, 1.0, 100.0, 40.0) - 1.0) <= 1.1e-3


def test_spring_settle_time_near_critical_is_continuous() -> None:
    # zeta 0.999 (damping 19.98 at mass 1 / stiffness 100) uses the critical
    # band bound: settle time matches the zeta=1 value instead of jumping ~45%.
    critical = spring_settle_time(1.0, 100.0, 20.0)
    near = spring_settle_time(1.0, 100.0, 19.98)
    assert near == pytest.approx(critical, rel=0.01)
    assert abs(spring_progress(near, 1.0, 100.0, 19.98) - 1.0) <= 2e-3


def test_spring_settle_rejects_bad_eps() -> None:
    with pytest.raises(ValueError, match="eps must be in"):
        spring_settle_time(1.0, 100.0, 10.0, eps=0.0)
    with pytest.raises(ValueError, match="eps must be in"):
        spring_settle_time(1.0, 100.0, 10.0, eps=1.5)


def test_spring_rejects_non_positive_parameters() -> None:
    with pytest.raises(ValueError, match="must all be > 0"):
        spring_progress(0.1, 0.0, 100.0, 10.0)
    with pytest.raises(ValueError, match="must all be > 0"):
        spring_settle_time(1.0, 100.0, 0.0)


def test_spring_ease_spec_settles_exactly_at_segment_end() -> None:
    spec = SpringEase(mass=1.0, stiffness=100.0, damping=10.0)
    assert ease(spec, 0.0) == 0.0
    assert ease(spec, 1.0) == 1.0
    settle = spring_settle_time(1.0, 100.0, 10.0)
    assert ease(spec, 0.5) == pytest.approx(spring_progress(0.5 * settle, 1.0, 100.0, 10.0))


def test_spring_ease_spec_with_explicit_duration() -> None:
    spec = SpringEase(mass=1.0, stiffness=100.0, damping=10.0, duration_s=0.5)
    assert ease(spec, 0.5) == pytest.approx(spring_progress(0.25, 1.0, 100.0, 10.0))


def test_named_ease_still_works() -> None:
    assert ease("linear", 0.25) == 0.25
    assert ease("inOutCubic", 0.5) == 0.5


def test_schema_parses_parametric_ease_specs() -> None:
    bezier = Keyframe(f=10, x=0.5, ease={"x1": 0.42, "y1": 0.0, "x2": 0.58, "y2": 1.0})
    assert isinstance(bezier.ease, CubicBezierEase)
    spring = Motion(type="pop", ease={"mass": 1.0, "stiffness": 100.0, "damping": 10.0})
    assert isinstance(spring.ease, SpringEase)
    assert Keyframe(f=0).ease == "inOutCubic"  # default unchanged


def test_schema_rejects_out_of_range_bezier_x() -> None:
    with pytest.raises(ValidationError):
        Keyframe(f=10, x=0.5, ease={"x1": 1.5, "y1": 0.0, "x2": 0.58, "y2": 1.0})


def test_interpolate_with_parametric_specs() -> None:
    identity = CubicBezierEase(x1=0.0, y1=0.0, x2=1.0, y2=1.0)
    points = [(0, 0.0, "linear"), (10, 100.0, identity)]
    assert interpolate(points, 5) == pytest.approx(50.0, abs=1e-4)
    spring = SpringEase(mass=1.0, stiffness=100.0, damping=10.0)
    spring_points = [(0, 0.0, "linear"), (10, 100.0, spring)]
    assert interpolate(spring_points, 10) == 100.0
    assert interpolate(spring_points, 99) == 100.0  # held after the last point
