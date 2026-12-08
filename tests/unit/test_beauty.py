"""Beauty / skin-smoothing filter planner."""

from __future__ import annotations

from typing import cast

import pytest

from vicp.core.beauty import BeautyPlan, ffmpeg_filter, plan, to_dict, validate


def test_plan_defaults() -> None:
    assert plan() == BeautyPlan(smoothing=0.4, sharpen=0.2, brightness=0.0, warmth=0.0)


def test_plan_coerces_to_float() -> None:
    p = plan(smoothing=1, sharpen=0, brightness=-1, warmth=1)
    assert p.smoothing == 1.0 and isinstance(p.smoothing, float)
    assert p.brightness == -1.0 and isinstance(p.brightness, float)


@pytest.mark.parametrize(
    ("kwargs", "name"),
    [
        ({"smoothing": -0.1}, "smoothing"),
        ({"smoothing": 1.1}, "smoothing"),
        ({"sharpen": 2.0}, "sharpen"),
        ({"brightness": -1.5}, "brightness"),
        ({"warmth": 1.5}, "warmth"),
    ],
)
def test_plan_rejects_out_of_range(kwargs: dict[str, float], name: str) -> None:
    with pytest.raises(ValueError, match=name):
        plan(**kwargs)


def test_validate_accepts_range_limits() -> None:
    assert validate(BeautyPlan(smoothing=0.0, sharpen=1.0, brightness=-1.0, warmth=1.0)) == []


def test_validate_reports_every_problem() -> None:
    errors = validate(BeautyPlan(smoothing=-1.0, sharpen=2.0, brightness=-3.0, warmth=3.0))
    assert len(errors) == 4
    for name in ("smoothing", "sharpen", "brightness", "warmth"):
        assert any(name in error for error in errors)


def test_validate_rejects_non_numbers() -> None:
    assert validate(BeautyPlan(smoothing=True))[0].startswith("smoothing must be a number")
    assert validate(BeautyPlan(warmth=cast(float, "warm")))[0].startswith("warmth must be a number")
    assert validate(BeautyPlan(brightness=float("nan")))[0].startswith("brightness must be finite")


def test_filter_combines_all_passes() -> None:
    f = ffmpeg_filter(plan(smoothing=0.5, sharpen=0.4, brightness=0.1, warmth=0.2))
    assert f.startswith("smartblur=luma_radius=3.000:luma_strength=0.500:luma_threshold=0.0")
    assert ",unsharp=5:5:0.400:5:5:0.0" in f
    assert f.endswith(",eq=brightness=0.100:saturation=1.200")


def test_filter_neutral_when_everything_is_zero() -> None:
    assert ffmpeg_filter(plan(smoothing=0, sharpen=0, brightness=0, warmth=0)) == "null"


def test_filter_skips_zero_passes() -> None:
    assert ffmpeg_filter(plan(smoothing=0, sharpen=0, brightness=0, warmth=-0.5)) == (
        "eq=brightness=0.000:saturation=0.500"
    )
    assert ffmpeg_filter(plan(smoothing=1, sharpen=0)) == (
        "smartblur=luma_radius=5.000:luma_strength=1.000:luma_threshold=0.0"
    )


def test_to_dict() -> None:
    assert to_dict(plan(smoothing=0.3, sharpen=0.1, brightness=0.2, warmth=-0.4)) == {
        "smoothing": 0.3,
        "sharpen": 0.1,
        "brightness": 0.2,
        "warmth": -0.4,
    }
