"""Beauty / skin-smoothing filter planner."""

from __future__ import annotations

from typing import cast

import pytest

from vicp.core.beauty import (
    BeautyPlan,
    FaceLandmarks,
    ffmpeg_filter,
    ffmpeg_filter_regions,
    plan,
    plan_from_landmarks,
    skin_mask_regions,
    to_dict,
    validate,
)


def landmarks(
    *,
    bbox: tuple[float, float, float, float] = (0.30, 0.20, 0.40, 0.50),
    left_eye: tuple[float, float] = (0.42, 0.35),
    right_eye: tuple[float, float] = (0.58, 0.35),
    mouth_center: tuple[float, float] = (0.50, 0.50),
    chin: tuple[float, float] = (0.50, 0.68),
) -> FaceLandmarks:
    return FaceLandmarks(
        left_eye=left_eye,
        right_eye=right_eye,
        mouth_center=mouth_center,
        chin=chin,
        bbox=bbox,
    )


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


def test_default_plan_unchanged() -> None:
    p = plan()
    assert (p.smoothing, p.sharpen, p.brightness, p.warmth) == (0.4, 0.2, 0.0, 0.0)
    assert ffmpeg_filter(p) == (
        "smartblur=luma_radius=2.600:luma_strength=0.400:luma_threshold=0.0,unsharp=5:5:0.200:5:5:0.0"
    )


def test_landmarks_validate_accepts_typical_face() -> None:
    assert landmarks().validate() == []


def test_landmarks_validate_reports_every_problem() -> None:
    lm = FaceLandmarks(
        left_eye=(1.5, 0.3),
        right_eye=(float("nan"), 0.3),
        mouth_center=cast(tuple[float, float], (0.5,)),
        chin=(0.5, -0.1),
        bbox=(0.8, 0.8, 0.5, 0.5),
    )
    errors = lm.validate()
    assert any(error.startswith("left_eye.x") for error in errors)
    assert any(error.startswith("right_eye.x") and "finite" in error for error in errors)
    assert any(error.startswith("mouth_center") and "pair" in error for error in errors)
    assert any(error.startswith("chin.y") for error in errors)
    assert any(error.startswith("bbox") and "fit inside" in error for error in errors)


@pytest.mark.parametrize(
    "bbox",
    [(0.2, 0.2, 0.0, 0.4), (0.2, 0.2, 0.4, -0.1), (0.2, 0.2, 0.4)],
)
def test_landmarks_validate_rejects_bad_bbox(bbox: tuple[float, ...]) -> None:
    lm = FaceLandmarks(
        left_eye=(0.4, 0.3),
        right_eye=(0.6, 0.3),
        mouth_center=(0.5, 0.5),
        chin=(0.5, 0.6),
        bbox=cast(tuple[float, float, float, float], bbox),
    )
    assert lm.validate() != []


def test_plan_from_landmarks_rejects_invalid_landmarks() -> None:
    lm = landmarks(left_eye=(2.0, 0.3))
    with pytest.raises(ValueError, match=r"left_eye\.x"):
        plan_from_landmarks(lm)


def test_plan_from_landmarks_smooths_more_and_sharpens_less_on_bigger_face() -> None:
    small = landmarks(bbox=(0.42, 0.38, 0.16, 0.20), left_eye=(0.47, 0.45), right_eye=(0.53, 0.45))
    big = landmarks(bbox=(0.10, 0.15, 0.80, 0.75), left_eye=(0.30, 0.40), right_eye=(0.70, 0.40))
    small_plan = plan_from_landmarks(small)
    big_plan = plan_from_landmarks(big)
    assert big_plan.smoothing > small_plan.smoothing
    assert big_plan.sharpen < small_plan.sharpen
    assert validate(big_plan) == []
    assert validate(small_plan) == []


def test_plan_from_landmarks_keeps_base_colour_and_envelope() -> None:
    base = BeautyPlan(smoothing=0.2, sharpen=0.6, brightness=0.3, warmth=-0.4)
    result = plan_from_landmarks(landmarks(), base=base)
    assert result.brightness == 0.3
    assert result.warmth == -0.4
    assert base.smoothing < result.smoothing <= 1.0
    assert 0.0 <= result.sharpen < base.sharpen


def test_plan_from_landmarks_cannot_exceed_envelope() -> None:
    result = plan_from_landmarks(landmarks(), base=BeautyPlan(smoothing=1.0, sharpen=0.0))
    assert result.smoothing == 1.0
    assert result.sharpen == 0.0


def test_skin_mask_regions_lie_inside_face_bbox() -> None:
    lm = landmarks()
    regions = skin_mask_regions(lm)
    bx, by, bw, bh = lm.bbox
    assert len(regions) == 4
    for x, y, w, h in regions:
        assert w > 0.0 and h > 0.0
        assert bx <= x < x + w <= bx + bw + 1e-12
        assert by <= y < y + h <= by + bh + 1e-12


def test_skin_mask_regions_grow_with_face() -> None:
    small = landmarks(bbox=(0.42, 0.38, 0.16, 0.20), left_eye=(0.47, 0.45), right_eye=(0.53, 0.45))
    big = landmarks(bbox=(0.10, 0.15, 0.80, 0.75), left_eye=(0.30, 0.40), right_eye=(0.70, 0.40))

    def total_area(lm: FaceLandmarks) -> float:
        return sum(w * h for _, _, w, h in skin_mask_regions(lm))

    assert total_area(big) > total_area(small)


def test_skin_mask_regions_rejects_invalid_landmarks() -> None:
    with pytest.raises(ValueError, match="bbox"):
        skin_mask_regions(landmarks(bbox=(0.9, 0.9, 0.5, 0.5)))


def test_filter_regions_composes_crop_blur_overlay_per_region() -> None:
    p = plan(smoothing=0.5, sharpen=0.3, brightness=0.1)
    regions = [(0.1, 0.1, 0.2, 0.2), (0.5, 0.4, 0.25, 0.3)]
    graph = ffmpeg_filter_regions(p, regions, 1080, 1920)
    assert graph.count("crop=") == 2
    assert graph.count("smartblur=") == 2
    assert graph.count("overlay=") == 2
    assert "[g]split=3[b0][r0][r1]" in graph
    assert "crop=216:384:108:192" in graph
    assert "crop=270:576:540:768" in graph
    assert graph.startswith("[0:v]unsharp=5:5:0.300:5:5:0.0,eq=brightness=0.100:saturation=1.000[g];")
    assert graph.endswith("[o0][s1]overlay=540:768[out]")


def test_filter_regions_without_regions_is_the_plain_chain() -> None:
    p = plan(smoothing=0.5, sharpen=0.2)
    assert ffmpeg_filter_regions(p, [], 640, 480) == f"[0:v]{ffmpeg_filter(p)}[out]"


def test_filter_regions_rejects_invalid_plan() -> None:
    with pytest.raises(ValueError, match="smoothing"):
        ffmpeg_filter_regions(BeautyPlan(smoothing=2.0), [(0.1, 0.1, 0.2, 0.2)], 100, 100)


@pytest.mark.parametrize(
    ("region", "match"),
    [
        ((0.9, 0.1, 0.2, 0.1), "region 0 leaves the frame"),
        ((-0.1, 0.1, 0.1, 0.1), "region 0 leaves the frame"),
        ((0.1, 0.9, 0.1, 0.2), "region 0 leaves the frame"),
        ((0.1, 0.1, 0.0, 0.1), "width and height must be positive"),
        ((0.1, 0.1, 0.1, float("nan")), "finite number"),
        ((0.0, 0.0, 0.001, 0.001), "smaller than one pixel"),
    ],
)
def test_filter_regions_rejects_invalid_regions(region: tuple[float, float, float, float], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        ffmpeg_filter_regions(plan(), [region], 100, 100)


def test_filter_regions_rejects_invalid_region_shape() -> None:
    with pytest.raises(ValueError, match="region 0 must be an"):
        ffmpeg_filter_regions(plan(), [cast(tuple[float, float, float, float], (0.1, 0.1, 0.1))], 100, 100)


@pytest.mark.parametrize(("frame_w", "frame_h", "match"), [(0, 100, "frame_w"), (100, -1, "frame_h")])
def test_filter_regions_rejects_invalid_frame(frame_w: int, frame_h: int, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        ffmpeg_filter_regions(plan(), [], frame_w, frame_h)
