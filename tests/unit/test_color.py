"""Tests for the sRGB color value and its keyframe animation."""

from __future__ import annotations

import math

import numpy as np
import pytest
from PIL import Image

from vicp.core.color import Color, animated
from vicp.core.color_scopes import ColorWheel, apply_wheels, wheel_to_rgb_offset
from vicp.core.keyframes import Keyframe, track


def test_hex_round_trip() -> None:
    for value in ("#000000", "#ffffff", "#ff8000", "#123456", "#abcdef"):
        color = Color.from_hex(value)
        assert color.a == 1.0
        assert color.to_hex() == value


def test_hex_with_alpha_round_trip() -> None:
    color = Color.from_hex("#ff800080")
    assert color.a == pytest.approx(128 / 255)
    assert color.to_hex(include_alpha=True) == "#ff800080"
    assert color.to_hex() == "#ff8000"


@pytest.mark.parametrize("value", ["", "ff8000", "#fff", "#ff80", "#gggggg", "#ff8000000"])
def test_from_hex_invalid(value: str) -> None:
    with pytest.raises(ValueError, match="#rrggbb"):
        Color.from_hex(value)


def test_rgb8_conversions() -> None:
    assert Color.from_rgb8(255, 128, 0).to_rgb8() == (255, 128, 0)
    assert Color.from_rgb8(0, 0, 0) == Color.black()
    assert Color.from_rgb8(255, 255, 255) == Color.white()
    assert Color.white().to_rgb8() == (255, 255, 255)


@pytest.mark.parametrize("channels", [(-1, 0, 0), (0, 256, 0), (0, 0, 300)])
def test_from_rgb8_invalid(channels: tuple[int, int, int]) -> None:
    with pytest.raises(ValueError, match=r"\[0, 255\]"):
        Color.from_rgb8(*channels)


def test_to_linear_known_values() -> None:
    assert Color(0.5, 0.5, 0.5).to_linear()[0] == pytest.approx(0.21404114048223255)
    # Below the sRGB cutoff the transfer is the plain 1/12.92 segment.
    assert Color(0.02, 0.02, 0.02).to_linear()[0] == pytest.approx(0.02 / 12.92)


def test_linear_round_trip() -> None:
    for color in (Color.black(), Color.white(), Color.from_hex("#3366cc"), Color(0.1, 0.5, 0.9)):
        decoded = color.to_linear()
        encoded = Color.from_linear(*decoded)
        assert encoded.r == pytest.approx(color.r, rel=1e-12, abs=1e-15)
        assert encoded.g == pytest.approx(color.g, rel=1e-12, abs=1e-15)
        assert encoded.b == pytest.approx(color.b, rel=1e-12, abs=1e-15)
        assert encoded.a == 1.0


def test_from_linear_white() -> None:
    white = Color.from_linear(1.0, 1.0, 1.0)
    assert white.r == pytest.approx(1.0)
    assert white.g == pytest.approx(1.0)
    assert white.b == pytest.approx(1.0)


def test_from_linear_invalid() -> None:
    with pytest.raises(ValueError):
        Color.from_linear(2.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        Color.from_linear(-0.5, 0.0, 0.0)


def test_css_strings() -> None:
    assert Color(1.0, 0.0, 0.0).to_css() == "rgb(255, 0, 0)"
    assert Color(0.0, 0.0, 0.0, 0.5).to_css() == "rgba(0, 0, 0, 0.5)"
    assert Color.transparent().to_css() == "rgba(0, 0, 0, 0)"


def test_presets() -> None:
    assert Color.black() == Color(0.0, 0.0, 0.0, 1.0)
    assert Color.white() == Color(1.0, 1.0, 1.0, 1.0)
    assert Color.transparent() == Color(0.0, 0.0, 0.0, 0.0)


def test_lerp_endpoints() -> None:
    red, blue = Color(1.0, 0.0, 0.0), Color(0.0, 0.0, 1.0)
    assert red.lerp(blue, 0.0).to_linear() == pytest.approx((1.0, 0.0, 0.0))
    assert red.lerp(blue, 1.0).to_linear() == pytest.approx((0.0, 0.0, 1.0))


def test_lerp_midpoint_in_linear_space() -> None:
    red, blue = Color(1.0, 0.0, 0.0), Color(0.0, 0.0, 1.0)
    mid = red.lerp(blue, 0.5)
    expected = Color.from_linear(0.5, 0.0, 0.5)
    assert mid.r == pytest.approx(expected.r)
    assert mid.g == pytest.approx(0.0)
    assert mid.b == pytest.approx(expected.b)
    # A plain sRGB midpoint would be 0.5; blending in linear light is brighter.
    assert mid.r > 0.5


def test_lerp_alpha_and_clamping() -> None:
    clear_red = Color(1.0, 0.0, 0.0, 0.0)
    solid_blue = Color(0.0, 0.0, 1.0, 1.0)
    assert clear_red.lerp(solid_blue, 0.5).a == pytest.approx(0.5)
    assert clear_red.lerp(solid_blue, -1.0).to_linear() == pytest.approx(clear_red.to_linear())
    assert clear_red.lerp(solid_blue, 2.0).to_linear() == pytest.approx(solid_blue.to_linear())


def test_lerp_rejects_non_finite_t() -> None:
    with pytest.raises(ValueError, match="finite"):
        Color.black().lerp(Color.white(), math.nan)


def test_mix_delegates_to_lerp() -> None:
    red, blue = Color(1.0, 0.0, 0.0), Color(0.0, 0.0, 1.0)
    assert Color.mix(red, blue, 0.25) == red.lerp(blue, 0.25)


def test_with_alpha() -> None:
    color = Color.from_hex("#3366cc")
    faded = color.with_alpha(0.25)
    assert faded.a == 0.25
    assert (faded.r, faded.g, faded.b) == (color.r, color.g, color.b)
    with pytest.raises(ValueError):
        color.with_alpha(1.5)


@pytest.mark.parametrize(
    "channels",
    [(1.5, 0.0, 0.0), (0.0, -0.1, 0.0), (0.0, 0.0, 2.0), (0.0, 0.0, 0.0, -0.5), (0.0, 0.0, 0.0, 1.5)],
)
def test_color_range_validation(channels: tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        Color(*channels)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_color_rejects_non_finite(bad: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        Color(bad, 0.0, 0.0)
    with pytest.raises(ValueError, match="finite"):
        Color(0.0, 0.0, 0.0, bad)


def test_animated_maps_keyframe_values_to_palette() -> None:
    palette = [Color(1.0, 0.0, 0.0), Color(0.0, 1.0, 0.0), Color(0.0, 0.0, 1.0)]
    kf_track = track("color", [Keyframe(0.0, 0.0), Keyframe(1.0, 2.0), Keyframe(2.0, 1.0)])
    assert animated(palette, kf_track) == [palette[0], palette[2], palette[1]]


def test_animated_rounds_and_clamps() -> None:
    palette = [Color(1.0, 0.0, 0.0), Color(0.0, 1.0, 0.0)]
    kf_track = track("color", [Keyframe(0.0, -3.0), Keyframe(1.0, 0.49), Keyframe(2.0, 7.0)])
    assert animated(palette, kf_track) == [palette[0], palette[0], palette[1]]


def test_animated_empty_track() -> None:
    assert animated([Color.black()], track("color", [])) == []


def test_animated_requires_colors() -> None:
    with pytest.raises(ValueError, match="at least one color"):
        animated([], track("color", [Keyframe(0.0, 0.0)]))


def test_animated_rejects_non_finite_value() -> None:
    with pytest.raises(ValueError, match="finite"):
        animated([Color.black()], track("color", [Keyframe(0.0, math.nan)]))


# ---------------------------------------------------------------------------
# Colour wheels: ColorWheel, wheel_to_rgb_offset and the 3-wheel grade.
# ---------------------------------------------------------------------------


def test_neutral_wheel_has_no_offset() -> None:
    assert wheel_to_rgb_offset(ColorWheel()) == (0.0, 0.0, 0.0)
    assert wheel_to_rgb_offset(ColorWheel(hue=123.0, saturation=0.0)) == (0.0, 0.0, 0.0)


@pytest.mark.parametrize("hue", [0.0, 60.0, 120.0, 180.0, 240.0, 300.0, 359.0, 360.0])
def test_wheel_tint_is_zero_sum_and_bounded(hue: float) -> None:
    offset = wheel_to_rgb_offset(ColorWheel(hue=hue, saturation=1.0))
    assert sum(offset) == pytest.approx(0.0, abs=1e-9)
    assert max(offset) <= 2 / 3 + 1e-9
    assert min(offset) >= -2 / 3 - 1e-9


def test_primary_hue_offsets() -> None:
    red = wheel_to_rgb_offset(ColorWheel(hue=0.0, saturation=1.0))
    assert red == pytest.approx((2 / 3, -1 / 3, -1 / 3))
    assert wheel_to_rgb_offset(ColorWheel(hue=120.0, saturation=1.0)) == pytest.approx((-1 / 3, 2 / 3, -1 / 3))
    assert wheel_to_rgb_offset(ColorWheel(hue=240.0, saturation=1.0)) == pytest.approx((-1 / 3, -1 / 3, 2 / 3))
    # 360 is the same wheel as 0.
    assert wheel_to_rgb_offset(ColorWheel(hue=360.0, saturation=1.0)) == pytest.approx(red)


def test_saturation_scales_the_tint_and_lift_shifts_all_channels() -> None:
    assert wheel_to_rgb_offset(ColorWheel(hue=0.0, saturation=0.5)) == pytest.approx((1 / 3, -1 / 6, -1 / 6))
    assert wheel_to_rgb_offset(ColorWheel(hue=0.0, saturation=0.0, lift=0.25)) == pytest.approx((0.25, 0.25, 0.25))


@pytest.mark.parametrize(
    "values",
    [
        {"hue": -1.0},
        {"hue": 361.0},
        {"saturation": 1.5},
        {"saturation": -0.1},
        {"lift": 1.5},
        {"lift": -1.5},
    ],
)
def test_wheel_range_validation(values: dict[str, float]) -> None:
    with pytest.raises(ValueError, match=r"\["):
        ColorWheel(**values)


@pytest.mark.parametrize("values", [{"hue": math.nan}, {"saturation": math.inf}, {"lift": -math.inf}])
def test_wheel_rejects_non_finite(values: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="finite"):
        ColorWheel(**values)


def test_apply_wheels_neutral_is_identity() -> None:
    pixels = np.random.default_rng(7).integers(0, 256, size=(8, 6, 4), dtype=np.uint8)
    image = Image.fromarray(pixels)
    graded = apply_wheels(image, ColorWheel(), ColorWheel(), ColorWheel())
    assert graded.mode == "RGBA"
    assert graded.size == image.size
    assert np.array_equal(np.asarray(graded), pixels)


def test_apply_wheels_preserves_size_and_alpha() -> None:
    image = Image.new("RGBA", (5, 3), (10, 20, 30, 77))
    wheels = (ColorWheel(hue=0.0, saturation=1.0), ColorWheel(lift=0.2), ColorWheel(hue=200.0, saturation=0.5))
    graded = apply_wheels(image, *wheels)
    assert graded.mode == "RGBA"
    assert graded.size == (5, 3)
    assert np.asarray(graded)[..., 3].tolist() == [[77] * 5] * 3
    assert graded.getpixel((0, 0))[:3] != (10, 20, 30)


def test_apply_wheels_rgb_in_rgb_out() -> None:
    graded = apply_wheels(Image.new("RGB", (2, 2), (40, 50, 60)), ColorWheel(), ColorWheel(), ColorWheel())
    assert graded.mode == "RGB"
    assert graded.size == (2, 2)


def test_lift_wheel_shifts_shadows_more_than_highlights() -> None:
    wheel = ColorWheel(hue=0.0, saturation=1.0)
    dark = np.asarray(apply_wheels(Image.new("RGB", (1, 1), (0, 0, 0)), wheel, ColorWheel(), ColorWheel()))[0, 0]
    white = np.asarray(apply_wheels(Image.new("RGB", (1, 1), (255, 255, 255)), wheel, ColorWheel(), ColorWheel()))[0, 0]
    assert int(dark[0]) > 100  # red is added to black
    assert int(dark[1]) == 0
    assert int(dark[2]) == 0
    assert tuple(int(v) for v in white) == (255, 255, 255)  # white does not move


def test_gamma_wheel_brightens_its_hue_midtones() -> None:
    mid = Image.new("RGB", (1, 1), (128, 128, 128))
    graded = np.asarray(apply_wheels(mid, ColorWheel(), ColorWheel(hue=120.0, saturation=1.0), ColorWheel()))[0, 0]
    assert int(graded[1]) > 128
    assert int(graded[0]) < 128
    assert int(graded[2]) < 128


def test_gain_wheel_scales_its_hue_highlights() -> None:
    light = Image.new("RGB", (1, 1), (200, 200, 200))
    graded = np.asarray(apply_wheels(light, ColorWheel(), ColorWheel(), ColorWheel(hue=240.0, saturation=1.0)))[0, 0]
    assert int(graded[2]) > 200
    assert int(graded[0]) < 200
