"""Tests for the proxy media plan."""

from __future__ import annotations

import pytest

from vicp.core.proxy_media import PRESETS, ProxySpec, ffmpeg_args, plan, to_dict, validate


def test_presets_cover_the_standard_names() -> None:
    assert {"quarter", "half", "prores_proxy"} <= set(PRESETS)
    assert PRESETS["quarter"].height == 480
    assert PRESETS["half"].height == 720
    assert PRESETS["prores_proxy"].codec == "prores"
    assert PRESETS["prores_proxy"].width == 1280
    for spec in PRESETS.values():
        assert validate(spec) == []


def test_plan_scales_landscape_to_preset_height() -> None:
    spec = plan(1920, 1080)
    assert (spec.width, spec.height) == (1280, 720)
    assert spec.codec == "h264"


def test_plan_keeps_aspect_and_even_width_for_vertical() -> None:
    spec = plan(1080, 1920)
    assert spec.height == 720
    assert spec.width % 2 == 0
    assert abs(spec.width / spec.height - 1080 / 1920) < 0.01


def test_plan_rounds_odd_width_down_to_even() -> None:
    spec = plan(101, 1000)
    assert spec.width % 2 == 0
    assert spec.height == 720


def test_plan_falls_back_to_preset_when_source_is_smaller() -> None:
    assert plan(640, 360, "half") == PRESETS["half"]
    assert plan(320, 240, "quarter") == PRESETS["quarter"]


def test_plan_honours_explicit_preset() -> None:
    spec = plan(3840, 2160, "quarter")
    assert spec.height == 480
    assert spec.codec == "h264"


def test_plan_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="unknown proxy preset"):
        plan(1920, 1080, "eighth")
    with pytest.raises(ValueError, match="positive"):
        plan(0, 1080)


def test_ffmpeg_args_h264() -> None:
    args = ffmpeg_args(PRESETS["half"], "in.mp4", "out.mp4")
    assert args[0] == "ffmpeg"
    assert args[args.index("-i") + 1] == "in.mp4"
    assert "scale=1280:720:flags=lanczos" in args
    assert args[args.index("-c:v") + 1] == "libx264"
    assert args[args.index("-crf") + 1] == str(PRESETS["half"].crf)
    assert args[-1] == "out.mp4"


def test_ffmpeg_args_prores_uses_profile_not_crf() -> None:
    args = ffmpeg_args(PRESETS["prores_proxy"], "in.mov", "out.mov")
    assert args[args.index("-c:v") + 1] == "prores_ks"
    assert "-profile:v" in args
    assert "-crf" not in args
    assert args[-1] == "out.mov"


def test_validate_reports_every_problem() -> None:
    errors = validate(ProxySpec(width=0, height=-2, codec="mpeg4", crf=64, preset="fast"))
    assert len(errors) == 4
    assert any("width" in e for e in errors)
    assert any("height" in e for e in errors)
    assert any("codec" in e for e in errors)
    assert any("crf" in e for e in errors)


def test_validate_accepts_crf_bounds() -> None:
    assert validate(ProxySpec(width=16, height=16, codec="hevc", crf=0, preset="fast")) == []
    assert validate(ProxySpec(width=16, height=16, codec="hevc", crf=63, preset="fast")) == []
    assert validate(ProxySpec(width=16, height=16, codec="hevc", crf=-1, preset="fast")) != []


def test_to_dict_round_trips() -> None:
    spec = ProxySpec(width=1280, height=720, codec="h264", crf=26, preset="veryfast")
    assert to_dict(spec) == {"width": 1280, "height": 720, "codec": "h264", "crf": 26, "preset": "veryfast"}
