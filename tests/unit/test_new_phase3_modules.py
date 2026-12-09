"""Tests for Phase 3 feature modules."""

from __future__ import annotations

import itertools
import json
import tempfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from vicp.core.atlas_gateway import Gateway, Route, atlas_gateway, cheapest, find_route, routes_for, validate_gateway
from vicp.core.audio_enhance import enhance
from vicp.core.audio_mixer import MixPlan, Track, atempo_chain
from vicp.core.budget_modes import BudgetDecision, BudgetMode, decide, is_over_budget, mode_from_str
from vicp.core.caption_styles import STYLES, CaptionStyle, get_style, list_styles, resolve_size, to_ass_header
from vicp.core.chapters import Chapter, build_chapters, format_timestamp, validate_chapters, youtube_timestamps
from vicp.core.color_grade import apply_lut
from vicp.core.compatible_playbooks import PLAYBOOKS, Playbook, compatible, get_playbook, validate_playbook
from vicp.core.compatible_playbooks import to_dict as playbook_to_dict
from vicp.core.cost_log import CostEntry, CostLog
from vicp.core.cost_tracker import CostTracker, ToolStatus
from vicp.core.creative_gates import CreativeGate, answer, hold, is_waiting, pending_gates, to_dict
from vicp.core.decision_log import Decision, DecisionLog
from vicp.core.delivery_promise import classify_promise, validate_promise
from vicp.core.enhance import available_tools, remove_background, restore_face, upscale
from vicp.core.face_enhance import (
    FaceEnhancePlan,
    ffmpeg_filter,
)
from vicp.core.face_enhance import (
    plan as plan_face,
)
from vicp.core.face_enhance import (
    to_dict as to_dict_face,
)
from vicp.core.face_enhance import (
    validate as validate_face,
)
from vicp.core.face_tracking import Box as FaceBox
from vicp.core.frame_sampler import SamplePlan, clamp_positions, contact_sheet_grid, plan_samples
from vicp.core.layouts import LAYOUTS, Box, Layout, get_layout, list_layouts, to_pixels, validate_layout
from vicp.core.localize import (
    LOCALES,
    DubPlan,
    estimate_cost,
    plan_localization,
    rtl_locales,
    validate_locale,
)
from vicp.core.logo_anim import REVEALS, get_reveal, keyframes, list_reveals
from vicp.core.media_profiles import get_profile, list_profiles
from vicp.core.palettes import (
    PALETTES,
    Palette,
    blend,
    get_palette,
    list_palettes,
    to_css_vars,
    validate_hex,
)
from vicp.core.playback import ClipTransform
from vicp.core.publish_log import PublishEntry, PublishLog
from vicp.core.reframe import crop_path, face_centered_plan, plan_reframe
from vicp.core.screen_capture import (
    METHODS,
    CaptureMethod,
    list_methods,
    select_method,
    validate_method,
)
from vicp.core.screen_recorder import (
    ffmpeg_command,
    record,
    record_available,
)
from vicp.core.screen_recorder import (
    plan as plan_screen,
)
from vicp.core.screen_recorder import (
    to_dict as to_dict_screen,
)
from vicp.core.screen_recorder import (
    validate as validate_screen,
)
from vicp.core.selectors import FALLBACKS, FallbackChain, find_fallback, list_capabilities, register, select
from vicp.core.shot_list import Shot, parse_shot_list, to_markdown, total_duration
from vicp.core.shot_validator import ShotValidation, fix_shot, validate_shot, validate_shot_list
from vicp.core.silence_cutter import cut_plan
from vicp.core.source_media import planning_implications, probe
from vicp.core.thumbnails import candidate_frames, choose, plan_thumbnail
from vicp.core.tool_registry import ToolRegistry, ToolSpec
from vicp.core.typography import (
    ANIMATIONS,
    TextAnimation,
    get_animation,
    list_animations,
    stagger_offsets,
    word_times,
)
from vicp.core.volume import VolumePoint
from vicp.core.watermark import Watermark, ffmpeg_args, overlay_filter, validate


def test_delivery_promise_classify() -> None:
    p = classify_promise(has_source_media=True)
    assert p.promise_type.value == "source_led"
    p2 = classify_promise(data_heavy=True)
    assert p2.promise_type.value == "data_explainer"
    assert validate_promise(p, motion_ratio=0.5, has_source=True) == []


def test_delivery_promise_validate_fail() -> None:
    p = classify_promise(has_avatar=True)
    issues = validate_promise(p, motion_ratio=0.0, has_avatar=False)
    assert issues


def test_media_profiles() -> None:
    assert "tiktok" in list_profiles()
    prof = get_profile("tiktok")
    assert prof is not None
    assert prof.width == 1080
    args = prof.ffmpeg_output_args()
    assert "-c:v" in args


def test_profile_list() -> None:
    from vicp.core.profile_list import (
        PROFILES,
        Profile,
        ffmpeg_output_args,
        get_profile,
        list_profiles,
        validate_profile,
    )

    expected = {
        "youtube_1080p",
        "youtube_4k",
        "youtube_shorts",
        "instagram_reels",
        "instagram_feed",
        "tiktok",
        "linkedin",
        "cinematic_21_9",
    }
    assert len(PROFILES) >= 8
    assert set(expected) <= set(PROFILES)
    assert list_profiles() == sorted(PROFILES)
    assert set(list_profiles()) == set(expected)
    for name in expected:
        profile = PROFILES[name]
        assert isinstance(profile, Profile)
        assert profile.name == name
        assert validate_profile(profile) == []
    assert get_profile("tiktok") is PROFILES["tiktok"]
    assert get_profile("missing") is None
    args = ffmpeg_output_args(PROFILES["youtube_1080p"])
    assert isinstance(args, list)
    assert "-c:v" in args
    assert PROFILES["youtube_1080p"].codec in args
    bad = Profile("", 0, 0, 0, "", "", -1, -1.0, -1.0, "")
    errors = validate_profile(bad)
    assert errors
    assert any("name" in e for e in errors)
    assert any("width" in e for e in errors)
    assert any("codec" in e for e in errors)


def test_decision_log() -> None:
    with tempfile.TemporaryDirectory() as d:
        log = DecisionLog(Path(d) / "dec.json")
        log.append(Decision(stage="script", choice="A", alternatives=["B"], confidence=0.9))
        assert len(log.read()) == 1
        assert len(log.for_stage("script")) == 1
        assert log.for_stage("other") == []


def test_source_media_probe_missing() -> None:
    facts = probe("/nonexistent/file.mp4")
    assert facts["ok"] is False
    notes = planning_implications(facts)
    assert notes


def test_enhance_available() -> None:
    t = available_tools()
    assert {"realesrgan", "rembg", "codeformer", "gfpgan", "pillow"} <= set(t.keys())
    r = upscale("/x.mp4")
    assert "ok" in r
    r2 = remove_background("/x.png")
    assert "ok" in r2
    r3 = restore_face("/x.png")
    assert "ok" in r3


def test_matting_plan_mapping() -> None:
    from vicp.core.enhance import MattingQuality, plan_matting

    fast = plan_matting(MattingQuality.FAST)
    high = plan_matting(MattingQuality.HIGH)
    ultra = plan_matting(MattingQuality.ULTRA)
    assert fast["model"] == "u2netp"
    assert fast["refine_edges"] is False and fast["feather_px"] == 0
    assert high["model"] == "u2net"
    assert high["refine_edges"] is False and high["feather_px"] > 0
    assert ultra["model"] == "isnet"
    assert ultra["refine_edges"] is True
    assert len({fast["describe"], high["describe"], ultra["describe"]}) == 3
    assert plan_matting() == high
    # Each call returns a copy: callers cannot corrupt the mapping.
    high["model"] = "tampered"
    assert plan_matting(MattingQuality.HIGH)["model"] == "u2net"


def test_matting_plan_validates_quality() -> None:
    from vicp.core.enhance import plan_matting

    with pytest.raises(ValueError, match="matting quality"):
        plan_matting("amazing")
    with pytest.raises(ValueError, match="matting quality"):
        remove_background("/x.png", quality="amazing")


def test_remove_background_quality_modes_produce_rgba(tmp_path: Path, monkeypatch) -> None:
    from PIL import Image

    from vicp.core.enhance import MattingQuality, remove_background

    src = tmp_path / "src.png"
    Image.new("RGB", (24, 24), (255, 255, 255)).save(src)

    def fake_run_onnx(image, spec, cache_dir):
        mask = Image.new("L", image.size, 0)
        mask.paste(255, (6, 6, 18, 18))
        return mask

    monkeypatch.setattr("vicp.core.enhance.onnx_available", lambda: True)
    monkeypatch.setattr("vicp.core.enhance.run_onnx", fake_run_onnx)

    tools = set()
    for quality in MattingQuality:
        out = tmp_path / f"{quality.value}.png"
        result = remove_background(str(src), output=str(out), quality=quality)
        assert result["ok"] is True
        assert result["path"] == str(out)
        tools.add(result["tool"])
        with Image.open(out) as img:
            assert img.mode == "RGBA"
            assert img.size == (24, 24)
    assert tools == {"onnx-u2netp", "onnx-u2net", "onnx-isnet"}


def test_remove_background_alpha_refinement_changes_mask(tmp_path: Path, monkeypatch) -> None:
    from PIL import Image

    from vicp.core.enhance import MattingQuality, remove_background

    src = tmp_path / "src.png"
    Image.new("RGB", (32, 32), (255, 255, 255)).save(src)

    def fake_run_onnx(image, spec, cache_dir):
        mask = Image.new("L", image.size, 0)
        mask.paste(255, (8, 8, 24, 24))
        return mask

    monkeypatch.setattr("vicp.core.enhance.onnx_available", lambda: True)
    monkeypatch.setattr("vicp.core.enhance.run_onnx", fake_run_onnx)

    def soft_pixels(quality: MattingQuality) -> int:
        out = tmp_path / f"edge-{quality.value}.png"
        assert remove_background(str(src), output=str(out), quality=quality)["ok"] is True
        with Image.open(out) as img:
            return sum(1 for value in img.getchannel("A").getdata() if 0 < value < 255)

    fast = soft_pixels(MattingQuality.FAST)
    high = soft_pixels(MattingQuality.HIGH)
    ultra = soft_pixels(MattingQuality.ULTRA)
    assert fast == 0  # a hard mask, no feather
    assert high > fast  # the light feather creates a soft ramp
    assert ultra > fast  # refinement keeps a soft edge


def test_remove_background_falls_back_when_model_missing(tmp_path: Path, monkeypatch) -> None:
    from PIL import Image

    from vicp.core.enhance import remove_background

    src = tmp_path / "src.png"
    Image.new("RGB", (8, 8), (255, 255, 255)).save(src)
    tried: list[str] = []

    def fake_run_onnx(image, spec, cache_dir):
        tried.append(spec.name)

    monkeypatch.setattr("vicp.core.enhance.onnx_available", lambda: True)
    monkeypatch.setattr("vicp.core.enhance.run_onnx", fake_run_onnx)

    result = remove_background(str(src), output=str(tmp_path / "out.png"))
    assert result["ok"] is True and result["tool"] == "pillow-keying"
    assert tried == ["u2net"]  # nothing cached: the planned model is attempted


def test_remove_background_uses_next_available_model(tmp_path: Path, monkeypatch) -> None:
    from PIL import Image

    from vicp.core.enhance import MattingQuality, remove_background
    from vicp.core.enhance.onnx_runner import ENHANCE_MODELS

    src = tmp_path / "src.png"
    Image.new("RGB", (16, 16), (255, 255, 255)).save(src)
    # isnet (the ULTRA model) is not cached; u2net is.
    u2net_spec = ENHANCE_MODELS["u2net"]
    cached = tmp_path / u2net_spec.name / Path(u2net_spec.filename).name
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"placeholder")
    tried: list[str] = []

    def fake_run_onnx(image, spec, cache_dir):
        tried.append(spec.name)
        return Image.new("L", image.size, 200)

    monkeypatch.setattr("vicp.core.enhance.onnx_available", lambda: True)
    monkeypatch.setattr("vicp.core.enhance.run_onnx", fake_run_onnx)

    result = remove_background(str(src), output=str(tmp_path / "out.png"), quality=MattingQuality.ULTRA)
    assert result["tool"] == "onnx-u2net"
    assert tried == ["u2net"]


def test_remove_background_default_is_backward_compatible(tmp_path: Path, monkeypatch) -> None:
    from PIL import Image

    from vicp.core.enhance import MattingQuality, remove_background

    src = tmp_path / "src.png"
    img = Image.new("RGB", (16, 16), (255, 255, 255))
    img.paste((30, 60, 90), (4, 4, 12, 12))
    img.save(src)

    def fake_run_onnx(image, spec, cache_dir):
        mask = Image.new("L", image.size, 0)
        mask.paste(255, (4, 4, 12, 12))
        return mask

    monkeypatch.setattr("vicp.core.enhance.onnx_available", lambda: True)
    monkeypatch.setattr("vicp.core.enhance.run_onnx", fake_run_onnx)

    default = remove_background(str(src), output=str(tmp_path / "default.png"))
    explicit = remove_background(str(src), output=str(tmp_path / "explicit.png"), quality=MattingQuality.HIGH)
    assert default["tool"] == explicit["tool"] == "onnx-u2net"
    assert (tmp_path / "default.png").read_bytes() == (tmp_path / "explicit.png").read_bytes()
    # The historical output naming is unchanged when no output path is given.
    assert Path(remove_background(str(src))["path"]) == src.with_name("src_nobg.png")


def test_audio_mixer_filter() -> None:
    plan = MixPlan(tracks=[Track(path="a.wav", gain_db=2.0, fade_in_s=0.5), Track(path="b.wav")])
    f = plan.ffmpeg_filter()
    assert "amix" in f
    assert plan.to_dict()["tracks"]


def test_audio_mixer_defaults_keep_the_existing_filter_string() -> None:
    plan = MixPlan(tracks=[Track(path="a.wav", gain_db=2.0, fade_in_s=0.5), Track(path="b.wav")])
    assert plan.ffmpeg_filter() == (
        "[0:a]afade=t=in:st=0:d=0.5,volume=2.0dB[a0];[1:a][a1];"
        "[a0][a1]amix=inputs=2:duration=longest:dropout_transition=2[mix]"
    )
    assert MixPlan().ffmpeg_filter() == ""


def test_audio_mixer_applies_offset_rate_pan_and_width() -> None:
    track = Track(path="a.wav", offset_s=0.25, rate=1.5, pan=0.5, width=0.5, fade_out_s=0.2)
    f = MixPlan(tracks=[track]).ffmpeg_filter()
    assert "atempo=1.5" in f
    assert "aformat=channel_layouts=stereo" in f
    # width 0.5: mid kept, side halved; pan 0.5 cuts the left channel by half.
    assert "pan=stereo|c0=0.375*c0+0.125*c1|c1=0.25*c0+0.75*c1" in f
    assert "afade=t=out:st=0:d=0.2" in f
    assert "adelay=250:all=1" in f
    assert f.index("atempo") < f.index("pan=") < f.index("adelay")


def test_audio_mixer_duck_under_adds_sidechaincompress() -> None:
    plan = MixPlan(
        tracks=[
            Track(id="vo", path="vo.wav"),
            Track(id="music", path="music.wav", duck_under="vo", duck_amount_db=-18.0),
        ]
    )
    assert plan.ffmpeg_filter() == (
        "[0:a]anull[a0];[1:a]anull[a1];[a0]asplit=2[a0m][key0_0];"
        "[a1][key0_0]sidechaincompress=threshold=0.0316:ratio=4:attack=50:release=350[d1];"
        "[a0m][d1]amix=inputs=2:duration=longest:dropout_transition=2[mix]"
    )
    # A path stem resolves too, so plans written before ids existed keep ducking.
    legacy = MixPlan(tracks=[Track(path="vo.wav"), Track(path="music.wav", duck_under="vo")])
    assert "sidechaincompress=" in legacy.ffmpeg_filter()


def test_audio_mixer_duck_under_unknown_track() -> None:
    plan = MixPlan(tracks=[Track(path="a.wav"), Track(path="b.wav", duck_under="nope")])
    with pytest.raises(ValueError, match="duck_under names unknown track"):
        plan.ffmpeg_filter()


def test_audio_mixer_validates_audio_map_ranges() -> None:
    with pytest.raises(ValueError, match="pan"):
        Track(path="a.wav", pan=-1.5)
    with pytest.raises(ValueError, match="pan"):
        Track(path="a.wav", pan=float("nan"))
    with pytest.raises(ValueError, match="width"):
        Track(path="a.wav", width=2.5)
    with pytest.raises(ValueError, match="offset_s"):
        Track(path="a.wav", offset_s=-0.1)
    with pytest.raises(ValueError, match="rate"):
        Track(path="a.wav", rate=0.09)
    with pytest.raises(ValueError, match="rate"):
        Track(path="a.wav", rate=100.1)
    assert Track(path="a.wav", rate=0.1).rate == 0.1
    assert Track(path="a.wav", rate=100.0).rate == 100.0
    with pytest.raises(ValueError, match="itself"):
        Track(id="vo", path="vo.wav", duck_under="vo")
    with pytest.raises(ValueError, match="must name a track"):
        Track(path="a.wav", duck_under="")


def test_audio_mixer_numpy_defaults_are_a_plain_sum() -> None:
    tone = np.full((100, 2), 0.25, np.float32)
    assert np.array_equal(MixPlan(tracks=[Track(path="a.wav")]).mix_numpy([tone]), tone)
    both = MixPlan(tracks=[Track(path="a.wav"), Track(path="b.wav")]).mix_numpy([tone, tone])
    assert np.array_equal(both, tone * 2)


def test_audio_mixer_numpy_offset_pads_and_rate_rescales() -> None:
    tone = np.ones((100, 2), np.float32)
    delayed = MixPlan(sample_rate=1000, tracks=[Track(path="a.wav", offset_s=0.25)]).mix_numpy([tone])
    assert delayed.shape == (350, 2)
    assert not delayed[:250].any()
    assert np.array_equal(delayed[250:], tone)
    assert len(MixPlan(tracks=[Track(path="a.wav", rate=2.0)]).mix_numpy([tone])) == 50
    assert len(MixPlan(tracks=[Track(path="a.wav", rate=0.5)]).mix_numpy([tone])) == 200


def test_audio_mixer_numpy_pan_and_width() -> None:
    left = np.tile(np.array([1.0, 0.0], np.float32), (50, 1))
    panned = MixPlan(tracks=[Track(path="a.wav", pan=-1.0)]).mix_numpy([left])
    assert np.array_equal(panned[:, 0], left[:, 0]) and not panned[:, 1].any()
    centred = np.tile(np.array([1.0, 1.0], np.float32), (50, 1))
    mono = MixPlan(tracks=[Track(path="a.wav", width=0.0)]).mix_numpy([centred])
    assert np.array_equal(mono[:, 0], mono[:, 1])


def test_audio_mixer_numpy_ignores_ducking() -> None:
    tone = np.ones((100, 2), np.float32)
    plain = MixPlan(tracks=[Track(path="vo.wav"), Track(path="music.wav")])
    ducked = MixPlan(tracks=[Track(path="vo.wav"), Track(path="music.wav", duck_under="vo")])
    assert np.array_equal(plain.mix_numpy([tone, tone]), ducked.mix_numpy([tone, tone]))
    with pytest.raises(ValueError, match="expected 2 sources"):
        plain.mix_numpy([tone])


def test_audio_mixer_numpy_mono_gain_and_fades() -> None:
    mono = np.ones(10, np.float32)
    assert MixPlan(tracks=[Track(path="a.wav")]).mix_numpy([mono]).shape == (10, 2)
    plan = MixPlan(sample_rate=100, tracks=[Track(path="a.wav", gain_db=6.0, fade_in_s=0.1)])
    faded = plan.mix_numpy([np.ones((100, 2), np.float32)])
    assert faded[0, 0] == 0 and faded[-1, 0] == pytest.approx(10 ** (6 / 20))
    out_faded = MixPlan(sample_rate=100, tracks=[Track(path="a.wav", fade_out_s=0.1)]).mix_numpy(
        [np.ones((100, 2), np.float32)]
    )
    assert out_faded[9, 0] == 0 and out_faded[10, 0] == 1


def test_audio_mixer_rejects_ambiguous_duck_targets() -> None:
    duplicates = MixPlan(tracks=[Track(id="x", path="a.wav"), Track(id="x", path="b.wav")])
    with pytest.raises(ValueError, match="duplicate track id"):
        duplicates.ffmpeg_filter()
    self_duck = MixPlan(tracks=[Track(path="vo.wav", duck_under="vo")])
    with pytest.raises(ValueError, match="cannot duck under itself"):
        self_duck.ffmpeg_filter()
    assert MixPlan().mix_numpy([]).shape == (0, 2)


def test_audio_mixer_atempo_chain_for_extremes() -> None:
    from vicp.core.audio_mixer import _atempo_chain

    assert _atempo_chain(4.0) == ["atempo=2", "atempo=2"]
    assert _atempo_chain(0.25) == ["atempo=0.5", "atempo=0.5"]


@pytest.mark.parametrize(
    "speed",
    [0.1, 0.125, 0.25, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 7.5, 16.0, 33.3, 99.0, 100.0],
)
def test_audio_mixer_atempo_chain_product_and_bounds(speed: float) -> None:
    factors = atempo_chain(speed)
    assert factors
    assert all(0.5 <= factor <= 2.0 for factor in factors)
    product = 1.0
    for factor in factors:
        product *= factor
    assert product == pytest.approx(speed, rel=1e-6)


@pytest.mark.parametrize("speed", [0.09, 0.0, -1.0, 100.1, float("nan"), float("inf")])
def test_audio_mixer_atempo_chain_rejects_out_of_range(speed: float) -> None:
    with pytest.raises(ValueError, match="speed"):
        atempo_chain(speed)


def test_audio_mixer_chains_atempo_outside_the_single_filter_range() -> None:
    fast = MixPlan(tracks=[Track(path="a.wav", rate=4.0)]).ffmpeg_filter()
    assert "[0:a]atempo=2,atempo=2[a0]" in fast
    slow = MixPlan(tracks=[Track(path="a.wav", rate=0.25)]).ffmpeg_filter()
    assert "[0:a]atempo=0.5,atempo=0.5[a0]" in slow


def test_audio_mixer_atempo_string_unchanged_inside_the_single_filter_range() -> None:
    assert (
        MixPlan(tracks=[Track(path="a.wav", rate=1.5)]).ffmpeg_filter()
        == "[0:a]atempo=1.5[a0];[a0]amix=inputs=1:duration=longest:dropout_transition=2[mix]"
    )


def test_audio_mixer_volume_points_in_filter_and_numpy() -> None:
    points = [VolumePoint(at_f=0, gain=0.0), VolumePoint(at_f=30, gain=1.0)]
    f = MixPlan(tracks=[Track(path="a.wav", volume_points=points)]).ffmpeg_filter()
    # One nested if per segment, clamped before the first point and after the last, evaluated per frame.
    assert "volume=eval=frame:volume='if(lt(t,0),0,if(lt(t,1),0+(t-0)*1,1))'" in f
    assert (
        MixPlan(tracks=[Track(path="a.wav", volume_points=[VolumePoint(at_f=5, gain=0.5)])])
        .ffmpeg_filter()
        .count("volume=eval=frame:volume='0.5'")
    )
    ramp = MixPlan(
        sample_rate=100,
        fps=10,
        tracks=[Track(path="a.wav", volume_points=[VolumePoint(at_f=0, gain=0.0), VolumePoint(at_f=10, gain=1.0)])],
    )
    out = ramp.mix_numpy([np.ones((100, 2), np.float32)])
    assert out[0, 0] == 0 and out[50, 0] == pytest.approx(0.5) and out[-1, 0] == pytest.approx(0.99)


def test_audio_mixer_rejects_bad_volume_points() -> None:
    with pytest.raises(ValueError, match="sorted"):
        Track(path="a.wav", volume_points=[VolumePoint(at_f=5, gain=1.0), VolumePoint(at_f=5, gain=1.0)])
    with pytest.raises(ValueError, match="sorted"):
        Track(path="a.wav", volume_points=[VolumePoint(at_f=5, gain=1.0), VolumePoint(at_f=0, gain=1.0)])
    with pytest.raises(ValueError, match="gain"):
        VolumePoint(at_f=0, gain=-1.0)
    with pytest.raises(ValueError, match="frame"):
        VolumePoint(at_f=-1, gain=1.0)
    with pytest.raises(ValueError, match="fps"):
        MixPlan(fps=0)


def test_color_grade_missing_lut() -> None:
    r = apply_lut("/a.mp4", "/nope.cube", "/out.mp4")
    assert r["ok"] is False


def test_silence_cut_plan() -> None:
    iv = [{"start": 1.0, "end": 2.0}]
    kept = cut_plan(iv, 5.0)
    assert kept == [(0.0, 1.0), (2.0, 5.0)]


def test_reframe_plan() -> None:
    p = plan_reframe(1920, 1080, 1080, 1920)
    assert "crop=" in p.ffmpeg_crop()


def test_reframe_face_centered_plan_follows_moving_face() -> None:
    detections = [[FaceBox(100 + 80 * i, 400, 200, 200)] for i in range(10)]
    plan = face_centered_plan(detections, 1920, 1080, 1080, 1920)
    assert plan["crop_w"] == 607
    assert plan["crop_h"] == 1080
    assert plan["track_id"] == 0
    assert len(plan["frames"]) == len(detections)
    for frame, boxes in zip(plan["frames"], detections, strict=True):
        face = boxes[0]
        assert frame["x"] <= face.x + face.w / 2 <= frame["x"] + frame["w"]
        assert frame["y"] <= face.y + face.h / 2 <= frame["y"] + frame["h"]
    # the crop actually moves with the face
    assert plan["frames"][0]["x"] < plan["frames"][-1]["x"]


def test_reframe_face_centered_plan_clamps_at_edges() -> None:
    left = face_centered_plan([[FaceBox(0, 0, 200, 200)]], 1920, 1080, 1080, 1920)
    assert left["frames"][0]["x"] == 0
    # a portrait source to a landscape target moves the crop in y
    bottom = face_centered_plan([[FaceBox(400, 1720, 200, 200)]], 1080, 1920, 1920, 1080)
    assert bottom["crop_h"] == 607
    assert bottom["frames"][0]["x"] == 0
    assert bottom["frames"][0]["y"] == 1920 - 607
    top = face_centered_plan([[FaceBox(400, 0, 200, 200)]], 1080, 1920, 1920, 1080)
    assert top["frames"][0]["y"] == 0


def test_reframe_face_centered_plan_empty_detections_is_static_centre() -> None:
    plan = face_centered_plan([[], [], []], 1920, 1080, 1080, 1920)
    assert plan["track_id"] is None
    expected = {"x": (1920 - 607) // 2, "y": 0, "w": 607, "h": 1080}
    assert plan["frames"] == [expected, expected, expected]
    assert face_centered_plan([], 1920, 1080, 1080, 1920)["frames"] == []


def test_reframe_face_centered_plan_smoothing_reduces_jitter() -> None:
    detections = [[FaceBox(600 if i % 2 else 660, 400, 200, 200)] for i in range(8)]
    raw = [f["x"] for f in face_centered_plan(detections, 1920, 1080, 1080, 1920, smoothing=0.0)["frames"]]
    smooth = [f["x"] for f in face_centered_plan(detections, 1920, 1080, 1080, 1920, smoothing=0.8)["frames"]]
    raw_tv = sum(abs(b - a) for a, b in itertools.pairwise(raw))
    smooth_tv = sum(abs(b - a) for a, b in itertools.pairwise(smooth))
    assert smooth_tv < raw_tv
    assert raw[0] == smooth[0]


def test_reframe_crop_path_constant_plan() -> None:
    assert crop_path([(10, 20, 100, 200), (10, 20, 100, 200)]) == "crop=100:200:x='10':y='20'"


def test_reframe_crop_path_deterministic() -> None:
    plan = [(0, 0, 100, 200), (10, 5, 100, 200), (10, 15, 100, 200), (30, 15, 100, 200)]
    first = crop_path(plan)
    assert first == crop_path(plan)
    assert first.startswith("crop=100:200:x='if(")
    assert "y='if(" in first


def test_reframe_crop_path_rejects_invalid_plans() -> None:
    with pytest.raises(ValueError):
        crop_path([])
    with pytest.raises(ValueError):
        crop_path([(0, 0, 100, 200), (0, 0, 90, 200)])


def test_reframe_plan_with_faces_keeps_size_and_moves() -> None:
    detections = [[FaceBox(100 + 100 * i, 400, 200, 200)] for i in range(5)]
    static = plan_reframe(1920, 1080, 1080, 1920)
    tracked = plan_reframe(1920, 1080, 1080, 1920, face_detections=detections)
    assert (tracked.crop_w, tracked.crop_h) == (static.crop_w, static.crop_h)
    assert tracked.crop_x != static.crop_x
    assert tracked.frames is not None
    assert len(tracked.frames) == len(detections)
    assert "if(" in tracked.ffmpeg_crop()
    assert "if(" not in static.ffmpeg_crop()
    assert tracked.ffmpeg_crop().endswith(",scale=1080:1920")


def test_playback_transform() -> None:
    from vicp.core.schemas import VideoSource

    ct = ClipTransform.from_source(VideoSource(asset="clip.mp4", speed=2.0, reverse=True))
    assert ct.ffmpeg_atempo() == "areverse,atempo=2"
    assert ct.to_dict()["reverse"] is True


def test_audio_enhance_no_ffmpeg(monkeypatch) -> None:
    import shutil

    monkeypatch.setattr(shutil, "which", lambda _name: None)
    r = enhance("/a.wav", "/out.wav")
    assert r["ok"] is False


def test_cost_tracker() -> None:
    ct = CostTracker(cap_usd=1.0, approval_threshold=0.5)
    e = ct.estimate("gen", 0.3)
    assert ct.needs_approval(0.6) is True
    assert ct.needs_approval(0.1) is False
    assert ct.reserve(e, 0.3) is True
    ct.reconcile(e, 0.25)
    assert ct.total_spent() == 0.25
    assert ct.over_cap() is False


def test_cost_tracker_holdback() -> None:
    ct = CostTracker(cap_usd=10.0)
    assert ct.reserve_ratio == pytest.approx(0.10)
    assert ct.reserve_holdback_usd() == pytest.approx(1.0)
    assert ct.effective_budget_usd() == pytest.approx(9.0)
    assert ct.available_usd() == pytest.approx(9.0)

    e = ct.estimate("gen", 8.5)
    assert ct.reserve(e, 8.5) is True
    assert ct.available_usd() == pytest.approx(0.5)
    blocked = ct.estimate("gen", 1.0)
    assert ct.reserve(blocked, 1.0) is False

    no_holdback = CostTracker(cap_usd=2.0, reserve_ratio=0.0)
    assert no_holdback.reserve_holdback_usd() == 0.0
    assert no_holdback.available_usd() == pytest.approx(2.0)

    with pytest.raises(ValueError):
        CostTracker(cap_usd=1.0, reserve_ratio=1.5)


def test_cost_tracker_available_usd() -> None:
    ct = CostTracker(cap_usd=2.0)
    e = ct.estimate("gen", 1.0)
    assert ct.reserve(e, 1.0) is True
    assert ct.available_usd() == pytest.approx(0.8)
    ct.reconcile(e, 0.6)
    assert ct.available_usd() == pytest.approx(1.2)


def test_cost_tracker_reconcile_releases_difference() -> None:
    ct = CostTracker(cap_usd=5.0)
    e = ct.estimate("gen", 1.0)
    assert ct.reserve(e, 1.0) is True
    before = ct.available_usd()
    ct.reconcile(e, 0.7)
    assert ct.budget.reserved_usd == pytest.approx(0.0)
    assert ct.total_spent() == pytest.approx(0.7)
    assert ct.available_usd() == pytest.approx(before + 0.3)
    assert e.actual == pytest.approx(0.7)

    e2 = ct.estimate("gen", 0.5)
    assert ct.reserve(e2, 0.5) is True
    ct.reconcile(0.5, 0.4)
    assert ct.budget.reserved_usd == pytest.approx(0.0)
    assert ct.total_spent() == pytest.approx(1.1)


def test_cost_tracker_tool_approval_flow() -> None:
    ct = CostTracker(cap_usd=10.0)
    pending = ct.request_tool("kling", 0.8)
    assert pending.status is ToolStatus.PENDING
    assert pending.reason
    assert ct.tools()["kling"].status is ToolStatus.PENDING

    approved = ct.request_tool("kling", 0.8, approved=True)
    assert approved.status is ToolStatus.APPROVED
    assert ct.tools()["kling"].status is ToolStatus.APPROVED

    denied = ct.request_tool("kling", 0.8, approved=False)
    assert denied.status is ToolStatus.DENIED
    assert ct.tools()["kling"].status is ToolStatus.DENIED

    fresh_denied = ct.request_tool("sora", 0.9, approved=False)
    assert fresh_denied.status is ToolStatus.DENIED


def test_cost_tracker_tool_threshold_boundary() -> None:
    ct = CostTracker(cap_usd=10.0, approval_threshold=0.5)
    assert ct.request_tool("at-threshold", 0.5).status is ToolStatus.APPROVED
    assert ct.request_tool("above-threshold", 0.51).status is ToolStatus.PENDING


def test_cost_tracker_known_tool_auto_allowed() -> None:
    ct = CostTracker(cap_usd=10.0)
    assert ct.request_tool("kling", 0.8, approved=True).status is ToolStatus.APPROVED
    again = ct.request_tool("kling", 1.5)
    assert again.status is ToolStatus.APPROVED
    assert again.cost_usd == pytest.approx(1.5)

    assert ct.request_tool("edge-tts", 0.1).status is ToolStatus.APPROVED
    assert ct.request_tool("edge-tts", 0.9).status is ToolStatus.APPROVED


def test_cost_tracker_tool_persistence(tmp_path: Path) -> None:
    log = tmp_path / "cost.json"
    ct = CostTracker(cap_usd=10.0, log_path=log)
    ct.request_tool("kling", 0.8, approved=True)
    data = json.loads(log.read_text(encoding="utf-8"))
    assert data["tools"]["kling"]["status"] == "approved"

    restored = CostTracker(cap_usd=10.0, log_path=log)
    restored.load()
    assert restored.tools()["kling"].status is ToolStatus.APPROVED


def test_cost_tracker_load_legacy_and_bad_log(tmp_path: Path) -> None:
    legacy = tmp_path / "legacy.json"
    legacy.write_text('[{"action": "gen", "estimated": 0.2, "reserved": 0.1}]', encoding="utf-8")
    ct = CostTracker(cap_usd=1.0, log_path=legacy)
    ct.load()
    assert ct.entries[0].action == "gen"

    bad = tmp_path / "bad.json"
    bad.write_text("not json", encoding="utf-8")
    CostTracker(cap_usd=1.0, log_path=bad).load()

    odd = tmp_path / "odd.json"
    odd.write_text('{"entries": 5, "tools": []}', encoding="utf-8")
    CostTracker(cap_usd=1.0, log_path=odd).load()

    nothing = tmp_path / "nothing.json"
    nothing.write_text("null", encoding="utf-8")
    CostTracker(cap_usd=1.0, log_path=nothing).load()

    CostTracker(cap_usd=1.0).load()
    CostTracker(cap_usd=1.0, log_path=tmp_path / "missing.json").load()


def test_tool_registry() -> None:
    reg = ToolRegistry()
    reg.register(ToolSpec(name="t1", capabilities={"video_gen"}, available=True, fallback=None))
    assert reg.get("t1") is not None
    assert len(reg.get_by_capability("video_gen")) == 1
    assert len(reg.get_available()) == 1
    assert reg.find_fallback("t1") is None
    assert "t1" in reg.as_dict()


def test_enhance_tools_dict() -> None:
    t = available_tools()
    assert isinstance(t, dict)


def test_events_log() -> None:
    import tempfile
    from pathlib import Path

    from vicp.core.events import EventLog

    with tempfile.TemporaryDirectory() as d:
        log = EventLog(Path(d) / "events.json")
        log.emit("stage_started", {"stage": "script"})
        assert len(log.read()) == 1
        assert len(log.since(0)) == 1


def test_backlot_sim() -> None:
    from vicp.core.backlot_sim import simulate_run

    run = simulate_run("demo", ["research", "script", "render"])
    assert len(run.stages) == 3
    assert run.total_cost_usd > 0


def test_export_bundle() -> None:
    import tempfile
    from pathlib import Path

    from vicp.core.export_bundle import build_bundle

    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "a.txt"
        src.write_text("hi")
        out = Path(d) / "bundle"
        build_bundle(out, [src], manifest={"x": 1})
        assert (out / "a.txt").exists()
        assert (out / "manifest.json").exists()


def test_video_analysis_brief() -> None:
    from vicp.core.video_analysis_brief import analyze

    b = analyze("/nonexistent.mp4")
    assert b.path == "/nonexistent.mp4"


def test_video_analysis_brief_enriched(media: dict[str, Path]) -> None:
    from vicp.core.video_analysis_brief import enrich_brief

    brief = enrich_brief(
        str(media["clip"]),
        transcript_cues=[(0.0, 2.0, "Hello world"), (2.0, 4.0, " again ")],
        scenes=[(0.0, 1.0), (1.0, 3.0)],
        keyframes=["frame_000.png", "frame_001.png"],
        style_tags=["talking-head", " captions ", "talking-head"],
    )
    assert brief["path"] == str(media["clip"])
    assert brief["probed"] is True
    assert brief["facts"]["format"]["duration"]
    assert brief["duration_s"] == pytest.approx(1.0, abs=0.1)
    assert brief["transcript"] == "Hello world again"
    assert brief["word_count"] == 3
    assert brief["speaking_rate_wpm"] == pytest.approx(45.0)
    assert brief["pacing"]["scene_count"] == 2
    assert brief["pacing"]["total_scene_duration_s"] == pytest.approx(3.0)
    assert brief["pacing"]["mean_shot_length_s"] == pytest.approx(1.5)
    assert brief["pacing"]["cuts_per_minute"] == pytest.approx(40.0)
    assert [scene["duration_s"] for scene in brief["scenes"]] == [1.0, 2.0]
    assert brief["keyframes"] == ["frame_000.png", "frame_001.png"]
    assert brief["style_tags"] == ["talking-head", "captions"]
    assert brief["style_notes"] == brief["style_tags"]
    assert "160x90" in brief["summary"]
    assert "h264" in brief["summary"]
    assert "3 transcript words at 45.0 wpm" in brief["summary"]
    assert "talking-head, captions" in brief["summary"]


def test_video_analysis_brief_missing_source() -> None:
    from vicp.core.video_analysis_brief import enrich_brief

    brief = enrich_brief(
        "/nonexistent/reference.mp4",
        transcript_cues=[(0.0, 2.0, "one two"), (2.0, 4.0, "three")],
        scenes=[(0.0, 2.0), (2.0, 5.0)],
        style_tags=["interview"],
    )
    assert brief["probed"] is False
    assert brief["facts"] == {}
    assert brief["duration_s"] == pytest.approx(5.0)
    assert brief["word_count"] == 3
    assert brief["speaking_rate_wpm"] == pytest.approx(45.0)
    assert brief["pacing"]["scene_count"] == 2
    assert brief["summary"].startswith("Unprobed source")


def test_video_analysis_brief_empty_cues() -> None:
    from vicp.core.video_analysis_brief import enrich_brief

    brief = enrich_brief("/nonexistent/reference.mp4", transcript_cues=[])
    assert brief["transcript"] == ""
    assert brief["word_count"] == 0
    assert brief["speaking_rate_wpm"] == 0.0
    assert brief["pacing"]["scene_count"] == 0
    assert brief["pacing"]["cuts_per_minute"] == 0.0
    assert brief["pacing"]["mean_shot_length_s"] == 0.0
    assert brief["scenes"] == []
    assert brief["keyframes"] == []
    assert brief["style_tags"] == []
    assert "no transcript" in brief["summary"]


def test_video_analysis_brief_style_tags() -> None:
    from vicp.core.video_analysis_brief import enrich_brief

    brief = enrich_brief("/nonexistent.mp4", style_tags=["ugc", "", "ugc", " handheld "])
    assert brief["style_tags"] == ["ugc", "handheld"]
    assert brief["style_notes"] == ["ugc", "handheld"]
    assert "style: ugc, handheld" in brief["summary"]


def test_video_analysis_brief_pacing() -> None:
    from vicp.core.video_analysis_brief import enrich_brief

    brief = enrich_brief("/nonexistent.mp4", scenes=[(0.0, 2.0), (2.0, 4.0), (4.0, 6.0)])
    pacing = brief["pacing"]
    assert pacing["scene_count"] == 3
    assert pacing["total_scene_duration_s"] == pytest.approx(6.0)
    assert pacing["mean_shot_length_s"] == pytest.approx(2.0)
    assert pacing["cuts_per_minute"] == pytest.approx(30.0)
    # cuts per minute and mean shot length describe the same rhythm
    assert pacing["cuts_per_minute"] * pacing["mean_shot_length_s"] == pytest.approx(60.0)


def test_video_analysis_brief_summary() -> None:
    from vicp.core.video_analysis_brief import enrich_brief

    brief = enrich_brief(
        "/nonexistent.mp4",
        transcript_cues=[(0.0, 1.0, "one two three four")],
        scenes=[(0.0, 4.0)],
        keyframes=["a.png"],
        style_tags=["demo"],
    )
    summary = brief["summary"]
    assert isinstance(summary, str)
    assert summary.endswith(".")
    assert "Unprobed source" in summary
    assert "4 transcript words at 240.0 wpm" in summary
    assert "1 scene, mean shot 4.0 s (15.0 cuts/min)" in summary
    assert "style: demo" in summary
    assert "1 keyframe" in summary


def test_video_analysis_brief_probe_parsing_edges() -> None:
    from vicp.core.video_analysis_brief import _as_float, _parse_fps

    assert _as_float(True) == 0.0
    assert _as_float("nope") == 0.0
    assert _as_float(None) == 0.0
    assert _as_float("1.5") == 1.5
    assert _parse_fps("30000/1001") == pytest.approx(29.97, abs=0.01)
    assert _parse_fps("25") == 25.0
    assert _parse_fps("25/0") == 0.0
    assert _parse_fps(None) == 0.0


def test_self_review_missing_file() -> None:
    from vicp.core.self_review import self_review

    r = self_review("/nonexistent.mp4", has_subtitles=True)
    assert r.ok is False
    assert r.issues


def test_version_store() -> None:
    import tempfile
    from pathlib import Path

    from vicp.core.version_history import VersionStore

    with tempfile.TemporaryDirectory() as d:
        vs = VersionStore(Path(d) / "versions")
        src = Path(d) / "a.txt"
        src.write_text("hi")
        vs.snapshot("v1", [src], summary="first")
        assert len(vs.list_versions()) == 1
        dest = Path(d) / "restore"
        assert vs.restore("v1", dest) is True
        assert (dest / "a.txt").exists()


def test_overrides() -> None:
    import tempfile
    from pathlib import Path

    from vicp.core.overrides import OverrideStore

    with tempfile.TemporaryDirectory() as d:
        o = OverrideStore(Path(d) / "ov.json")
        o.set("c1", {"volume": 0.5})
        assert o.get("c1") == {"volume": 0.5}
        base = {"clips": {"c1": {"volume": 1.0}}}
        merged = o.apply(base)
        assert merged["clips"]["c1"]["volume"] == 0.5
        o.remove("c1")
        assert o.get("c1") == {}


def test_local_ai_catalog() -> None:
    from vicp.core.local_ai import list_capabilities, model_for

    assert "text_generation" in list_capabilities()
    m = model_for("text_generation", "weak")
    assert m is not None
    assert m.tier == "weak"
    m2 = model_for("text_generation", override=m.model_id)
    assert m2 is not None


def test_local_ai_device_info() -> None:
    from vicp.core.local_ai import device_info

    info = device_info()
    assert "tier" in info
    assert "transformers_available" in info


def test_local_ai_run_unavailable() -> None:
    from vicp.core.local_ai import LocalAI

    ai = LocalAI()
    r = ai.run("text_generation", "hello")
    # transformers not installed in this env -> unavailable
    assert r["ok"] is False


def test_local_ai_store() -> None:
    import tempfile
    from pathlib import Path

    from vicp.core.local_ai_store import LocalAIStore

    with tempfile.TemporaryDirectory() as d:
        store = LocalAIStore(Path(d) / "ai.json")
        store.set("text_generation", "foo/bar")
        assert store.read() == {"text_generation": "foo/bar"}
        ai = store.build()
        m = ai.resolve("text_generation")
        assert m is not None and m.model_id == "foo/bar"
        store.clear("text_generation")
        assert store.read() == {}


def test_compose_dispatcher() -> None:
    from vicp.core.compose_dispatcher import ComposeDispatcher, RenderRuntime, RuntimeSwapError

    d = ComposeDispatcher()
    d.register(RenderRuntime.FFMPEG, lambda p: {"ok": True, "runtime": "ffmpeg"})
    d.lock(RenderRuntime.FFMPEG)
    assert d.dispatch(RenderRuntime.FFMPEG, {})["ok"] is True
    try:
        d.dispatch(RenderRuntime.HYPERFRAMES, {})
    except RuntimeSwapError:
        pass
    else:
        # no handler registered -> returns error dict, not exception
        r = d.dispatch(RenderRuntime.HYPERFRAMES, {})
        assert r["ok"] is False


def test_style_playbook_load() -> None:
    import tempfile
    from pathlib import Path

    from vicp.core.style_playbooks import StylePlaybook, list_playbooks, load_playbook

    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "clean.yaml"
        p.write_text("name: clean\ncolors:\n  bg: white\n")
        pb = load_playbook(p)
        assert isinstance(pb, StylePlaybook)
        assert pb.name == "clean"
        assert pb.colors.get("bg") == "white"
        assert list_playbooks(d) == ["clean"]
        # missing file
        pb2 = load_playbook(Path(d) / "nope.yaml")
        assert pb2.name == "nope"


def test_artifacts_validate() -> None:
    from vicp.core.artifacts import ARTIFACT_TYPES, list_types, validate

    assert len(ARTIFACT_TYPES) == 20
    assert "script" in list_types()
    r = validate("script", {"lines": ["a"]})
    assert r.valid is True
    r2 = validate("script", {})
    assert r2.valid is False
    r3 = validate("bogus", {})
    assert r3.valid is False


def test_stock_sources() -> None:
    from vicp.core.stock_sources import free_sources, list_sources, sources_for

    assert len(list_sources()) == 17
    assert all(s.requires_key is False for s in free_sources())
    vids = sources_for("video")
    assert len(vids) >= 10


def test_composition_validator() -> None:
    from vicp.core.composition_validator import validate_composition

    r = validate_composition({"width": 1920, "height": 1080, "layers": [{"start": 0, "end": 10}]})
    assert r.ok is True
    r2 = validate_composition({"layers": [{"start": 5, "end": 3}]})
    assert r2.ok is False


def test_visual_qa_missing() -> None:
    from vicp.core.visual_qa import visual_qa

    r = visual_qa("/nonexistent.mp4")
    assert r.ok is False


def test_contract_tests() -> None:
    from vicp.core.contract_tests import check_tool_contract, run_contracts

    r = check_tool_contract(name="t", has_execute=True, input_schema={}, output_schema={}, dependencies_ok=True)
    assert r.ok is True
    r2 = check_tool_contract(name="", has_execute=False, input_schema=None, output_schema=None)
    assert r2.ok is False
    out = run_contracts([{"name": "a", "has_execute": True, "input_schema": {}, "output_schema": {}}])
    assert out[0].ok is True


def test_approval_gate() -> None:
    from vicp.core.approval_gate import enforce_approval

    r = enforce_approval({"status": "completed", "approved": False}, human_gate=True)
    assert r.allowed is False
    r2 = enforce_approval({"status": "completed", "approved": True}, human_gate=True)
    assert r2.allowed is True
    r3 = enforce_approval({"status": "completed"}, human_gate=False)
    assert r3.allowed is True


def test_voice_enroll_upload() -> None:
    import tempfile
    from pathlib import Path

    from vicp.core.db import Store
    from vicp.core.uploads import UploadStore
    from vicp.core.voice_enroll_upload import enroll_voice

    with tempfile.TemporaryDirectory() as d:
        store = Store(Path(d) / "db.sqlite")
        us = UploadStore(Path(d) / "uploads", store)
        sample = Path(d) / "sample.wav"
        sample.write_bytes(b"RIFF" + b"\x00" * 10)
        r = enroll_voice(us, "sess1", "sample.wav", sample)
        assert r["ok"] is True
        assert Path(r["path"]).exists()


def test_storyboard_gate() -> None:

    from vicp.core.storyboard_gate import (
        GateStatus,
        StoryboardGate,
        approve,
        check_approval,
    )

    gate = StoryboardGate(scene_id="s1")
    assert check_approval(gate) is False
    assert gate.status == GateStatus.PENDING

    approve(gate, by="alice")
    assert check_approval(gate) is True
    assert gate.status == "approved"
    assert gate.approved_by == "alice"


def test_paste_video_plan() -> None:
    from vicp.core.paste_video import (
        PasteVideoInput,
        PasteVideoPlan,
        estimate_cost,
        plan_from_reference,
    )
    from vicp.core.storyboard_gate import GateStatus, GateStore, StoryboardGate, check_approval, reject

    inp = PasteVideoInput(path="x.mp4", topic="t", target_duration_s=10.0)
    assert inp.target_duration_s == 10.0
    plan = plan_from_reference({"scenes": []}, "black holes", 10.0)
    assert isinstance(plan, PasteVideoPlan)
    assert plan.keeps
    assert plan.changes
    assert plan.look
    assert plan.tool_path
    assert estimate_cost(plan, 0.1) == 1.0
    gate2 = StoryboardGate(scene_id="s2", status="rejected")
    assert check_approval(gate2) is False
    reject(gate2, reason="bad")
    assert gate2.status == GateStatus.REJECTED
    assert gate2.rejected_reason == "bad"

    with tempfile.TemporaryDirectory() as d:
        store = GateStore(Path(d) / "gates.json")
        g = StoryboardGate(
            scene_id="s3",
            contact_sheet_path="/x.png",
            takes=["t1"],
            prompts=["p"],
            per_asset_cost={"a": 1.0},
            quality_scores={"q": 0.9},
        )
        store.save(g)
        loaded = store.get("s3")
        assert loaded is not None
        assert loaded.scene_id == "s3"
        assert loaded.contact_sheet_path == "/x.png"
        assert loaded.takes == ["t1"]
        assert loaded.per_asset_cost == {"a": 1.0}
        assert loaded.quality_scores == {"q": 0.9}
        assert len(store.list()) == 1
        assert len(store.read()) == 1
        # update replaces
        g2 = StoryboardGate(scene_id="s3", status="approved")
        store.append(g2)
        assert len(store.list()) == 1
        assert store.load("s3") is not None
        assert store.load() is not None
        assert store.delete("s3") is True
        assert store.get("s3") is None


def test_clip_retrieval_rank_and_topk() -> None:
    from vicp.core.clip_retrieval import ClipCandidate, RetrievalResult, rank_clips, top_k

    cands = [
        ClipCandidate(clip_id="a", tags=["action", "fight"], score=0.5),
        ClipCandidate(clip_id="b", tags=["drama"], score=0.9),
        ClipCandidate(clip_id="c", tags=["action"], score=0.2),
    ]
    res = rank_clips(cands, "action scene")
    assert isinstance(res, RetrievalResult)
    assert res[0].clip_id == "a"
    assert len(res) == 3
    assert res.metadata["query_tags"] == ["action", "scene"]
    top = top_k(res, 2)
    assert [c.clip_id for c in top] == ["a", "c"]
    top2 = top_k(cands, 1)
    assert len(top2) == 1


def test_analysis_tools() -> None:
    from vicp.core.analysis_tools import (
        frame_sampler_plan,
        scene_summary,
        transcript_stats,
        visual_qa_summary,
    )

    stats = transcript_stats("Hello world. Foo bar baz!")
    assert stats["word_count"] == 5
    assert stats["sentence_count"] == 2
    assert stats["reading_time_s"] == 5 / 150.0 * 60.0

    ss = scene_summary([{"duration": 2.0}, {"duration": 4.0}, 3.0])
    assert ss["count"] == 3
    assert ss["total_duration"] == 9.0
    assert ss["avg_duration"] == 3.0

    plan = frame_sampler_plan(10.0, 3)
    assert plan == [0.0, 5.0, 10.0]

    res = visual_qa_summary(
        [
            {"ok": True, "issues": []},
            {"ok": False, "issues": ["black frames", "freeze"]},
        ]
    )
    assert res["total"] == 2
    assert res["passed"] == 1
    assert res["failed"] == 1
    assert res["issue_count"] == 2


def test_analysis_tools_extra() -> None:
    from types import SimpleNamespace

    from vicp.core.analysis_tools import (
        frame_sampler_plan,
        scene_summary,
        transcript_stats,
        visual_qa_summary,
    )

    empty = transcript_stats("")
    assert empty["word_count"] == 0
    assert empty["sentence_count"] == 0
    assert empty["avg_word_length"] == 0.0
    assert empty["reading_time_s"] == 0.0

    s = transcript_stats("One two three")
    assert s["sentence_count"] == 1
    assert s["word_count"] == 3

    assert scene_summary(None)["count"] == 0
    assert scene_summary([])["total_duration"] == 0.0
    obj = SimpleNamespace(duration=7.0)
    ss = scene_summary([{"duration": 2.0}, (1.0, 4.0), 3.0, "5", obj, {"start": 0, "end": 2}])
    assert ss["count"] == 6
    assert ss["total_duration"] == 2 + 3 + 3 + 5 + 7 + 2

    assert frame_sampler_plan(10.0, 0) == []
    assert frame_sampler_plan(0.0, 3) == []
    assert frame_sampler_plan(10.0, 1) == [0.0]
    assert frame_sampler_plan(10.0, 2) == [0.0, 10.0]
    assert frame_sampler_plan(-5.0, 3) == []
    assert frame_sampler_plan(10.0, 3) == [0.0, 5.0, 10.0]

    r = visual_qa_summary(None)
    assert r["total"] == 0 and r["passed"] == 0 and r["failed"] == 0

    r_obj = SimpleNamespace(ok=True, issues=["x"])

    res = visual_qa_summary(
        [
            r_obj,
            {"passed": "ok", "errors": "boom"},
            {"status": "failed", "problems": ["a", "a"]},
            "bad",
            True,
        ]
    )
    assert res["total"] == 5
    assert res["passed"] >= 2
    assert "boom" in res["issues"]
    assert res["issue_counts"].get("a") == 2


def test_paste_video() -> None:
    from vicp.core.paste_video import PasteVideoPlan, estimate_cost, plan_from_reference

    plan = plan_from_reference({"facts": {}}, "AI tools", 30.0)
    assert isinstance(plan, PasteVideoPlan)
    assert plan.cost_usd > 0
    assert estimate_cost(plan, 0.05) >= 0


def test_analysis_tools_branches() -> None:
    from types import SimpleNamespace

    from vicp.core.analysis_tools import (
        _issue_text,
        _result_issues,
        _scene_duration,
        frame_sampler_plan,
        scene_summary,
        transcript_stats,
        visual_qa_summary,
    )

    # transcript_stats punctuation-only -> sentence_count 1
    assert transcript_stats("...")["sentence_count"] == 1

    # _scene_duration branches
    assert _scene_duration(True) == 0.0
    assert _scene_duration(3) == 3.0
    assert _scene_duration("bad") == 0.0
    assert _scene_duration("4.5") == 4.5
    assert _scene_duration([1.0, 4.0]) == 3.0
    assert _scene_duration((1.0, 4.0)) == 3.0
    assert _scene_duration(("a", "b")) == 0.0
    assert _scene_duration([1, 2, 3]) == 0.0
    assert _scene_duration({"duration": "2"}) == 2.0
    assert _scene_duration({"duration": "bad"}) == 0.0
    assert _scene_duration({"start": 1, "end": 4}) == 3.0
    assert _scene_duration({"begin": 0, "finish": 2}) == 2.0
    assert _scene_duration({"foo": "bar"}) == 0.0
    o = SimpleNamespace(duration="3", extra=1)
    assert _scene_duration(o) == 3.0
    o2 = SimpleNamespace(seconds="bad")
    assert _scene_duration(o2) == 0.0
    assert _scene_duration(object()) == 0.0

    # scene_summary single non-collection
    assert scene_summary(5)["count"] == 1
    assert scene_summary((1, 2))["count"] == 2

    # frame_sampler_plan bool
    assert frame_sampler_plan(10.0, True) == []

    # _issue_text branches
    assert _issue_text("hi") == "hi"
    assert _issue_text({"message": "m"}) == "m"
    assert _issue_text({"foo": "bar"}) == "{'foo': 'bar'}"
    ns = SimpleNamespace(description="d")
    assert _issue_text(ns) == "d"
    assert _issue_text(42) == "42"

    # _result_issues branches
    assert _result_issues({"issues": "single"}) == ["single"]
    assert _result_issues({"issues": None}) == []
    assert _result_issues(SimpleNamespace(errors=["e"])) == ["e"]
    assert _result_issues(SimpleNamespace()) == []
    from vicp.core.analysis_tools import _as_list

    assert _as_list(None) == []
    assert _as_list(5) == [5]

    # _is_passed dict value int / status int
    assert visual_qa_summary({"ok": 5})["passed"] == 1
    assert visual_qa_summary({"status": 5})["passed"] == 0
    assert visual_qa_summary(SimpleNamespace(ok=5))["passed"] == 1
    assert visual_qa_summary(SimpleNamespace(status="ok"))["passed"] == 1
    assert visual_qa_summary(SimpleNamespace(status=5))["passed"] == 0
    assert visual_qa_summary(SimpleNamespace(status=True))["passed"] == 1

    # visual_qa_summary branches
    assert visual_qa_summary("bad")["total"] == 1
    assert visual_qa_summary(({"ok": False, "issues": ["z"]},))["issue_count"] == 1

    # _is_passed branches via visual_qa_summary
    assert visual_qa_summary({"status": "passed"})["passed"] == 1
    assert visual_qa_summary({"status": True})["passed"] == 1
    assert visual_qa_summary({"result": "ok"})["passed"] == 1
    assert visual_qa_summary(SimpleNamespace(passed="ok"))["passed"] == 1
    assert visual_qa_summary(SimpleNamespace(status="nope"))["passed"] == 0
    assert visual_qa_summary(5)["passed"] == 0
    assert visual_qa_summary("passed")["passed"] == 1


class _SemanticFakeEmbedder:
    """Deterministic embedder: LABELS prompts map to one-hot axes, images to fixed vectors."""

    def __init__(self, image_vectors: dict[str, list[float]] | None = None) -> None:
        from vicp.core.analysis_tools import LABELS

        labels = list(LABELS)
        self._label_vectors = {
            LABELS[label]: [1.0 if i == j else 0.0 for i in range(len(labels))] for j, label in enumerate(labels)
        }
        self._image_vectors = image_vectors or {}
        self.text_calls: list[str] = []

    def embed_text(self, text: str) -> list[float]:
        self.text_calls.append(text)
        return list(self._label_vectors[text])

    def embed_image(self, path: str) -> list[float]:
        if path not in self._image_vectors:
            raise OSError(f"cannot read {path}")
        return list(self._image_vectors[path])


def test_analysis_semantic_search_ranking_and_validation() -> None:
    from vicp.core.analysis_tools import semantic_search

    index = {
        "sunset": [[1.0, 0.0, 0.0]],
        "ocean": [[0.0, 1.0, 0.0]],
        # The second vector scores lower, so "mixed" keeps the first as its best.
        "mixed": [[0.6, 0.8, 0.0], [0.0, 1.0, 0.0]],
    }
    hits = semantic_search(index, [1.0, 0.0, 0.0], k=2)
    # "mixed" keeps its best vector (0.6), "ocean" scores 0.
    assert [name for name, _score in hits] == ["sunset", "mixed"]
    assert hits[0][1] == pytest.approx(1.0)
    assert hits[1][1] == pytest.approx(0.6)
    assert semantic_search(index, [1.0, 0.0, 0.0], k=0) == []
    assert semantic_search({}, [1.0, 0.0, 0.0]) == []

    with pytest.raises(ValueError, match="dimension mismatch"):
        semantic_search({"bad": [[1.0, 0.0]]}, [1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="must not be empty"):
        semantic_search({"ok": [[1.0, 0.0, 0.0]]}, [])
    with pytest.raises(ValueError, match="zero"):
        semantic_search({"zero": [[0.0, 0.0, 0.0]]}, [1.0, 0.0, 0.0])


def test_analysis_build_index_shape_and_search() -> None:
    from vicp.core.analysis_tools import build_index, semantic_search

    embedder = _SemanticFakeEmbedder({"a.jpg": [1.0, 0.0, 0.0], "b.jpg": [0.0, 1.0, 0.0]})
    index = build_index(["a.jpg", "b.jpg"], embedder)
    assert index == {"a.jpg": [[1.0, 0.0, 0.0]], "b.jpg": [[0.0, 1.0, 0.0]]}
    assert build_index([], embedder) == {}
    assert semantic_search(index, [0.9, 0.1, 0.0], k=1)[0][0] == "a.jpg"


def test_analysis_describe_frames_with_embedder() -> None:
    from vicp.core.analysis_tools import LABELS, describe_frames

    labels = list(LABELS)
    person_axis = [1.0 if label == "person" else 0.0 for label in labels]
    near_person = [0.9 if label == "person" else 0.4 if label == "nature" else 0.0 for label in labels]
    mixed = [0.5 if label in ("person", "nature", "city", "food") else 0.0 for label in labels]
    embedder = _SemanticFakeEmbedder(
        {
            "person.jpg": person_axis,
            "near.jpg": near_person,
            "mixed.jpg": mixed,
            "negative.jpg": [-1.0] * len(labels),
        }
    )
    frames = describe_frames(["person.jpg", "near.jpg", "mixed.jpg", "negative.jpg", "sunset_beach_001.jpg"], embedder)
    by_path = {frame["path"]: frame for frame in frames}

    assert by_path["person.jpg"]["tags"] == ["person"]
    assert by_path["near.jpg"]["tags"] == ["person", "nature"]
    mixed_tags = by_path["mixed.jpg"]["tags"]
    assert len(mixed_tags) == 3  # capped at _MAX_TAGS
    assert set(mixed_tags) <= {"city", "food", "nature", "person"}
    assert mixed_tags == sorted(mixed_tags)  # equal scores tie-break by label
    assert len(by_path["negative.jpg"]["tags"]) == 1  # all below threshold: best label kept
    assert by_path["sunset_beach_001.jpg"]["tags"] == ["sunset", "beach"]  # filename fallback
    assert by_path["sunset_beach_001.jpg"]["vector_summary"] == {"dim": 0, "norm": 0.0, "mean": 0.0}

    summary = by_path["person.jpg"]["vector_summary"]
    assert summary["dim"] == len(labels)
    assert summary["norm"] == pytest.approx(1.0)
    assert summary["mean"] == pytest.approx(1.0 / len(labels))
    # Label prompts are embedded lazily through the embedder, once per call.
    assert embedder.text_calls == list(LABELS.values())


def test_analysis_describe_frames_resolves_clip_lazily(monkeypatch: pytest.MonkeyPatch) -> None:
    from vicp.core import analysis_tools

    labels = list(analysis_tools.LABELS)

    class _AvailableClip(_SemanticFakeEmbedder):
        def __init__(self) -> None:
            super().__init__({"person.jpg": [1.0 if label == "person" else 0.0 for label in labels]})

        @staticmethod
        def available() -> bool:
            return True

    monkeypatch.setattr(analysis_tools, "ClipEmbedder", _AvailableClip)
    frames = analysis_tools.describe_frames(["person.jpg"])
    assert frames[0]["tags"] == ["person"]


def test_analysis_describe_frames_without_embedder(monkeypatch: pytest.MonkeyPatch) -> None:
    from vicp.core.analysis_tools import build_index, describe_frames
    from vicp.core.corpus import embedder as embedder_mod

    monkeypatch.setattr(embedder_mod, "_module_available", lambda name: False)
    monkeypatch.setattr(embedder_mod, "transformers_available", lambda: False)
    with pytest.raises(RuntimeError, match="open_clip"):
        describe_frames(["frame.jpg"])
    with pytest.raises(RuntimeError, match="open_clip"):
        build_index(["frame.jpg"])


class FakeEmbedder(_SemanticFakeEmbedder):
    """Caption-path fake embedder: the semantic fake, under the caption tests' name."""


@pytest.fixture
def no_blip(monkeypatch: pytest.MonkeyPatch) -> None:
    """Force the deterministic fallback: the local BLIP model is never attempted."""
    from vicp.core import analysis_tools

    monkeypatch.setattr(analysis_tools, "transformers_available", lambda: False)


def _solid_image(path: Path, rgb: tuple[int, int, int]) -> str:
    """Write a solid-colour PNG and return its path (real media, never a mock)."""
    from PIL import Image

    Image.new("RGB", (8, 8), rgb).save(path)
    return str(path)


@pytest.mark.usefixtures("no_blip")
def test_analysis_caption_frame_fallback_is_deterministic(tmp_path: Path) -> None:
    from vicp.core.analysis_tools import LABELS, caption_frame

    labels = list(LABELS)
    person_axis = [1.0 if label == "person" else 0.0 for label in labels]
    red = _solid_image(tmp_path / "red.png", (220, 30, 30))
    embedder = FakeEmbedder({red: person_axis})

    caption = caption_frame(red, embedder)
    assert caption == caption_frame(red, embedder)
    assert "red" in caption
    assert "person" in caption


@pytest.mark.usefixtures("no_blip")
def test_analysis_caption_frame_brightness_word(tmp_path: Path) -> None:
    from vicp.core.analysis_tools import LABELS, caption_frame

    action_axis = [1.0] + [0.0] * (len(LABELS) - 1)
    dark = _solid_image(tmp_path / "dark.png", (0, 0, 0))
    bright = _solid_image(tmp_path / "bright.png", (255, 255, 255))
    embedder = FakeEmbedder({dark: action_axis, bright: action_axis})

    dark_caption = caption_frame(dark, embedder)
    bright_caption = caption_frame(bright, embedder)
    assert dark_caption.startswith("dark ") and "black" in dark_caption
    assert bright_caption.startswith("bright ") and "white" in bright_caption


@pytest.mark.usefixtures("no_blip")
def test_analysis_caption_frames_order_empty_and_missing(tmp_path: Path) -> None:
    from vicp.core.analysis_tools import LABELS, caption_frames

    person_axis = [1.0 if label == "person" else 0.0 for label in LABELS]
    blue = _solid_image(tmp_path / "blue.png", (20, 40, 220))
    missing = str(tmp_path / "missing.png")

    result = caption_frames([blue, missing], FakeEmbedder({blue: person_axis}))
    assert [item["path"] for item in result] == [blue, missing]
    assert "blue" in result[0]["caption"]
    assert result[1]["caption"] == ""
    assert caption_frames([]) == []


@pytest.mark.usefixtures("no_blip")
def test_analysis_caption_frame_without_embedder_uses_filename(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from vicp.core import analysis_tools
    from vicp.core.corpus import embedder as embedder_mod

    monkeypatch.setattr(embedder_mod, "_module_available", lambda name: False)
    monkeypatch.setattr(embedder_mod, "transformers_available", lambda: False)

    sunset = _solid_image(tmp_path / "sunset_beach.png", (10, 10, 10))
    caption = analysis_tools.caption_frame(sunset)
    assert "sunset" in caption and "beach" in caption

    anonymous = _solid_image(tmp_path / "x.png", (10, 10, 10))
    assert analysis_tools.caption_frame(anonymous).endswith("an unknown scene")


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        ({"ok": True, "result": [{"generated_text": " a red square "}]}, "a red square"),
        ({"ok": False, "result": [{"generated_text": "ignored"}]}, None),
        ({"ok": True}, None),
        ({"ok": True, "result": []}, None),
        ({"ok": True, "result": ["not-a-dict"]}, None),
        ({"ok": True, "result": [{"generated_text": 5}]}, None),
        ({"ok": True, "result": [{"generated_text": "  "}]}, None),
    ],
)
def test_analysis_caption_frame_local_blip(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    result: dict[str, object],
    expected: str | None,
) -> None:
    from vicp.core import analysis_tools
    from vicp.core.analysis_tools import LABELS

    red = _solid_image(tmp_path / "red.png", (220, 30, 30))
    person_axis = [1.0 if label == "person" else 0.0 for label in LABELS]

    class _FakeLocalAI:
        def run(self, capability: str, path: str) -> dict[str, object]:
            assert capability == "image_to_text"
            return result

    monkeypatch.setattr(analysis_tools, "transformers_available", lambda: True)
    monkeypatch.setattr(analysis_tools, "LocalAI", _FakeLocalAI)

    caption = analysis_tools.caption_frame(red, FakeEmbedder({red: person_axis}))
    if expected is not None:
        assert caption == expected
    else:
        assert "red" in caption and "person" in caption


def test_color_scopes() -> None:
    import tempfile
    from pathlib import Path

    from PIL import Image

    from vicp.core.color_scopes import apply_curve, curve_lut, histogram, vectorscope, waveform

    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "img.png"
        Image.new("RGB", (16, 8), (128, 64, 32)).save(src)
        h = histogram(str(src))
        assert len(h.bins) == 256
        assert sum(h.red) == 16 * 8
        w = waveform(str(src))
        assert len(w.data) == 256
        v = vectorscope(str(src))
        assert len(v.data) == 256
        lut = curve_lut([(0.0, 0.0), (1.0, 1.0)])
        assert lut[0] == 0 and lut[-1] == 255
        out = Path(d) / "out.png"
        r = apply_curve(str(src), str(out), [(0.0, 0.0), (1.0, 1.0)])
        assert r["ok"] is True and out.exists()


def test_onnx_runner_registry() -> None:
    from vicp.core.enhance import available_models, model_info
    from vicp.core.enhance.onnx_runner import ENHANCE_MODELS, hf_available, onnx_available

    assert "realesrgan_x2" in available_models()
    info = model_info("realesrgan_x2")
    assert info is not None and info["scale"] == 2
    assert model_info("nope") is None
    assert ENHANCE_MODELS["u2net"].input_size == 320
    assert isinstance(onnx_available(), bool)
    assert isinstance(hf_available(), bool)


def test_polish_pipeline_handlers() -> None:
    from vicp.core.pipelines.checkpoint import Checkpoint
    from vicp.core.pipelines.handlers import POLISH_HANDLERS, audio_mix_handler, reframe_handler, silence_cut_handler

    cp = Checkpoint(stage="audio_mix")
    r = audio_mix_handler(cp)
    assert r.ok is True
    assert "amix" in cp.data["audio_mix"]["filter"]

    cp2 = Checkpoint(stage="silence_cut")
    cp2.data["silence_intervals"] = [{"start": 1.0, "end": 2.0}]
    cp2.data["duration_s"] = 5.0
    r2 = silence_cut_handler(cp2)
    assert r2.ok is True
    assert cp2.data["silence_cut"]["kept_ranges"] == [(0.0, 1.0), (2.0, 5.0)]

    cp3 = Checkpoint(stage="reframe")
    r3 = reframe_handler(cp3)
    assert r3.ok is True
    assert "crop=" in cp3.data["reframe"]["ffmpeg_crop"]
    assert set(POLISH_HANDLERS) == {"audio_mix", "silence_cut", "reframe"}


def test_polish_pipeline_manifest() -> None:
    from pathlib import Path

    from vicp.core.pipelines.manifest import load_manifest

    m = load_manifest(Path("pipeline_defs/polish.yaml"))
    assert m.name == "polish"
    assert [s.name for s in m.stages] == ["audio_mix", "silence_cut", "reframe"]


def test_finish_missing_input() -> None:
    from vicp.core.media.finish import apply_audio_mix, apply_reframe, apply_silence_cut

    assert apply_reframe("/nonexistent.mp4", "/tmp/o.mp4", "crop=1:1:0:0")["ok"] is False
    assert apply_silence_cut("/nonexistent.mp4", "/tmp/o.mp4", [])["ok"] is False
    assert apply_audio_mix("/nonexistent.mp4", [], "/tmp/o.mp4")["ok"] is False


def test_scene_detect_missing() -> None:
    from vicp.core.scene_detect import detect_scenes

    r = detect_scenes("/nonexistent.mp4")
    assert r.count == 0
    assert r.threshold == 0.3


def test_audio_analysis_missing() -> None:
    from vicp.core.audio_analysis import analyze_audio

    r = analyze_audio("/nonexistent.wav")
    assert r.ok is False
    assert r.errors


def test_stock_search_plan() -> None:
    from vicp.core.stock_search import plan_search, search_sources

    results = plan_search("black holes", "video")
    assert len(results) >= 10
    assert all(r.query == "black holes" for r in results)
    assert any(r.source == "nasa" for r in results)
    assert "pexels" in search_sources("video")
    subset = plan_search("x", "video", sources=["nasa"])
    assert len(subset) == 1


def test_pacing_analysis() -> None:
    from vicp.core.pacing import analyze_pacing

    r = analyze_pacing([2.0, 3.0, 4.0])
    assert r.shots == 3
    assert r.total_s == 9.0
    assert r.rhythm == "medium"
    assert analyze_pacing([]).rhythm == "unknown"
    fast = analyze_pacing([0.5, 0.5])
    assert fast.rhythm == "fast"
    slow = analyze_pacing([25.0])
    assert slow.rhythm == "slow"
    assert slow.issues


def test_timeline_edit_operations() -> None:
    from vicp.core.schemas import AudioTrack, Layer, TextSource, Timeline
    from vicp.core.timeline_edit import (
        add_fade,
        append_audio,
        reorder,
        set_audio_gain,
        set_enabled,
        split,
        summary,
        trim,
    )

    tl = Timeline(
        fps=30,
        width=320,
        height=180,
        duration_f=90,
        layers=[
            Layer(id="a", start_f=0, end_f=30, source=TextSource(text="A")),
            Layer(id="b", start_f=10, end_f=40, source=TextSource(text="B")),
        ],
        audio=[AudioTrack(asset="vo.wav", role="voice")],
    )
    t = trim(tl, "a", 5, 20)
    assert t.layers[0].start_f == 5 and t.layers[0].end_f == 20
    s = split(tl, "a", 15)
    assert [layer.id for layer in s.layers] == ["a", "a_b", "b"]
    r = reorder(tl, ["b", "a"])
    assert [layer.id for layer in r.layers] == ["b", "a"]
    d = set_enabled(tl, "a", False)
    assert d.layers[0].z < 0
    g = set_audio_gain(tl, 0, -6.0)
    assert g.audio[0].volume_db == -6.0
    f = add_fade(tl, 0, 0.5, 1.0)
    assert f.audio[0].fade_in_s == 0.5
    a = append_audio(tl, AudioTrack(asset="music.wav", role="music"))
    assert len(a.audio) == 2
    assert summary(tl)["duration_f"] == 90


def test_timeline_scenes() -> None:
    from vicp.core.schemas import Layer, TextSource, Timeline, TimelineScene
    from vicp.core.timeline_edit import derived_scenes, scene_ranges, summary

    tl = Timeline(
        fps=30,
        width=320,
        height=180,
        duration_f=300,
        layers=[
            Layer(id="a", start_f=0, end_f=60, source=TextSource(text="A")),
            Layer(id="b", start_f=50, end_f=90, source=TextSource(text="B")),  # overlaps a
            Layer(id="c", start_f=120, end_f=150, source=TextSource(text="C")),  # exactly 1 s after b
            Layer(id="d", start_f=200, end_f=240, source=TextSource(text="D")),  # more than 1 s after c
        ],
    )
    assert [(s.start_f, s.end_f) for s in derived_scenes(tl)] == [(0, 150), (200, 240)]
    assert [(s.start_f, s.end_f) for s in derived_scenes(tl, gap_s=0.5)] == [(0, 90), (120, 150), (200, 240)]
    assert scene_ranges(tl) == [(0, 150), (200, 240)]
    assert summary(tl)["scene_count"] == 2
    # Explicit scenes win over the derived ones.
    explicit = tl.model_copy(update={"scenes": [TimelineScene(0, 100, "hook"), TimelineScene(100, 300, "body")]})
    assert derived_scenes(explicit) == [TimelineScene(0, 100, "hook"), TimelineScene(100, 300, "body")]
    assert scene_ranges(explicit) == [(0, 100), (100, 300)]
    # Layer activity is clamped to the timeline; no layers means no scenes.
    over = Timeline(duration_f=100, layers=[Layer(id="x", start_f=50, end_f=500, source=TextSource(text="X"))])
    assert scene_ranges(over) == [(50, 100)]
    assert derived_scenes(Timeline(duration_f=10)) == []


def test_image_metrics() -> None:
    import tempfile
    from pathlib import Path

    from PIL import Image

    from vicp.core.image_metrics import analyze_image

    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "img.png"
        Image.new("RGB", (32, 24), (128, 128, 128)).save(p)
        m = analyze_image(str(p))
        assert m.width == 32 and m.height == 24
        assert 120 <= m.brightness <= 136
        assert "low contrast" in m.issues


def test_beat_detection_missing_and_silent(tmp_path) -> None:
    from vicp.core.beats import detect_beats, nearest_beat

    assert detect_beats("/nonexistent.wav").bpm == 0.0
    assert nearest_beat([1.0, 2.0], 1.4) == 1.0
    # silent wav -> no beats
    import wave

    p = tmp_path / "silent.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\x00\x00" * 8000)
    assert detect_beats(str(p)).bpm == 0.0


def test_subtitle_sync() -> None:
    from vicp.core.subtitle_sync import Cue, check_sync

    cues = [Cue(0.0, 1.0, "hello"), Cue(1.0, 2.0, "world")]
    r = check_sync(cues)
    assert r.cues == 2 and r.ok is True
    bad = [Cue(0.0, 0.2, "too short"), Cue(0.1, 1.0, "overlap")]
    r2 = check_sync(bad)
    assert r2.ok is False
    assert r2.overlaps
    assert r2.too_short


def test_transcript_parse_srt_vtt() -> None:
    from vicp.core.transcript import parse_transcript, to_srt, to_words

    srt = "1\n00:00:01,000 --> 00:00:03,000\nHello world\n\n2\n00:00:04,500 --> 00:00:06,000\nSecond cue\n"
    cues = parse_transcript(srt)
    assert len(cues) == 2
    assert cues[0].start_s == 1.0 and cues[0].end_s == 3.0
    assert len(cues[0].words) == 2
    assert len(to_words(cues)) == 4
    vtt = "WEBVTT\n\n00:01.000 --> 00:02.000\nHi there\n"
    v2 = parse_transcript(vtt)
    assert len(v2) == 1 and v2[0].text == "Hi there"
    out = to_srt(cues)
    assert "00:00:01,000 --> 00:00:03,000" in out
    assert parse_transcript("") == []


def test_character_artifacts() -> None:
    from vicp.core.character import (
        Action,
        ActionTimeline,
        CharacterDesign,
        Pose,
        PoseLibrary,
        RigPart,
        RigPlan,
        build_character_bundle,
    )

    design = CharacterDesign(id="c1", name="Hero", palette=["#fff", "#000"])
    rig = RigPlan(character_id="c1", parts=[RigPart("root"), RigPart("arm", parent="root")])
    poses = PoseLibrary(character_id="c1", poses=[Pose("idle"), Pose("wave", {"arm": 30.0})])
    timeline = ActionTimeline(character_id="c1", actions=[Action("idle", 0, 30), Action("wave", 30, 60)])
    bundle = build_character_bundle(design, rig, poses, timeline)
    assert bundle["ok"] is True
    assert poses.get("wave") is not None
    bad_rig = RigPlan(character_id="c1", parts=[RigPart("arm", parent="missing")])
    assert bad_rig.validate()
    bad_tl = ActionTimeline(character_id="c1", actions=[Action("x", 10, 10)])
    assert bad_tl.validate()


def test_provider_contracts() -> None:
    from vicp.core.provider_contracts import cheapest, contracts_for, get_contract, list_contracts, to_dict

    assert "fal" in list_contracts()
    c = get_contract("elevenlabs")
    assert c is not None and "tts" in c.capabilities
    assert get_contract("nope") is None
    assert contracts_for("video_gen")
    free = cheapest("stock")
    assert free is not None and free.requires_key is False
    d = to_dict(get_contract("fal"))
    assert d["provider"] == "fal" and d["models"]


@pytest.fixture
def contract_catalog() -> Iterator[None]:
    """Restore the module-level contract table after a test mutates it with refresh()."""
    from vicp.core.provider_contracts import CONTRACTS

    saved = dict(CONTRACTS)
    try:
        yield
    finally:
        CONTRACTS.clear()
        CONTRACTS.update(saved)


def test_provider_contracts_refresh_merges_catalog(contract_catalog: None) -> None:
    assert contract_catalog is None  # fixture restores CONTRACTS afterwards
    from vicp.core.provider_contracts import get_contract, refresh

    source = {
        "providers": {
            "fal": {
                "models": {
                    "fal-ai/kling-video": {"unit_price_usd": 0.07, "capabilities": ["video_gen"]},
                    "fal-ai/new-model": {"unit_price_usd": 0.5, "capabilities": ["tts"]},
                }
            },
            "brand-new": {"models": {"bn-tts": {"unit_price_usd": 0.02, "capabilities": ["tts"]}}},
        }
    }
    report = refresh(source)
    assert report == {"providers": 2, "models_added": 2, "models_updated": 1, "errors": []}

    fal = get_contract("fal")
    assert fal is not None
    prices = {m.id: m.cost_per_unit for m in fal.models}
    assert prices["fal-ai/kling-video"] == 0.07  # existing price updated
    assert prices["fal-ai/flux/schnell"] == 0.003  # absent from source, kept
    assert prices["fal-ai/new-model"] == 0.5
    assert fal.display_name == "fal.ai" and fal.base_url == "https://fal.run"  # metadata untouched

    new = get_contract("brand-new")
    assert new is not None
    assert new.display_name == "brand-new" and new.requires_key is False
    assert new.capabilities == ("tts",)
    assert [m.id for m in new.models] == ["bn-tts"]


def test_provider_contracts_refresh_rejects_invalid_entries(contract_catalog: None) -> None:
    assert contract_catalog is None  # fixture restores CONTRACTS afterwards
    from vicp.core.provider_contracts import get_contract, refresh

    before = get_contract("fal")
    report = refresh(
        {
            "providers": {
                "fal": {
                    "models": {
                        "negative": {"unit_price_usd": -0.01, "capabilities": ["video_gen"]},
                        "not-finite": {"unit_price_usd": float("nan"), "capabilities": ["video_gen"]},
                        "unknown-cap": {"unit_price_usd": 1.0, "capabilities": ["teleport"]},
                        "no-caps": {"unit_price_usd": 1.0, "capabilities": []},
                        "text-price": {"unit_price_usd": "1.0", "capabilities": ["video_gen"]},
                        "bool-price": {"unit_price_usd": True, "capabilities": ["video_gen"]},
                    }
                }
            }
        }
    )
    assert report["providers"] == 1
    assert report["models_added"] == 0 and report["models_updated"] == 0
    assert len(report["errors"]) == 6
    assert any("finite" in error for error in report["errors"])
    assert any("unknown capability" in error for error in report["errors"])
    assert get_contract("fal") == before  # nothing invalid was applied

    bad_shape = refresh({"providers": {"fal": {"models": []}}})
    assert bad_shape["providers"] == 0 and bad_shape["errors"]
    assert refresh({})["errors"] == ["catalog: 'providers' must be an object"]


def test_provider_contracts_catalog_round_trip(contract_catalog: None) -> None:
    assert contract_catalog is None  # fixture restores CONTRACTS afterwards
    from vicp.core.provider_contracts import CONTRACTS, refresh, to_catalog

    catalog = to_catalog()
    assert set(catalog["providers"]) == set(CONTRACTS)
    report = refresh(catalog)
    assert report == {"providers": len(CONTRACTS), "models_added": 0, "models_updated": 0, "errors": []}
    assert to_catalog() == catalog


def test_provider_contracts_load_catalog(tmp_path: Path) -> None:
    from vicp.core.provider_contracts import load_catalog

    good = tmp_path / "catalog.json"
    good.write_text(json.dumps({"providers": {"fal": {"models": {}}}}), encoding="utf-8")
    assert load_catalog(str(good))["providers"] == {"fal": {"models": {}}}

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        load_catalog(str(bad_json))

    not_object = tmp_path / "list.json"
    not_object.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        load_catalog(str(not_object))

    no_providers = tmp_path / "empty.json"
    no_providers.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="providers"):
        load_catalog(str(no_providers))

    with pytest.raises(ValueError, match="cannot read"):
        load_catalog(str(tmp_path / "missing.json"))


def test_gpu_detection() -> None:
    from vicp.core.gpu import GpuInfo, detect_gpu, runnable_models, summary

    info = detect_gpu()
    assert isinstance(info, GpuInfo)
    assert info.backend in {"cuda", "mps", "rocm", "none"}
    fake = GpuInfo(available=True, backend="cuda", name="Fake", vram_gb=24.0)
    models = runnable_models(fake)
    assert any(m.model == "wan-2.2" for m in models)
    assert runnable_models(GpuInfo(available=False)) == []
    s = summary(fake)
    assert s["available"] is True and s["vram_gb"] == 24.0


def test_avatar_bundle() -> None:
    from vicp.core.avatar import Avatar, AvatarScene, LipSyncPlan, build_avatar_bundle, estimate_duration_s

    avatar = Avatar(id="a1", provider="heygen", voice_id="v1")
    plan = LipSyncPlan(avatar_id="a1", audio_asset="vo.wav", start_f=0, end_f=90)
    bundle = build_avatar_bundle([AvatarScene(avatar=avatar, lip_sync=plan)])
    assert bundle["ok"] is True
    assert estimate_duration_s(plan) == 3.0
    bad = LipSyncPlan(avatar_id="", audio_asset="", start_f=5, end_f=5)
    assert bad.validate()


def test_stock_fetch_validation() -> None:
    from vicp.core.stock_fetch import _validate_url, download

    assert _validate_url("https://example.com/x") == "https://example.com/x"
    try:
        _validate_url("file:///etc/passwd")
    except ValueError:
        pass
    else:
        raise AssertionError("file scheme should be rejected")
    r = download("file:///etc/passwd", "/tmp/should-not-exist")
    assert r["ok"] is False


def test_stock_live_toggle(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import httpx

    from vicp.core.stock_fetch import LIVE_ENV, download, live_enabled, nasa_search, search_all

    monkeypatch.delenv(LIVE_ENV, raising=False)
    assert live_enabled() is False
    assert live_enabled({LIVE_ENV: "1"}) is True
    assert live_enabled({LIVE_ENV: "YES"}) is True
    assert live_enabled({LIVE_ENV: "0"}) is False
    calls: list[httpx.Request] = []
    transport = httpx.MockTransport(lambda request: calls.append(request) or httpx.Response(200, json={}))
    assert nasa_search("ocean", 2, transport=transport) == []
    assert search_all("ocean", 2) == []
    refused = download("https://example.com/x.bin", tmp_path / "x.bin", transport=transport)
    assert refused["ok"] is False
    assert LIVE_ENV in refused["error"]
    assert not (tmp_path / "x.bin").exists()
    assert download("https://", tmp_path / "y.bin")["ok"] is False
    assert calls == []


def test_stock_nasa_wikimedia_search(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    from vicp.core.stock_fetch import LIVE_ENV, nasa_search, wikimedia_search

    monkeypatch.setenv(LIVE_ENV, "1")

    nasa = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            json={
                "collection": {
                    "items": [
                        {"data": [{"title": "Earth"}], "links": [{"href": "https://images.example/earth.jpg"}]},
                        {"data": [{"title": "Moon"}]},
                    ]
                }
            },
        )
    )
    hits = nasa_search("earth", 2, transport=nasa)
    assert [h.title for h in hits] == ["Earth", "Moon"]
    assert hits[0].thumb == "https://images.example/earth.jpg"
    assert hits[0].license == "Public Domain"
    assert hits[1].url == ""

    wiki = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            json={
                "query": {
                    "pages": {
                        "1": {
                            "title": "File:Moon.jpg",
                            "imageinfo": [
                                {
                                    "url": "https://commons.example/moon.jpg",
                                    "thumburl": "https://commons.example/moon-thumb.jpg",
                                    "extmetadata": {"LicenseShortName": {"value": "CC0"}},
                                }
                            ],
                        },
                        "2": {"title": "File:Empty.svg"},
                    }
                }
            },
        )
    )
    whits = wikimedia_search("moon", transport=wiki)
    assert [h.title for h in whits] == ["File:Moon.jpg", "File:Empty.svg"]
    assert whits[0].license == "CC0"
    assert whits[0].thumb == "https://commons.example/moon-thumb.jpg"
    assert whits[1].url == ""


def test_stock_openverse_search(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    from vicp.core.stock_fetch import LIVE_ENV, openverse_search

    monkeypatch.setenv(LIVE_ENV, "1")

    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["ua"] = request.headers.get("user-agent", "")
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": "Ocean",
                        "url": "https://cdn.example/o.jpg",
                        "thumbnail": "https://cdn.example/o-thumb.jpg",
                        "license": "by-sa",
                        "license_version": "4.0",
                        "creator": "Ana",
                        "provider": "flickr",
                        "foreign_landing_url": "https://flickr.example/o",
                    },
                    {"title": "Dots", "url": "", "license": "cc0", "license_version": "1.0"},
                ]
            },
        )

    hits = openverse_search("ocean waves", 5, transport=httpx.MockTransport(handler))
    assert "/v1/images/" in seen["url"]
    assert "q=ocean+waves" in seen["url"]
    assert seen["ua"].startswith("vicp/")
    assert [h.title for h in hits] == ["Ocean", "Dots"]
    assert hits[0].source == "openverse"
    assert hits[0].url == "https://cdn.example/o.jpg"
    assert hits[0].thumb == "https://cdn.example/o-thumb.jpg"
    assert hits[0].license == "CC BY-SA 4.0"
    assert hits[0].extra["creator"] == "Ana"
    assert hits[1].license == "CC0 1.0"
    assert hits[1].thumb is None
    audio = openverse_search("ocean", 1, "audio", transport=httpx.MockTransport(handler))
    assert "/v1/audio/" in seen["url"]
    assert len(audio) == 1


def test_stock_archive_org_search(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    from vicp.core.stock_fetch import LIVE_ENV, archive_org_search

    monkeypatch.setenv(LIVE_ENV, "1")

    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["q"] = request.url.params["q"]
        return httpx.Response(
            200,
            json={
                "response": {
                    "docs": [
                        {
                            "identifier": "item1",
                            "title": "Old Film",
                            "licenseurl": "https://creativecommons.org/publicdomain/mark/1.0/",
                        },
                        {"title": "No id"},
                        {"identifier": "item2", "title": ""},
                    ]
                }
            },
        )

    hits = archive_org_search("train", 3, transport=httpx.MockTransport(handler))
    assert "advancedsearch.php" in seen["url"]
    assert seen["q"] == "train AND mediatype:movies"
    assert [h.extra["identifier"] for h in hits] == ["item1", "item2"]
    assert hits[0].url == "https://archive.org/details/item1"
    assert hits[0].thumb == "https://archive.org/services/img/item1"
    assert hits[0].license.startswith("https://creativecommons")
    assert hits[1].title == "item2"
    assert hits[1].license == "Various (PD/CC)"
    archive_org_search("train", 1, "audio", transport=httpx.MockTransport(handler))
    assert seen["q"] == "train AND mediatype:audio"


def test_stock_search_empty_and_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    from vicp.core.stock_fetch import LIVE_ENV, archive_org_search, nasa_search, openverse_search, wikimedia_search

    monkeypatch.setenv(LIVE_ENV, "1")

    empty = httpx.MockTransport(lambda request: httpx.Response(200, json={}))
    assert nasa_search("x", transport=empty) == []
    assert wikimedia_search("x", transport=empty) == []
    assert openverse_search("x", transport=empty) == []
    assert archive_org_search("x", transport=empty) == []
    failing = httpx.MockTransport(lambda request: httpx.Response(503, text="unavailable"))
    assert nasa_search("x", transport=failing) == []
    assert openverse_search("x", transport=failing) == []
    assert archive_org_search("x", transport=failing) == []
    not_json = httpx.MockTransport(lambda request: httpx.Response(200, text="<html>"))
    assert wikimedia_search("x", transport=not_json) == []


def test_stock_download_transport(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import httpx

    from vicp.core.stock_fetch import LIVE_ENV, download

    monkeypatch.setenv(LIVE_ENV, "1")
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["ua"] = request.headers.get("user-agent", "")
        return httpx.Response(200, content=b"x" * 4096)

    transport = httpx.MockTransport(handler)
    ok = download("https://example.com/a.bin", tmp_path / "a.bin", transport=transport)
    assert ok == {"ok": True, "path": str(tmp_path / "a.bin"), "bytes": 4096}
    assert (tmp_path / "a.bin").read_bytes() == b"x" * 4096
    assert seen["ua"].startswith("vicp/")
    capped = download("https://example.com/b.bin", tmp_path / "b.bin", max_bytes=1024, transport=transport)
    assert capped == {"ok": False, "error": "size cap exceeded"}
    assert not (tmp_path / "b.bin").exists()
    failing = httpx.MockTransport(lambda request: httpx.Response(500, text="boom"))
    err = download("https://example.com/c.bin", tmp_path / "c.bin", transport=failing)
    assert err["ok"] is False
    assert not (tmp_path / "c.bin").exists()


def test_stock_archive_org_fetch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import httpx

    from vicp.core.stock_fetch import LIVE_ENV, archive_org_fetch, archive_org_files

    monkeypatch.setenv(LIVE_ENV, "1")
    files = [
        "junk",
        {"name": "cover.jpg", "private": "true", "size": "10"},
        {"name": "notes.txt", "size": "10"},
        {"name": "movie.mpg", "size": "12"},
        {"name": "movie.mp4", "size": "4"},
    ]
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if "/metadata/" in str(request.url):
            return httpx.Response(200, json={"files": files})
        return httpx.Response(200, content=b"data")

    transport = httpx.MockTransport(handler)
    listed = archive_org_files("item1", transport=transport)
    assert [f["name"] for f in listed] == ["cover.jpg", "notes.txt", "movie.mpg", "movie.mp4"]
    result = archive_org_fetch("item1", tmp_path / "movie.mp4", transport=transport)
    assert result["ok"] is True
    assert result["bytes"] == 4
    assert seen[-1] == "https://archive.org/download/item1/movie.mp4"

    big = httpx.MockTransport(
        lambda request: httpx.Response(200, json={"files": [{"name": "movie.mp4", "size": "999999"}]})
    )
    capped = archive_org_fetch("item1", tmp_path / "big.mp4", max_bytes=10, transport=big)
    assert capped == {"ok": False, "error": "size cap exceeded"}

    none = httpx.MockTransport(lambda request: httpx.Response(200, json={"files": [{"name": "notes.txt"}]}))
    no_media = archive_org_fetch("item1", tmp_path / "none.bin", transport=none)
    assert no_media == {"ok": False, "error": "no downloadable media file"}

    down = httpx.MockTransport(lambda request: httpx.Response(503, text="unavailable"))
    unavailable = archive_org_fetch("item1", tmp_path / "down.bin", transport=down)
    assert unavailable == {"ok": False, "error": "no downloadable media file"}


def test_stock_loc_met_live_toggle(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import httpx

    from vicp.core.stock_fetch import LIVE_ENV, loc_fetch, loc_search, met_fetch, met_search

    monkeypatch.delenv(LIVE_ENV, raising=False)
    calls: list[httpx.Request] = []
    transport = httpx.MockTransport(lambda request: calls.append(request) or httpx.Response(200, json={}))
    assert loc_search("ocean", 2, transport=transport) == []
    assert met_search("ocean", 2, transport=transport) == []
    assert loc_fetch("123", tmp_path / "a.jpg", transport=transport)["ok"] is False
    assert met_fetch(1, tmp_path / "b.jpg", transport=transport)["ok"] is False
    assert calls == []


def test_stock_loc_search(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    from vicp.core.stock_fetch import LIVE_ENV, loc_search

    monkeypatch.setenv(LIVE_ENV, "1")
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["ua"] = request.headers.get("user-agent", "")
        return httpx.Response(
            200,
            json={
                "pagination": {"of": 4},
                "results": [
                    {
                        "title": "Brooklyn Bridge",
                        "url": "https://www.loc.gov/item/123/",
                        "image_url": ["//cdn.loc.gov/bridge.jpg", "https://tile.loc.gov/bridge.gif"],
                        "original_format": ["photo, print, drawing"],
                    },
                    {"title": "No image", "url": "https://www.loc.gov/item/456/", "image_url": []},
                    {"title": "Single", "id": "https://www.loc.gov/item/789/", "image_url": "//cdn.loc.gov/one.jpg"},
                    "junk",
                    {
                        "title": "Blank",
                        "url": "https://www.loc.gov/item/000/",
                        "image_url": ["", "//cdn.loc.gov/two.jpg"],
                    },
                ],
            },
        )

    hits = loc_search("brooklyn bridge", 5, transport=httpx.MockTransport(handler))
    assert "/photos/?" in seen["url"]
    assert "q=brooklyn+bridge" in seen["url"]
    assert "fo=json" in seen["url"]
    assert "c=5" in seen["url"]
    assert seen["ua"].startswith("vicp/")
    assert [h.title for h in hits] == ["Brooklyn Bridge", "No image", "Single", "Blank"]
    assert hits[0].source == "loc"
    assert hits[0].url == "https://cdn.loc.gov/bridge.jpg"
    assert hits[0].thumb == "https://cdn.loc.gov/bridge.jpg"
    assert hits[0].license == "Public Domain"
    assert hits[0].extra["item_url"] == "https://www.loc.gov/item/123/"
    assert hits[0].extra["original_format"] == ["photo, print, drawing"]
    assert hits[1].url == "https://www.loc.gov/item/456/"
    assert hits[1].thumb is None
    assert hits[2].url == "https://cdn.loc.gov/one.jpg"
    assert hits[2].extra["item_url"] == "https://www.loc.gov/item/789/"
    assert hits[3].url == "https://cdn.loc.gov/two.jpg"
    assert hits[3].thumb == "https://cdn.loc.gov/two.jpg"
    loc_search("trains", 1, "video", transport=httpx.MockTransport(handler))
    assert "/film-and-videos/?" in seen["url"]
    loc_search("jazz", 1, "audio", transport=httpx.MockTransport(handler))
    assert "/search/?" in seen["url"]


def test_stock_met_search(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    from vicp.core.stock_fetch import LIVE_ENV, met_search

    monkeypatch.setenv(LIVE_ENV, "1")
    seen: list[str] = []
    objects = {
        1: {
            "objectID": 1,
            "title": "Sunflowers",
            "primaryImage": "https://img.met/1.jpg",
            "primaryImageSmall": "https://img.met/1-small.jpg",
            "isPublicDomain": True,
            "objectURL": "https://www.met/search/1",
            "artistDisplayName": "Van Gogh",
            "objectDate": "1887",
        },
        2: {
            "objectID": 2,
            "title": "Mask",
            "primaryImage": "",
            "primaryImageSmall": "",
            "isPublicDomain": False,
            "objectURL": "https://www.met/search/2",
        },
    }

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        seen.append(url)
        if "/search?" in url:
            return httpx.Response(200, json={"total": 3, "objectIDs": [1, 2, 999]})
        return httpx.Response(200, json=objects.get(int(url.rsplit("/", 1)[-1]), {}))

    hits = met_search("sunflowers", 3, transport=httpx.MockTransport(handler))
    assert "/public/collection/v1.1/search?" in seen[0]
    assert "q=sunflowers" in seen[0]
    assert "hasImages=true" in seen[0]
    assert "limit=3" in seen[0]
    assert [h.title for h in hits] == ["Sunflowers", "Mask"]
    assert hits[0].source == "met"
    assert hits[0].url == "https://img.met/1.jpg"
    assert hits[0].thumb == "https://img.met/1-small.jpg"
    assert hits[0].license == "Public Domain"
    assert hits[0].extra["artist"] == "Van Gogh"
    assert hits[1].url == "https://www.met/search/2"
    assert hits[1].thumb is None
    assert hits[1].license == "Met Open Access (check rights)"
    assert met_search("sunflowers", 3, "video", transport=httpx.MockTransport(handler)) == []


def test_stock_loc_met_empty_and_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    from vicp.core.stock_fetch import LIVE_ENV, loc_search, met_search

    monkeypatch.setenv(LIVE_ENV, "1")
    empty = httpx.MockTransport(lambda request: httpx.Response(200, json={}))
    assert loc_search("x", transport=empty) == []
    assert met_search("x", transport=empty) == []
    failing = httpx.MockTransport(lambda request: httpx.Response(503, text="unavailable"))
    assert loc_search("x", transport=failing) == []
    assert met_search("x", transport=failing) == []


def test_stock_loc_met_fetch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import httpx

    from vicp.core.stock_fetch import LIVE_ENV, loc_fetch, loc_item_files, met_fetch

    monkeypatch.setenv(LIVE_ENV, "1")
    files = [
        "junk",
        {"url": "https://cdn.loc.gov/notes.txt", "size": "10"},
        {"url": "https://cdn.loc.gov/photo.jpg", "size": "4"},
        {"url": "https://cdn.loc.gov/clip.mp4", "size": "8"},
    ]
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        seen.append(url)
        if "/item/123/?" in url:
            return httpx.Response(
                200,
                json={"resources": ["junk", {"files": [files, {"url": "https://cdn.loc.gov/single.png"}]}]},
            )
        if "/objects/7" in url:
            return httpx.Response(200, json={"objectID": 7, "primaryImage": "https://img.met/7.jpg"})
        return httpx.Response(200, content=b"data")

    transport = httpx.MockTransport(handler)
    listed = loc_item_files("https://www.loc.gov/item/123/", transport=transport)
    assert [f["url"] for f in listed] == [
        "https://cdn.loc.gov/notes.txt",
        "https://cdn.loc.gov/photo.jpg",
        "https://cdn.loc.gov/clip.mp4",
        "https://cdn.loc.gov/single.png",
    ]
    result = loc_fetch("123", tmp_path / "clip.mp4", transport=transport)
    assert result["ok"] is True
    assert result["bytes"] == 4
    assert seen[-1] == "https://cdn.loc.gov/clip.mp4"

    capped = loc_fetch("123", tmp_path / "big.mp4", max_bytes=5, transport=transport)
    assert capped == {"ok": False, "error": "size cap exceeded"}

    met = met_fetch(7, tmp_path / "7.jpg", transport=transport)
    assert met["ok"] is True
    assert met["bytes"] == 4
    met_capped = met_fetch(7, tmp_path / "7b.jpg", max_bytes=2, transport=transport)
    assert met_capped == {"ok": False, "error": "size cap exceeded"}
    assert not (tmp_path / "7b.jpg").exists()

    no_files = httpx.MockTransport(lambda request: httpx.Response(200, json={"resources": []}))
    assert loc_fetch("123", tmp_path / "none.bin", transport=no_files) == {
        "ok": False,
        "error": "no downloadable media file",
    }
    no_image = httpx.MockTransport(lambda request: httpx.Response(200, json={"objectID": 8}))
    assert met_fetch(8, tmp_path / "none.jpg", transport=no_image) == {"ok": False, "error": "no downloadable image"}


def test_stock_esa_search(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    from vicp.core.stock_fetch import LIVE_ENV, esa_search

    monkeypatch.delenv(LIVE_ENV, raising=False)
    calls: list[httpx.Request] = []
    offline = httpx.MockTransport(lambda request: calls.append(request) or httpx.Response(200, json={}))
    assert esa_search("ocean", 2, transport=offline) == []
    assert calls == []

    monkeypatch.setenv(LIVE_ENV, "1")
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["ua"] = request.headers.get("user-agent", "")
        return httpx.Response(
            200,
            json={
                "hits": {
                    "images": {
                        "results": [
                            {
                                "title": "Ocean",
                                "mediaId": "1",
                                "date": "2020",
                                "thumbnail": {"single": {"url": "https://media.esa.int/o.webp"}},
                                "cta": [{"url": "https://media.esa.int/o.jpg?dl"}, {"url": "/media/ocean"}],
                            },
                            {"title": "No links"},
                            "junk",
                        ]
                    },
                    "videos": {"results": [{"title": "Launch", "mediaId": "2", "cta": [{"url": "/media/launch"}]}]},
                }
            },
        )

    transport = httpx.MockTransport(handler)
    hits = esa_search("ocean waves", 3, transport=transport)
    assert "/api/search?" in seen["url"]
    assert "q=ocean+waves" in seen["url"]
    assert "pageSize=3" in seen["url"]
    assert seen["ua"].startswith("vicp/")
    assert [h.title for h in hits] == ["Ocean", "No links"]
    assert hits[0].source == "esa"
    assert hits[0].url == "https://media.esa.int/o.jpg?dl"
    assert hits[0].thumb == "https://media.esa.int/o.webp"
    assert hits[0].license == "ESA terms"
    assert hits[0].extra["page_url"] == "https://www.esa.int/media/ocean"
    assert hits[1].url == ""
    assert hits[1].thumb is None
    videos = esa_search("launch", 1, "video", transport=transport)
    assert [h.title for h in videos] == ["Launch"]
    assert videos[0].url == "https://www.esa.int/media/launch"


def test_stock_dareful_search_and_fetch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import httpx

    from vicp.core.stock_fetch import LIVE_ENV, dareful_fetch, dareful_search

    monkeypatch.setenv(LIVE_ENV, "1")
    seen: list[str] = []
    media = [
        {
            "id": 1,
            "title": {"rendered": "Waves"},
            "source_url": "https://dareful.com/w.mp4",
            "media_type": "file",
            "mime_type": "video/mp4",
            "filesize": 4,
            "media_details": {"sizes": {"medium": {"source_url": "https://dareful.com/w.jpg"}}},
        },
        {
            "id": 2,
            "title": {"rendered": "Plain"},
            "source_url": "https://dareful.com/plain.jpg",
            "media_type": "file",
            "mime_type": "image/jpeg",
        },
        {"id": 3, "title": {"rendered": "No url"}},
        "junk",
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        seen.append(url)
        if url.endswith("w.mp4"):
            return httpx.Response(200, content=b"data")
        if "/media/1" in url:
            return httpx.Response(200, json={"id": 1, "source_url": "https://dareful.com/w.mp4", "filesize": 4})
        if "/media/9" in url:
            return httpx.Response(200, json={"id": 9, "source_url": "https://dareful.com/big.mp4", "filesize": 999})
        if "/media/8" in url:
            return httpx.Response(200, json={"id": 8})
        return httpx.Response(200, json=media)

    transport = httpx.MockTransport(handler)
    hits = dareful_search("waves", 3, transport=transport)
    assert "wp-json/wp/v2/media?" in seen[0]
    assert "search=waves" in seen[0]
    assert "media_type=video" in seen[0]
    assert "per_page=3" in seen[0]
    assert [h.title for h in hits] == ["Waves", "Plain"]
    assert hits[0].source == "dareful"
    assert hits[0].license == "CC0"
    assert hits[0].thumb == "https://dareful.com/w.jpg"
    assert hits[0].extra["mime_type"] == "video/mp4"
    assert hits[1].thumb is None

    result = dareful_fetch(1, tmp_path / "w.mp4", transport=transport)
    assert result["ok"] is True
    assert result["bytes"] == 4
    capped = dareful_fetch(1, tmp_path / "cap.mp4", max_bytes=2, transport=transport)
    assert capped == {"ok": False, "error": "size cap exceeded"}
    assert not (tmp_path / "cap.mp4").exists()
    meta_capped = dareful_fetch(9, tmp_path / "meta.mp4", max_bytes=10, transport=transport)
    assert meta_capped == {"ok": False, "error": "size cap exceeded"}
    assert dareful_fetch(8, tmp_path / "none.bin", transport=transport) == {
        "ok": False,
        "error": "no downloadable media file",
    }


def test_stock_noaa_search(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    from vicp.core.stock_fetch import LIVE_ENV, noaa_search

    monkeypatch.delenv(LIVE_ENV, raising=False)
    calls: list[httpx.Request] = []
    offline = httpx.MockTransport(lambda request: calls.append(request) or httpx.Response(200, json=[]))
    assert noaa_search("coral", 2, transport=offline) == []
    assert calls == []

    monkeypatch.setenv(LIVE_ENV, "1")
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["ua"] = request.headers.get("user-agent", "")
        return httpx.Response(
            200,
            json=[
                {
                    "id": 1,
                    "title": {"rendered": "Coral Reef"},
                    "source_url": "https://oceanexplorer.noaa.gov/uploads/coral.jpg",
                    "media_type": "image",
                    "mime_type": "image/jpeg",
                    "media_details": {
                        "sizes": {"medium": {"source_url": "https://oceanexplorer.noaa.gov/uploads/coral-800.jpg"}}
                    },
                },
                {"id": 2, "title": "Plain", "source_url": "https://oceanexplorer.noaa.gov/uploads/plain.jpg"},
                {"id": 3, "title": {"rendered": "No url"}},
                "junk",
            ],
        )

    transport = httpx.MockTransport(handler)
    hits = noaa_search("coral reef", 3, transport=transport)
    assert seen["url"].startswith("https://oceanexplorer.noaa.gov/wp-json/wp/v2/media?")
    assert "search=coral+reef" in seen["url"]
    assert "per_page=3" in seen["url"]
    assert "media_type=image" in seen["url"]
    assert seen["ua"].startswith("vicp/")
    assert [h.title for h in hits] == ["Coral Reef", "Plain"]
    assert hits[0].source == "noaa"
    assert hits[0].url == "https://oceanexplorer.noaa.gov/uploads/coral.jpg"
    assert hits[0].thumb == "https://oceanexplorer.noaa.gov/uploads/coral-800.jpg"
    assert hits[0].license.startswith("Public Domain")
    assert hits[0].extra["mime_type"] == "image/jpeg"
    assert hits[1].thumb is None
    noaa_search("dive", 1, "video", transport=transport)
    assert "media_type=video" in seen["url"]


def test_stock_noaa_empty_and_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    from vicp.core.stock_fetch import LIVE_ENV, noaa_search

    monkeypatch.setenv(LIVE_ENV, "1")
    empty = httpx.MockTransport(lambda request: httpx.Response(200, json={}))
    assert noaa_search("x", transport=empty) == []
    failing = httpx.MockTransport(lambda request: httpx.Response(503, text="unavailable"))
    assert noaa_search("x", transport=failing) == []
    not_json = httpx.MockTransport(lambda request: httpx.Response(200, text="<html>"))
    assert noaa_search("x", transport=not_json) == []


def test_stock_nara_search(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    from vicp.core.stock_fetch import LIVE_ENV, NARA_ENV, nara_search

    monkeypatch.setenv(LIVE_ENV, "1")
    monkeypatch.delenv(NARA_ENV, raising=False)
    calls: list[httpx.Request] = []
    transport = httpx.MockTransport(lambda request: calls.append(request) or httpx.Response(200, json={}))
    assert nara_search("freedom", 2, transport=transport) == []
    assert calls == []

    monkeypatch.setenv(NARA_ENV, "secret-key")
    monkeypatch.delenv(LIVE_ENV, raising=False)
    assert nara_search("freedom", 2, transport=transport) == []
    assert calls == []

    monkeypatch.setenv(LIVE_ENV, "1")
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["key"] = request.headers.get("x-api-key", "")
        return httpx.Response(
            200,
            json={
                "body": {
                    "hits": {
                        "total": {"value": 3, "relation": "eq"},
                        "hits": [
                            {
                                "_source": {
                                    "record": {
                                        "title": "Constitution",
                                        "naId": 1,
                                        "levelOfDescription": "item",
                                        "digitalObjects": [
                                            {
                                                "objectUrl": "https://catalog.archives.gov/medialz/c.pdf",
                                                "objectType": "PDF",
                                                "objectFileSize": 10,
                                            }
                                        ],
                                    }
                                }
                            },
                            {"_source": {"record": {"title": "No objects", "naId": 2}}},
                            {"_source": {}},
                            "junk",
                        ],
                    }
                }
            },
        )

    hits = nara_search("constitution", 3, transport=httpx.MockTransport(handler))
    assert "/api/v2/records/search?" in seen["url"]
    assert "q=constitution" in seen["url"]
    assert "availableOnline=true" in seen["url"]
    assert "limit=3" in seen["url"]
    assert "typeOfMaterials=Photographs+and+other+Graphic+Materials" in seen["url"]
    assert seen["key"] == "secret-key"
    assert "secret-key" not in seen["url"]
    assert [h.title for h in hits] == ["Constitution", "No objects"]
    assert hits[0].source == "nara"
    assert hits[0].url == "https://catalog.archives.gov/medialz/c.pdf"
    assert hits[0].extra["page_url"] == "https://catalog.archives.gov/id/1"
    assert hits[0].extra["object_type"] == "PDF"
    assert hits[0].license.startswith("Public Domain")
    assert hits[1].url == "https://catalog.archives.gov/id/2"
    nara_search("news", 1, "video", transport=httpx.MockTransport(handler))
    assert "typeOfMaterials=Moving+Images" in seen["url"]


def test_stock_coverr_search(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    from vicp.core.stock_fetch import COVERR_ENV, LIVE_ENV, coverr_search

    monkeypatch.setenv(LIVE_ENV, "1")
    monkeypatch.delenv(COVERR_ENV, raising=False)
    calls: list[httpx.Request] = []
    offline = httpx.MockTransport(lambda request: calls.append(request) or httpx.Response(200, json={}))
    assert coverr_search("city", 2, transport=offline) == []
    assert calls == []

    monkeypatch.setenv(COVERR_ENV, "coverr-key")
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["key"] = request.headers.get("x-api-key", "")
        seen["ua"] = request.headers.get("user-agent", "")
        return httpx.Response(
            200,
            json={
                "hits": [
                    {
                        "id": "abc",
                        "title": "City Sunset",
                        "thumbnail": "https://storage.coverr.co/t/abc",
                        "poster": "https://storage.coverr.co/p/abc",
                        "duration": 12.5,
                        "aspect_ratio": "16:9",
                        "urls": {
                            "mp4": "https://storage.coverr.co/videos/abc",
                            "mp4_download": "https://storage.coverr.co/videos/abc/download",
                        },
                    },
                    {"id": "no-urls"},
                    "junk",
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    hits = coverr_search("city sunset", 3, transport=transport)
    assert seen["url"].startswith("https://api.coverr.co/videos?")
    assert "query=city+sunset" in seen["url"]
    assert "page_size=3" in seen["url"]
    assert "urls=true" in seen["url"]
    assert seen["key"] == "coverr-key"
    assert "coverr-key" not in seen["url"]
    assert seen["ua"].startswith("vicp/")
    assert [h.title for h in hits] == ["City Sunset", ""]
    assert hits[0].source == "coverr"
    assert hits[0].url == "https://storage.coverr.co/videos/abc/download"
    assert hits[0].thumb == "https://storage.coverr.co/t/abc"
    assert hits[0].license == "Coverr License"
    assert hits[0].extra["aspect_ratio"] == "16:9"
    assert hits[1].url == ""
    assert hits[1].thumb is None
    coverr_search("lofi", 2, "audio", transport=transport)
    assert "/audios?" in seen["url"]
    assert "urls=true" not in seen["url"]
    assert coverr_search("x", 2, "image", transport=transport) == []


def test_stock_pond5_search(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    from vicp.core.stock_fetch import LIVE_ENV, POND5_ENV, pond5_search

    monkeypatch.setenv(LIVE_ENV, "1")
    monkeypatch.delenv(POND5_ENV, raising=False)
    calls: list[httpx.Request] = []
    offline = httpx.MockTransport(lambda request: calls.append(request) or httpx.Response(200, json={}))
    assert pond5_search("ocean", 2, transport=offline) == []
    assert calls == []

    monkeypatch.setenv(POND5_ENV, "pond5-key")
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization", "")
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "id": "123",
                        "t": "Ocean Waves",
                        "v": "https://videos.pond5.com/ocean_main_l.mp4",
                        "ic": "https://images.pond5.com/ocean_iconm.jpeg",
                        "dur": 5200,
                        "kw": "ocean waves",
                        "an": "Artist",
                    },
                    {"id": "", "t": "No id"},
                    {"id": "456", "n": "Legacy shape"},
                    "junk",
                ]
            },
        )

    hits = pond5_search("ocean", 3, transport=httpx.MockTransport(handler))
    assert seen["url"].startswith("https://www.pond5.com/api/v2/search?")
    assert "kw=ocean" in seen["url"]
    assert "mt=footage" in seen["url"]
    assert "ps=3" in seen["url"]
    assert seen["auth"] == "Bearer pond5-key"
    assert "pond5-key" not in seen["url"]
    assert [h.title for h in hits] == ["Ocean Waves", "Legacy shape"]
    assert hits[0].source == "pond5"
    assert hits[0].url == "https://videos.pond5.com/ocean_main_l.mp4"
    assert hits[0].thumb == "https://images.pond5.com/ocean_iconm.jpeg"
    assert hits[0].license == "Pond5 License"
    assert hits[0].extra["page_url"] == "https://www.pond5.com/stock-footage/123"
    assert hits[0].extra["duration"] == 5200
    assert hits[0].extra["artist"] == "Artist"
    assert hits[1].url == ""
    assert hits[1].thumb is None


def test_stock_coverr_pond5_empty_and_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    from vicp.core.stock_fetch import COVERR_ENV, LIVE_ENV, POND5_ENV, coverr_search, pond5_search

    monkeypatch.setenv(LIVE_ENV, "1")
    monkeypatch.setenv(COVERR_ENV, "k")
    monkeypatch.setenv(POND5_ENV, "k")
    empty = httpx.MockTransport(lambda request: httpx.Response(200, json={}))
    assert coverr_search("x", transport=empty) == []
    assert pond5_search("x", transport=empty) == []
    failing = httpx.MockTransport(lambda request: httpx.Response(503, text="unavailable"))
    assert coverr_search("x", transport=failing) == []
    assert pond5_search("x", transport=failing) == []
    not_json = httpx.MockTransport(lambda request: httpx.Response(200, text="<html>"))
    assert coverr_search("x", transport=not_json) == []
    assert pond5_search("x", transport=not_json) == []
    monkeypatch.delenv(LIVE_ENV, raising=False)
    calls: list[httpx.Request] = []
    gated = httpx.MockTransport(lambda request: calls.append(request) or httpx.Response(200, json={}))
    assert coverr_search("x", transport=gated) == []
    assert pond5_search("x", transport=gated) == []
    assert calls == []


def test_stock_esa_dareful_nara_empty_and_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    from vicp.core.stock_fetch import LIVE_ENV, NARA_ENV, dareful_search, esa_search, nara_search

    monkeypatch.setenv(LIVE_ENV, "1")
    monkeypatch.setenv(NARA_ENV, "k")
    empty = httpx.MockTransport(lambda request: httpx.Response(200, json={}))
    assert esa_search("x", transport=empty) == []
    assert dareful_search("x", transport=empty) == []
    assert nara_search("x", transport=empty) == []
    failing = httpx.MockTransport(lambda request: httpx.Response(503, text="unavailable"))
    assert esa_search("x", transport=failing) == []
    assert dareful_search("x", transport=failing) == []
    assert nara_search("x", transport=failing) == []
    not_json = httpx.MockTransport(lambda request: httpx.Response(200, text="<html>"))
    assert esa_search("x", transport=not_json) == []
    assert dareful_search("x", transport=not_json) == []
    assert nara_search("x", transport=not_json) == []


def test_stock_pexels_search(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    from vicp.core.stock_fetch import LIVE_ENV, PEXELS_ENV, pexels_search

    monkeypatch.setenv(LIVE_ENV, "1")
    monkeypatch.delenv(PEXELS_ENV, raising=False)
    calls: list[httpx.Request] = []
    offline = httpx.MockTransport(lambda request: calls.append(request) or httpx.Response(200, json={}))
    assert pexels_search("city", 2, transport=offline) == []
    assert calls == []

    monkeypatch.setenv(PEXELS_ENV, "pexels-key")
    monkeypatch.delenv(LIVE_ENV, raising=False)
    assert pexels_search("city", 2, transport=offline) == []
    assert calls == []

    monkeypatch.setenv(LIVE_ENV, "1")
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization", "")
        seen["ua"] = request.headers.get("user-agent", "")
        return httpx.Response(
            200,
            json={
                "photos": [
                    {
                        "id": 7,
                        "alt": "City at night",
                        "url": "https://www.pexels.com/photo/city-7/",
                        "photographer": "Daria",
                        "src": {
                            "original": "https://images.pexels.com/7.jpg",
                            "medium": "https://images.pexels.com/7-medium.jpg",
                        },
                    },
                    {"id": 8, "src": {}},
                    "junk",
                ],
                "videos": [
                    {
                        "id": 9,
                        "url": "https://www.pexels.com/video/9/",
                        "image": "https://images.pexels.com/videos/9.jpg",
                        "duration": 12,
                        "user": {"name": "Joey"},
                        "video_files": [
                            {"quality": "sd", "file_type": "video/mp4", "link": "https://videos.pexels.com/9-sd.mp4"},
                            {"quality": "hd", "file_type": "video/mp4", "link": "https://videos.pexels.com/9-hd.mp4"},
                            {"quality": "hd", "file_type": "video/mp4", "link": ""},
                        ],
                    }
                ],
            },
        )

    transport = httpx.MockTransport(handler)
    hits = pexels_search("city night", 2, transport=transport)
    assert seen["url"].startswith("https://api.pexels.com/v1/search?")
    assert "query=city+night" in seen["url"]
    assert "per_page=2" in seen["url"]
    assert seen["auth"] == "pexels-key"
    assert "pexels-key" not in seen["url"]
    assert seen["ua"].startswith("vicp/")
    assert [h.title for h in hits] == ["City at night", ""]
    assert hits[0].source == "pexels"
    assert hits[0].url == "https://images.pexels.com/7.jpg"
    assert hits[0].thumb == "https://images.pexels.com/7-medium.jpg"
    assert hits[0].license == "Pexels License"
    assert hits[0].extra["page_url"] == "https://www.pexels.com/photo/city-7/"
    assert hits[0].extra["photographer"] == "Daria"
    assert hits[1].url == ""
    assert hits[1].thumb is None

    videos = pexels_search("city", 1, "video", transport=transport)
    assert seen["url"].startswith("https://api.pexels.com/v1/videos/search?")
    assert videos[0].url == "https://videos.pexels.com/9-hd.mp4"
    assert videos[0].thumb == "https://images.pexels.com/videos/9.jpg"
    assert videos[0].extra["duration"] == 12
    assert videos[0].extra["videographer"] == "Joey"
    assert pexels_search("city", 2, "audio", transport=transport) == []


def test_stock_pixabay_search(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    from vicp.core.stock_fetch import LIVE_ENV, PIXABAY_ENV, pixabay_search

    monkeypatch.setenv(LIVE_ENV, "1")
    monkeypatch.delenv(PIXABAY_ENV, raising=False)
    calls: list[httpx.Request] = []
    offline = httpx.MockTransport(lambda request: calls.append(request) or httpx.Response(200, json={}))
    assert pixabay_search("flower", 2, transport=offline) == []
    assert calls == []

    monkeypatch.setenv(PIXABAY_ENV, "pixabay-key")
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["ua"] = request.headers.get("user-agent", "")
        return httpx.Response(
            200,
            json={
                "hits": [
                    {
                        "id": 195893,
                        "tags": "blossom, bloom, flower",
                        "pageURL": "https://pixabay.com/photos/flower-195893/",
                        "previewURL": "https://cdn.pixabay.com/flower-150.jpg",
                        "webformatURL": "https://pixabay.com/get/flower-640.jpg",
                        "largeImageURL": "https://pixabay.com/get/flower-1280.jpg",
                        "user": "Josch13",
                        "videos": {
                            "large": {"url": "", "thumbnail": ""},
                            "medium": {
                                "url": "https://cdn.pixabay.com/125-medium.mp4",
                                "thumbnail": "https://cdn.pixabay.com/125-medium.jpg",
                            },
                        },
                    },
                    {"id": 2},
                    "junk",
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    hits = pixabay_search("yellow flower", 1, transport=transport)
    # Pixabay's documented minimum per_page is 3, so a limit of 1 still asks for 3.
    assert seen["url"].startswith("https://pixabay.com/api/?")
    assert "key=pixabay-key" in seen["url"]  # documented query-parameter auth, not a header
    assert "q=yellow+flower" in seen["url"]
    assert "per_page=3" in seen["url"]
    assert seen["ua"].startswith("vicp/")
    assert len(hits) == 1
    assert hits[0].source == "pixabay"
    assert hits[0].title == "blossom, bloom, flower"
    assert hits[0].url == "https://pixabay.com/get/flower-1280.jpg"
    assert hits[0].thumb == "https://cdn.pixabay.com/flower-150.jpg"
    assert hits[0].license == "Pixabay License"
    assert hits[0].extra["page_url"] == "https://pixabay.com/photos/flower-195893/"

    videos = pixabay_search("flower", 2, "video", transport=transport)
    assert seen["url"].startswith("https://pixabay.com/api/videos/?")
    assert len(videos) == 2
    assert videos[0].url == "https://cdn.pixabay.com/125-medium.mp4"
    assert videos[0].thumb == "https://cdn.pixabay.com/125-medium.jpg"
    assert videos[1].url == ""
    assert videos[1].thumb is None


def test_stock_unsplash_search(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    from vicp.core.stock_fetch import LIVE_ENV, UNSPLASH_ENV, unsplash_search

    monkeypatch.setenv(LIVE_ENV, "1")
    monkeypatch.delenv(UNSPLASH_ENV, raising=False)
    calls: list[httpx.Request] = []
    offline = httpx.MockTransport(lambda request: calls.append(request) or httpx.Response(200, json={}))
    assert unsplash_search("desk", 2, transport=offline) == []
    assert calls == []

    monkeypatch.setenv(UNSPLASH_ENV, "unsplash-key")
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization", "")
        return httpx.Response(
            200,
            json={
                "total": 2,
                "results": [
                    {
                        "id": "Dwu85P9SOIk",
                        "description": "A man drinking coffee",
                        "alt_description": "man in a t-shirt",
                        "urls": {
                            "raw": "https://images.unsplash.com/raw.jpg",
                            "regular": "https://images.unsplash.com/regular.jpg",
                            "thumb": "https://images.unsplash.com/thumb.jpg",
                        },
                        "links": {"html": "https://unsplash.com/photos/Dwu85P9SOIk"},
                        "user": {"name": "Joe Example"},
                    },
                    {
                        "id": "alt",
                        "alt_description": "fallback title",
                        "urls": {"raw": "https://images.unsplash.com/raw2.jpg"},
                    },
                    "junk",
                ],
            },
        )

    hits = unsplash_search("coffee", 2, transport=httpx.MockTransport(handler))
    assert seen["url"].startswith("https://api.unsplash.com/search/photos?")
    assert "query=coffee" in seen["url"]
    assert "per_page=2" in seen["url"]
    assert seen["auth"] == "Client-ID unsplash-key"
    assert "unsplash-key" not in seen["url"]
    assert [h.title for h in hits] == ["A man drinking coffee", "fallback title"]
    assert hits[0].source == "unsplash"
    assert hits[0].url == "https://images.unsplash.com/regular.jpg"
    assert hits[0].thumb == "https://images.unsplash.com/thumb.jpg"
    assert hits[0].license == "Unsplash License"
    assert hits[0].extra["page_url"] == "https://unsplash.com/photos/Dwu85P9SOIk"
    assert hits[0].extra["user"] == "Joe Example"
    assert hits[1].url == "https://images.unsplash.com/raw2.jpg"
    assert hits[1].thumb is None


def test_stock_pexels_pixabay_unsplash_empty_and_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    from vicp.core.stock_fetch import (
        LIVE_ENV,
        PEXELS_ENV,
        PIXABAY_ENV,
        UNSPLASH_ENV,
        pexels_search,
        pixabay_search,
        unsplash_search,
    )

    monkeypatch.setenv(LIVE_ENV, "1")
    for env in (PEXELS_ENV, PIXABAY_ENV, UNSPLASH_ENV):
        monkeypatch.setenv(env, "k")
    empty = httpx.MockTransport(lambda request: httpx.Response(200, json={}))
    assert pexels_search("x", transport=empty) == []
    assert pixabay_search("x", transport=empty) == []
    assert unsplash_search("x", transport=empty) == []
    failing = httpx.MockTransport(lambda request: httpx.Response(503, text="unavailable"))
    assert pexels_search("x", transport=failing) == []
    assert pixabay_search("x", transport=failing) == []
    assert unsplash_search("x", transport=failing) == []
    not_json = httpx.MockTransport(lambda request: httpx.Response(200, text="<html>"))
    assert pexels_search("x", transport=not_json) == []
    assert pixabay_search("x", transport=not_json) == []
    assert unsplash_search("x", transport=not_json) == []

    monkeypatch.delenv(LIVE_ENV, raising=False)
    calls: list[httpx.Request] = []
    gated = httpx.MockTransport(lambda request: calls.append(request) or httpx.Response(200, json={}))
    assert pexels_search("x", transport=gated) == []
    assert pixabay_search("x", transport=gated) == []
    assert unsplash_search("x", transport=gated) == []
    assert calls == []


def test_stock_search_all_registers_keyed_clients(monkeypatch: pytest.MonkeyPatch) -> None:
    from vicp.core import stock_fetch

    monkeypatch.setenv(stock_fetch.LIVE_ENV, "1")
    for env in (stock_fetch.PEXELS_ENV, stock_fetch.PIXABAY_ENV, stock_fetch.UNSPLASH_ENV):
        monkeypatch.setenv(env, "k")
    urls: list[str] = []

    def fake_get_json(url: str, *args: object, **kwargs: object) -> None:
        urls.append(url)

    monkeypatch.setattr(stock_fetch, "_get_json", fake_get_json)
    assert stock_fetch.search_all("nebula", 1) == []
    assert any(url.startswith("https://api.pexels.com/") for url in urls)
    assert any(url.startswith("https://pixabay.com/api/") for url in urls)
    assert any(url.startswith("https://api.unsplash.com/") for url in urls)
    assert any(url.startswith("https://oceanexplorer.noaa.gov/") for url in urls)


def test_provider_adapters_expanded() -> None:
    from vicp.core.providers.adapters import all_providers, providers_for

    names = {p.name for p in all_providers()}
    assert {"veo", "seedance", "grok", "minimax", "higgsfield", "local_wan"} <= names
    assert len(providers_for("video_gen")) >= 12


def test_storyboard_generation() -> None:
    from vicp.core.storyboard import generate_storyboard, to_dict

    board = generate_storyboard("AI", ["Establish the city at dawn", "You feel the change", "42 percent growth"])
    assert len(board.shots) == 3
    assert board.shots[0].shot_type == "wide"
    assert board.shots[1].shot_type == "close"
    assert board.shots[2].shot_type == "detail"
    assert board.total_s > 0
    d = to_dict(board)
    assert d["shots"][0]["prompt"].startswith("wide shot")


def test_sound_design_packs() -> None:
    from vicp.core.sound_design import KINDS, PACKS, cue_plan, get_pack, list_packs, total_duration

    assert list_packs() == sorted(PACKS)
    assert set(list_packs()) == {"minimal", "documentary", "commercial", "playful"}

    for name, cues in PACKS.items():
        assert cues, name
        assert len({cue.name for cue in cues}) == len(cues)
        assert {cue.kind for cue in cues} <= set(KINDS)
        assert all(cue.duration_s > 0 and cue.gain_db <= 0 for cue in cues)
        assert total_duration(name) == round(sum(cue.duration_s for cue in cues), 3)

    assert get_pack("minimal") is PACKS["minimal"]
    assert get_pack("nope") is None

    # the long whoosh fits the 1.2 s gap; the final event takes the shortest whoosh
    plan = cue_plan("commercial", [{"t": 0.0, "kind": "whoosh"}, {"t": 1.2, "kind": "whoosh"}])
    assert [entry["name"] for entry in plan] == ["swell_whoosh", "snap_whoosh"]
    assert [entry["t"] for entry in plan] == [0.0, 1.2]
    snap = next(cue for cue in PACKS["commercial"] if cue.name == "snap_whoosh")
    assert plan[1]["gain_db"] == snap.gain_db

    # events are sorted into timeline order, unknown kinds and packs are dropped
    assert cue_plan("minimal", [{"t": 2.0, "kind": "click"}, {"t": 0.5, "kind": "impact"}]) == [
        {"t": 0.5, "name": "sub_impact", "gain_db": -10.0},
        {"t": 2.0, "name": "tick", "gain_db": -18.0},
    ]
    assert cue_plan("minimal", [{"t": 0.0, "kind": "laser"}]) == []
    assert cue_plan("nope", [{"t": 0.0, "kind": "click"}]) == []
    assert cue_plan("minimal", []) == []
    # a missing, non-numeric or boolean t defaults to zero
    tick = {"name": "tick", "gain_db": -18.0}
    assert cue_plan("minimal", [{"kind": "click"}, {"t": "soon", "kind": "click"}, {"t": True, "kind": "click"}]) == [
        {"t": 0.0, **tick},
        {"t": 0.0, **tick},
        {"t": 0.0, **tick},
    ]
    assert total_duration("nope") == 0.0


def test_transition_library() -> None:
    from vicp.core.transition_lib import (
        TRANSITIONS,
        by_family,
        ffmpeg_filter,
        get_transition,
        list_transitions,
    )

    assert len(TRANSITIONS) == 12
    names = list_transitions()
    assert names == sorted(names)
    assert "crossfade" in names
    assert all(spec.name == name for name, spec in TRANSITIONS.items())
    assert all(spec.duration_f > 0 for spec in TRANSITIONS.values())
    assert all(spec.family in {"dissolve", "wipe", "slide", "zoom", "glitch", "light"} for spec in TRANSITIONS.values())

    spec = get_transition("crossfade")
    assert spec is not None
    assert spec.family == "dissolve"
    assert get_transition("nope") is None

    for family in ("dissolve", "wipe", "slide", "zoom", "glitch", "light"):
        members = by_family(family)
        assert members
        assert all(member.family == family for member in members)
    assert by_family("unknown") == []

    assert ffmpeg_filter(spec, 1.5) == "xfade=transition=fade:duration=0.4:offset=1.5"
    assert ffmpeg_filter(spec, 2, fps=24) == "xfade=transition=fade:duration=0.5:offset=2"
    punch = get_transition("zoom_punch")
    assert punch is not None
    assert ffmpeg_filter(punch, 0.0) == "xfade=transition=zoomin:duration=0.2:offset=0"


def test_typography_presets() -> None:
    assert len(ANIMATIONS) >= 8
    names = list_animations()
    assert names == sorted(names)
    assert {
        "typewriter",
        "word_pop",
        "slide_mask",
        "blur_in",
        "scale_snap",
        "letter_wave",
        "highlight_sweep",
        "caption_karaoke",
    } <= set(names)

    anim = get_animation("typewriter")
    assert isinstance(anim, TextAnimation)
    assert anim.name == "typewriter"
    assert anim.enter and anim.exit and anim.ease
    assert anim.duration_f > 0
    assert get_animation("missing") is None

    times = word_times(["one", "two", "three"], start_s=1.0, wps=2.0)
    assert [t["w"] for t in times] == ["one", "two", "three"]
    assert [t["start_s"] for t in times] == [1.0, 1.5, 2.0]
    assert [t["end_s"] for t in times] == [1.5, 2.0, 2.5]
    assert word_times([], start_s=0.0) == []
    assert word_times(["solo"], start_s=0.0)[0]["end_s"] == 0.4  # default 2.5 wps
    try:
        word_times(["x"], start_s=0.0, wps=0.0)
    except ValueError:
        pass
    else:
        raise AssertionError("wps must be positive")

    assert stagger_offsets(3, 0.1) == [0.0, 0.1, 0.2]
    assert stagger_offsets(0, 0.5) == []
    assert stagger_offsets(-2, 0.5) == []


def test_timeline_templates() -> None:
    from vicp.core.templates import TEMPLATES, get_template, instantiate, list_templates, required_roles

    expected = {"intro_10s", "outro_15s", "lower_third", "end_card", "title_card"}
    assert len(TEMPLATES) >= 5
    assert expected <= set(list_templates())
    assert list_templates() == sorted(TEMPLATES)

    intro = get_template("intro_10s")
    assert intro is not None
    assert intro.fps == 30 and intro.duration_f == 300
    assert get_template("missing") is None

    roles = required_roles("intro_10s")
    assert roles == ["title", "subtitle", "logo"]
    assert required_roles("title_card") == ["title", "subtitle"]

    timeline = instantiate("intro_10s", {"title": "Hello", "subtitle": "World", "logo": "logo.png"})
    assert timeline["name"] == "intro_10s"
    assert timeline["duration_f"] == 300
    assert timeline["slots"][0] == {"role": "title", "start_f": 0, "end_f": 90, "content": "Hello"}
    assert timeline["filled"] == {"title": "Hello", "subtitle": "World", "logo": "logo.png"}

    with pytest.raises(ValueError, match="missing fills"):
        instantiate("intro_10s", {"title": "Hello"})
    with pytest.raises(KeyError):
        instantiate("missing", {})
    with pytest.raises(KeyError):
        required_roles("missing")

    for tpl in TEMPLATES.values():
        assert tpl.slots and tpl.duration_f > 0
        for slot in tpl.slots:
            assert 0 <= slot["start_f"] < slot["end_f"] <= tpl.duration_f
            assert slot["role"] in required_roles(tpl.name)


def test_logo_reveal_presets() -> None:
    assert len(REVEALS) >= 6
    assert {"fade", "pop", "spin", "slide_up", "zoom_blur", "draw"} <= set(list_reveals())
    assert list_reveals() == sorted(REVEALS)

    pop = get_reveal("pop")
    assert pop is not None
    assert pop.scale_from < pop.scale_to == 1.0
    assert get_reveal("does_not_exist") is None

    frames = keyframes(pop, 30)
    assert len(frames) == 8
    assert frames[0]["f"] == 0
    assert frames[0]["opacity"] == 0.0
    assert frames[-1]["opacity"] == 1.0
    assert frames[-1]["scale"] == 1.0
    assert [frame["f"] for frame in frames] == sorted(frame["f"] for frame in frames)
    assert all(0.0 <= frame["opacity"] <= 1.0 for frame in frames)
    assert max(frame["scale"] for frame in frames) > 1.0  # outBack overshoots

    slower = keyframes(pop, 15)
    assert slower[-1]["f"] < frames[-1]["f"]


def test_export_bundle_zip() -> None:
    import tempfile
    import zipfile
    from pathlib import Path

    from vicp.core.bundle import BundleEntry, build_bundle, list_entries, read_manifest

    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        clip = root / "clip.mp4"
        clip.write_bytes(b"\x00\x01" * 32)
        notes = root / "notes.txt"
        notes.write_text("hello bundle", encoding="utf-8")
        out = root / "export" / "bundle.zip"

        result = build_bundle(
            [
                BundleEntry(path="media/clip.mp4", source=clip, kind="video"),
                BundleEntry(path="notes.txt", source=notes, kind="text"),
                BundleEntry(path="audio/missing.wav", source=root / "nope.wav", kind="audio"),
                BundleEntry(path="not-a-file", source=root, kind="other"),
                BundleEntry(path="too-long.bin", source=root / ("x" * 5000), kind="other"),
            ],
            {"project": "demo", "version": 1},
            out,
        )

        assert result["ok"] is True
        assert result["path"] == str(out)
        assert result["files"] == ["media/clip.mp4", "notes.txt"]
        assert result["skipped"] == [str(root / "nope.wav"), str(root), str(root / ("x" * 5000))]
        assert result["bytes"] == out.stat().st_size
        assert out.is_file()

        assert read_manifest(out) == {"project": "demo", "version": 1}
        assert list_entries(out) == ["media/clip.mp4", "notes.txt", "manifest.json"]
        with zipfile.ZipFile(out) as archive:
            assert archive.read("notes.txt") == b"hello bundle"
            assert archive.read("media/clip.mp4") == clip.read_bytes()

        # unreadable archives and a non-object manifest degrade to None / []
        assert read_manifest(root / "absent.zip") is None
        assert list_entries(root / "absent.zip") == []
        junk = root / "junk.zip"
        junk.write_text("not a zip", encoding="utf-8")
        assert read_manifest(junk) is None
        assert list_entries(junk) == []
        list_manifest = root / "list-manifest.zip"
        with zipfile.ZipFile(list_manifest, "w") as archive:
            archive.writestr("manifest.json", "[1, 2]")
        assert read_manifest(list_manifest) is None

        # guards: size cap, unsafe member names, reserved names, unwritable target
        capped = build_bundle(
            [BundleEntry(path="clip.mp4", source=clip, kind="video")], {}, root / "big.zip", max_bytes=1
        )
        assert capped["ok"] is False
        assert "exceeds" in capped["error"]
        assert not (root / "big.zip").exists()
        escape = build_bundle([BundleEntry(path="../escape.mp4", source=clip, kind="video")], {}, root / "e.zip")
        assert escape["ok"] is False
        assert "unsafe" in escape["error"]
        reserved = build_bundle([BundleEntry(path="manifest.json", source=clip, kind="video")], {}, root / "r.zip")
        assert reserved["ok"] is False
        blocked = build_bundle([BundleEntry(path="clip.mp4", source=clip, kind="video")], {}, root)
        assert blocked["ok"] is False

        # a cyclic manifest cannot be serialized; no archive is left behind
        cyclic: dict[str, object] = {}
        cyclic["self"] = cyclic
        assert build_bundle([], cyclic, root / "cyclic.zip")["ok"] is False
        assert not (root / "cyclic.zip").exists()


def test_palettes() -> None:
    expected = {"suite", "midnight", "paper", "forest", "ember", "ocean", "mono", "candy"}
    assert expected <= set(PALETTES)
    assert list_palettes() == sorted(PALETTES)
    for name, palette in PALETTES.items():
        assert isinstance(palette, Palette)
        assert palette.name == name
        assert all(
            validate_hex(color)
            for color in (palette.background, palette.foreground, palette.accent, palette.muted, palette.highlight)
        )

    assert get_palette("suite") is PALETTES["suite"]
    assert get_palette("missing") is None

    assert validate_hex("#fff")
    assert validate_hex("#FFFFFF")
    assert validate_hex("#11223344")
    assert not validate_hex("#ffff")
    assert not validate_hex("ffffff")
    assert not validate_hex("#12345")
    assert not validate_hex("#1234567")
    assert not validate_hex("#gggggg")
    assert not validate_hex("")

    assert blend("#000000", "#ffffff", 0.0) == "#000000"
    assert blend("#000000", "#ffffff", 1.0) == "#ffffff"
    assert blend("#000000", "#ffffff", 0.5) == "#808080"
    assert blend("#fff", "#000", 0.5) == "#808080"
    assert blend("#ff000080", "#0000ff", 0.0) == "#ff0000"
    assert blend("#000000", "#ffffff", 2.0) == "#ffffff"
    assert blend("#000000", "#ffffff", -1.0) == "#000000"
    with pytest.raises(ValueError):
        blend("nope", "#ffffff", 0.5)

    css = to_css_vars(PALETTES["suite"])
    assert css == {
        "--color-bg": PALETTES["suite"].background,
        "--color-fg": PALETTES["suite"].foreground,
        "--color-accent": PALETTES["suite"].accent,
        "--color-muted": PALETTES["suite"].muted,
        "--color-highlight": PALETTES["suite"].highlight,
    }
    assert set(css) == {"--color-bg", "--color-fg", "--color-accent", "--color-muted", "--color-highlight"}


def test_caption_styles() -> None:
    expected = {"clean", "karaoke", "tiktok", "documentary", "bold_yellow", "minimal", "neon", "boxed"}
    assert len(STYLES) >= 8
    assert expected <= set(list_styles())
    assert list_styles() == sorted(STYLES)

    clean = get_style("clean")
    assert clean is not None
    assert clean.position == "bottom"
    assert 0.0 < clean.size_ratio < 0.2
    assert clean.max_words > 0
    assert get_style("missing") is None

    for name, style in STYLES.items():
        assert isinstance(style, CaptionStyle)
        assert style.name == name
        assert style.font
        assert style.position in {"bottom", "center", "top"}
        assert len(style.color) == 7 and style.color.startswith("#")
        assert len(style.highlight) == 7 and style.highlight.startswith("#")
        assert style.background is None or (len(style.background) == 7 and style.background.startswith("#"))

    assert resolve_size(clean, 1080) == round(1080 * clean.size_ratio) == 49
    assert resolve_size(clean, 1920) > resolve_size(clean, 1080)
    assert resolve_size(clean, 1) == 1
    with pytest.raises(ValueError, match="height"):
        resolve_size(clean, 0)

    header = to_ass_header(clean, 1920, 1080)
    assert header.startswith("Style: clean,Inter SemiBold,49,")
    fields = header.removeprefix("Style: ").split(",")
    assert len(fields) == 23
    assert fields[2] == "49"
    assert fields[3] == "&H00FFFFFF"
    assert fields[4] == "&H004AD5FF"
    assert fields[5] == "&H00000000"
    assert fields[6] == "&H80000000"
    assert fields[15] == "1"
    assert fields[16] == str(clean.stroke)
    assert fields[18] == "2"
    assert fields[19] == str(round(1920 * 0.06)) == fields[20]
    assert fields[21] == str(round(1080 * 0.07))
    assert fields[22] == "1"

    boxed = get_style("boxed")
    assert boxed is not None
    assert boxed.background == "#111111"
    boxed_fields = to_ass_header(boxed, 1080, 1920).removeprefix("Style: ").split(",")
    assert boxed_fields[6] == "&H80111111"
    assert boxed_fields[15] == "3"

    tiktok = get_style("tiktok")
    assert tiktok is not None
    assert tiktok.uppercase is True
    tiktok_fields = to_ass_header(tiktok, 1080, 1920).removeprefix("Style: ").split(",")
    assert tiktok_fields[15] == "1"
    assert tiktok_fields[18] == "5"

    top = to_ass_header(get_style("documentary") or clean, 1920, 1080)
    assert top.removeprefix("Style: ").split(",")[18] == "2"

    with pytest.raises(ValueError, match="width"):
        to_ass_header(clean, 0, 1080)
    invalid = CaptionStyle("bad", "Inter", 0.05, "white", "#FFFFFF", 0, None, 4, "bottom", False)
    with pytest.raises(ValueError, match="colour"):
        to_ass_header(invalid, 1920, 1080)


def test_provider_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    from vicp.core.routing import (
        CAPABILITIES,
        ROUTES,
        Route,
        chain_for,
        get_route,
        list_routes,
        next_available,
        validate_routes,
    )

    expected = {"video_gen", "image_gen", "tts", "music", "stock", "avatar"}
    assert set(CAPABILITIES) == expected
    assert list_routes() == sorted(ROUTES)
    assert set(list_routes()) == expected
    assert validate_routes() == []

    for capability, route in ROUTES.items():
        assert route.capability == capability
        assert route.chain
        assert len(set(route.chain)) == len(route.chain)
        assert isinstance(route.require_key, bool)
        assert route.budget_per_unit is None or route.budget_per_unit >= 0

    video = get_route("video_gen")
    assert video is ROUTES["video_gen"]
    assert get_route("missing") is None

    chain = ROUTES["video_gen"].chain
    assert next_available("video_gen", set()) == chain[0]
    assert next_available("video_gen", {chain[0]}) == chain[1]
    assert next_available("video_gen", set(chain)) is None
    assert next_available("missing", set()) is None

    assert chain_for("video_gen") == chain
    assert chain_for("video_gen", set()) == chain
    assert chain_for("video_gen", {chain[0], chain[1]}) == chain[2:]
    assert chain_for("video_gen", set(chain)) == []
    assert chain_for("missing") == []

    monkeypatch.setitem(ROUTES, "tts", Route("voice", ["piper"]))
    monkeypatch.setitem(ROUTES, "stock", Route("stock", []))
    monkeypatch.setitem(ROUTES, "holo_gen", Route("holo_gen", ["fal"]))
    assert validate_routes() == [
        "route 'tts' declares capability 'voice'",
        "empty provider chain: stock",
        "unknown capability: holo_gen",
    ]


def test_layouts() -> None:
    expected = {
        "full",
        "split_horizontal",
        "split_vertical",
        "pip_corner",
        "lower_third",
        "title_center",
        "grid_2x2",
        "sidebar",
    }
    assert len(LAYOUTS) >= 8
    assert expected <= set(list_layouts())
    assert list_layouts() == sorted(LAYOUTS)
    assert get_layout("does_not_exist") is None

    full = get_layout("full")
    assert full is not None
    assert full.boxes["frame"] == Box(0.0, 0.0, 1.0, 1.0)

    grid = get_layout("grid_2x2")
    assert grid is not None
    assert len(grid.boxes) == 4
    assert to_pixels(grid.boxes["bottom_right"], 1080, 1920) == {"x": 540, "y": 960, "w": 540, "h": 960}

    pip = get_layout("pip_corner")
    assert pip is not None
    assert set(pip.boxes) == {"main", "pip"}
    assert validate_layout(pip) == []  # a layered inset overlaps the main region on purpose

    for layout in LAYOUTS.values():
        assert layout.name
        assert layout.description
        assert layout.boxes
        assert validate_layout(layout) == []

    frame = to_pixels(Box(0.0, 0.0, 1.0, 1.0), 1920, 1080)
    assert frame == {"x": 0, "y": 0, "w": 1920, "h": 1080}
    assert all(isinstance(value, int) for value in frame.values())
    assert to_pixels(Box(0.25, 0.5, 0.5, 0.25), 1080, 1920) == {"x": 270, "y": 960, "w": 540, "h": 480}

    bad = Layout(
        name="bad",
        description="geometry outside the frame",
        boxes={
            "negative": Box(-0.1, 0.0, 0.5, 0.5),
            "too_wide": Box(0.0, 0.0, 1.5, 0.5),
            "past_x": Box(0.8, 0.0, 0.5, 0.5),
            "past_y": Box(0.0, 0.8, 0.5, 0.5),
        },
    )
    errors = validate_layout(bad)
    assert any("negative" in error and "x=" in error for error in errors)
    assert any("too_wide" in error and "w=" in error for error in errors)
    assert any("past_x" in error and "x + w" in error for error in errors)
    assert any("past_y" in error and "y + h" in error for error in errors)

    edge = Layout(
        name="edge",
        description="far edges on the unit square stay valid",
        boxes={"a": Box(0.7, 0.0, 0.3, 0.5), "b": Box(0.0, 0.7, 0.5, 0.3)},
    )
    assert validate_layout(edge) == []


def test_ducking_automation() -> None:
    from vicp.core.ducking import DuckConfig, duck_envelope, ffmpeg_sidechain_filter, plan_ducking

    # defaults mirror the timeline ducking schema
    config = DuckConfig()
    assert (config.depth_db, config.attack_s, config.release_s, config.threshold_db) == (-12.0, 0.05, 0.35, -30.0)
    with pytest.raises(ValueError):
        DuckConfig(depth_db=1.0)
    with pytest.raises(ValueError):
        DuckConfig(attack_s=0.0)
    with pytest.raises(ValueError):
        DuckConfig(release_s=-0.1)
    with pytest.raises(ValueError):
        DuckConfig(threshold_db=0.0)

    # no voice: a flat bed from start to end; an empty timeline has no automation
    assert duck_envelope([], config, 3.0) == [(0.0, 0.0), (3.0, 0.0)]
    assert plan_ducking([], -18.0, config, 3.0) == [
        {"t": 0.0, "gain_db": -18.0},
        {"t": 3.0, "gain_db": -18.0},
    ]
    assert duck_envelope([(0.0, 1.0)], config, 0.0) == []
    assert plan_ducking([(0.0, 1.0)], -18.0, config, -1.0) == []

    # attack pre-rolls so the bed is already down when speech starts; release eases it back
    assert duck_envelope([(1.0, 2.0)], config, 3.0) == [
        (0.0, 0.0),
        (0.95, 0.0),
        (1.0, -12.0),
        (2.0, -12.0),
        (2.35, 0.0),
        (3.0, 0.0),
    ]
    assert plan_ducking([(1.0, 2.0)], -18.0, config, 3.0) == [
        {"t": 0.0, "gain_db": -18.0},
        {"t": 0.95, "gain_db": -18.0},
        {"t": 1.0, "gain_db": -30.0},
        {"t": 2.0, "gain_db": -30.0},
        {"t": 2.35, "gain_db": -18.0},
        {"t": 3.0, "gain_db": -18.0},
    ]

    # out-of-range and overlapping segments clamp and merge
    assert duck_envelope([(-1.0, 0.5), (0.2, 0.8)], config, 2.0) == [
        (0.0, -12.0),
        (0.8, -12.0),
        (1.15, 0.0),
        (2.0, 0.0),
    ]
    # a pause shorter than attack + release holds the duck; a longer one re-opens the bed
    assert duck_envelope([(0.0, 1.0), (1.2, 2.0)], config, 3.0) == [
        (0.0, -12.0),
        (2.0, -12.0),
        (2.35, 0.0),
        (3.0, 0.0),
    ]
    assert duck_envelope([(0.0, 1.0), (1.5, 2.0)], config, 3.0) == [
        (0.0, -12.0),
        (1.0, -12.0),
        (1.35, 0.0),
        (1.45, 0.0),
        (1.5, -12.0),
        (2.0, -12.0),
        (2.35, 0.0),
        (3.0, 0.0),
    ]
    # a segment touching the end has no room to release
    assert duck_envelope([(2.0, 3.0)], config, 3.0) == [
        (0.0, 0.0),
        (1.95, 0.0),
        (2.0, -12.0),
        (3.0, -12.0),
    ]

    # ffmpeg filter: dB threshold -> linear amplitude, attack/release -> ms, ratio from depth
    assert ffmpeg_sidechain_filter(config) == "sidechaincompress=threshold=0.0316:ratio=2:attack=50:release=350"
    deep = DuckConfig(depth_db=-18.0, attack_s=0.02, release_s=0.5, threshold_db=-20.0)
    assert ffmpeg_sidechain_filter(deep) == "sidechaincompress=threshold=0.1:ratio=4:attack=20:release=500"
    assert "ratio=20:" in ffmpeg_sidechain_filter(DuckConfig(depth_db=-60.0))
    assert "ratio=1:" in ffmpeg_sidechain_filter(DuckConfig(depth_db=0.0))


def test_watermark_overlay() -> None:
    wm = Watermark("logo.png", position="bottom_right", opacity=0.8, scale=0.12, margin_px=24)
    assert validate(wm) == []
    assert validate(Watermark("logo.png")) == []
    # 0 opacity and scale 1 sit on the closed boundary and stay valid
    assert validate(Watermark("logo.png", opacity=0.0, scale=1.0, margin_px=0)) == []

    bad = Watermark("logo.png", position="middle", opacity=1.5, scale=0.0, margin_px=-1)
    errors = validate(bad)
    assert any("position" in error for error in errors)
    assert any("opacity" in error for error in errors)
    assert any("scale" in error for error in errors)
    assert any("margin" in error for error in errors)
    assert validate(Watermark("logo.png", opacity=-0.1))
    assert validate(Watermark("logo.png", scale=1.5))

    fragment = (
        "[1:v]format=rgba,colorchannelmixer=aa=0.8,scale=230:-1[wm_src];[0:v][wm_src]overlay=x=W-w-24:y=H-h-24[wm]"
    )
    assert overlay_filter(wm, 1920, 1080) == fragment

    centered = overlay_filter(Watermark("logo.png", position="center", opacity=1.0, scale=0.25), 640, 360)
    assert "colorchannelmixer=aa=1," in centered
    assert "scale=160:-1" in centered
    assert "overlay=x=(W-w)/2:y=(H-h)/2" in centered

    corners = {
        "top_left": "x=10:y=10",
        "top_right": "x=W-w-10:y=10",
        "bottom_left": "x=10:y=H-h-10",
        "bottom_right": "x=W-w-10:y=H-h-10",
    }
    for position, xy in corners.items():
        assert f"overlay={xy}" in overlay_filter(Watermark("logo.png", position=position, margin_px=10), 1000, 500)

    custom = overlay_filter(wm, 1920, 1080, input_label="2:v", output_label="brand")
    assert custom.startswith("[2:v]")
    assert "[brand_src]" in custom
    assert custom.endswith("[brand]")

    with pytest.raises(ValueError, match="dimensions"):
        overlay_filter(wm, 0, 1080)
    with pytest.raises(ValueError, match="dimensions"):
        overlay_filter(wm, 1920, 0)
    with pytest.raises(ValueError, match="unknown position"):
        overlay_filter(Watermark("logo.png", position="middle"), 1920, 1080)

    args = ffmpeg_args(wm, 1920, 1080)
    assert args == ["-i", "logo.png", "-filter_complex", fragment, "-map", "[wm]"]


def test_thumbnail_plan() -> None:
    # even spacing samples slice midpoints, never the black first/last frame
    assert candidate_frames(100.0, 5) == [10.0, 30.0, 50.0, 70.0, 90.0]
    assert candidate_frames(10.0, 1) == [5.0]
    assert candidate_frames(10.0, 0) == []
    assert candidate_frames(0.0, 5) == []

    # default poster lands on the 30% mark
    plan = plan_thumbnail(100.0)
    assert plan.candidate_times == [10.0, 30.0, 50.0, 70.0, 90.0]
    assert plan.chosen_s == 30.0
    assert plan.score == 1.0
    assert "30%" in plan.reason

    # scene midpoints replace the even grid; the nearest midpoint wins
    scenes = [(10.0, 20.0), (40.0, 80.0)]
    scene_plan = plan_thumbnail(100.0, scenes)
    assert scene_plan.candidate_times == [15.0, 60.0]
    assert scene_plan.chosen_s == 15.0
    assert 0.0 <= scene_plan.score < 1.0
    assert "30%" in scene_plan.reason

    # a midpoint past the end is clamped to the duration, and empty scenes fall back
    assert plan_thumbnail(100.0, [(90.0, 130.0)]).candidate_times == [100.0]
    assert plan_thumbnail(100.0, []).candidate_times == candidate_frames(100.0)

    # choose: empty, zero-duration and tie-break cases
    assert choose([], 10.0) == (0.0, "no candidates")
    assert choose([4.0], 0.0) == (4.0, "zero duration; first candidate")
    tied_s, tied_reason = choose([5.0, 9.0, 1.0], 10.0)
    assert tied_s == 1.0
    assert "3.000s" in tied_reason

    # zero duration degrades safely instead of raising
    empty_plan = plan_thumbnail(0.0)
    assert empty_plan.candidate_times == []
    assert empty_plan.chosen_s == 0.0
    assert empty_plan.score == 0.0
    assert empty_plan.reason == "no candidates"
    zero_scene_plan = plan_thumbnail(0.0, [(0.0, 4.0)])
    assert zero_scene_plan.candidate_times == [0.0]
    assert zero_scene_plan.chosen_s == 0.0
    assert zero_scene_plan.score == 0.0
    assert "zero duration" in zero_scene_plan.reason


def test_loudness_profiles() -> None:
    from vicp.core.loudness import (
        PROFILES,
        LoudnessProfile,
        get_profile,
        list_profiles,
        loudnorm_filter,
        validate_profile,
    )

    expected = {
        "youtube": (-14.0, -1.0, 11.0),
        "youtube_shorts": (-14.0, -1.0, 11.0),
        "tiktok": (-14.0, -1.0, 11.0),
        "instagram": (-14.0, -1.0, 11.0),
        "podcast": (-16.0, -1.0, 11.0),
        "broadcast_ebu": (-23.0, -1.0, 15.0),
        "broadcast_atsc": (-24.0, -2.0, 7.0),
        "cinema": (-27.0, -2.0, 20.0),
    }
    assert len(PROFILES) >= 8
    assert set(expected) <= set(PROFILES)
    assert list_profiles() == sorted(PROFILES)
    assert set(list_profiles()) == set(expected)
    for name, targets in expected.items():
        profile = PROFILES[name]
        assert isinstance(profile, LoudnessProfile)
        assert profile.name == name
        assert (profile.target_lufs, profile.true_peak_db, profile.lra) == targets
        assert validate_profile(profile) == []

    assert get_profile("tiktok") is PROFILES["tiktok"]
    assert get_profile("missing") is None

    assert loudnorm_filter(PROFILES["youtube"]) == "loudnorm=I=-14:TP=-1:LRA=11"
    assert loudnorm_filter(PROFILES["cinema"]) == "loudnorm=I=-27:TP=-2:LRA=20"
    fractional = LoudnessProfile("custom", -19.5, -1.5, 9.0)
    assert loudnorm_filter(fractional) == "loudnorm=I=-19.5:TP=-1.5:LRA=9"
    assert validate_profile(fractional) == []

    # every out-of-range value and an empty name are reported
    bad = LoudnessProfile("", 1.0, 2.0, 60.0)
    errors = validate_profile(bad)
    assert len(errors) == 4
    assert any("name" in error for error in errors)
    assert any("target_lufs" in error for error in errors)
    assert any("true_peak_db" in error for error in errors)
    assert any("lra" in error for error in errors)

    # non-finite values are rejected rather than silently compared
    assert len(validate_profile(LoudnessProfile("nan", float("nan"), float("inf"), float("-inf")))) == 3

    # the ffmpeg ranges are inclusive
    assert validate_profile(LoudnessProfile("low", -70.0, -9.0, 0.0)) == []
    assert validate_profile(LoudnessProfile("high", -5.0, 0.0, 50.0)) == []


def test_color_match() -> None:
    from vicp.core.color_match import ffmpeg_colorbalance, match_gains, stats_from_pixels, summarize

    stats = stats_from_pixels([(0, 0, 0), (200, 100, 0)])
    assert (stats.mean_r, stats.mean_g, stats.mean_b) == (100.0, 50.0, 0.0)
    assert stats.mean_luma == pytest.approx(57.02)
    assert stats.std_luma == pytest.approx(57.02)
    with pytest.raises(ValueError, match="empty"):
        stats_from_pixels([])

    ref = stats_from_pixels([(10, 20, 30), (110, 120, 130)])
    assert match_gains(ref, ref) == {"r": 1.0, "g": 1.0, "b": 1.0, "luma_offset": 0.0}

    dark = stats_from_pixels([(50, 50, 50)])
    bright = stats_from_pixels([(100, 100, 100)])
    gains = match_gains(dark, bright)
    assert gains == {"r": 2.0, "g": 2.0, "b": 2.0, "luma_offset": 0.0}
    assert all(gains[channel] > 1.0 for channel in ("r", "g", "b"))

    # gains clamp at 4x and the rest of the gap is left to the luma offset
    clamped = match_gains(stats_from_pixels([(1, 1, 1)]), stats_from_pixels([(200, 200, 200)]))
    assert clamped["r"] == 4.0
    assert clamped["luma_offset"] == pytest.approx(196.0)

    # a black source channel keeps a neutral gain
    assert match_gains(stats, stats_from_pixels([(100, 50, 80)]))["b"] == 1.0

    assert ffmpeg_colorbalance({"r": 1.1, "g": 0.9, "b": 1.0, "luma_offset": 3.0}) == (
        "colorbalance=rs=0.100:gs=-0.100:bs=0.000"
    )
    # missing channels default to neutral and shifts clamp to +-1
    assert ffmpeg_colorbalance({"r": 9.0}) == "colorbalance=rs=1.000:gs=0.000:bs=0.000"

    assert summarize(match_gains(ref, ref)).startswith("color match: neutral")
    text = summarize(gains)
    assert "r x2.000" in text and "g x2.000" in text and "b x2.000" in text
    assert "luma +0.0" in text


def test_chapters() -> None:
    # cues are sorted, the opening cue is pulled to 0 and blank cues cannot title a chapter
    cues = [
        (12.0, 14.0, "  Getting   started "),
        (2.0, 4.0, "Intro to the tool"),
        (5.0, 7.0, "Too soon"),
        (31.0, 33.0, "   "),
        (44.0, 46.0, "  Setup\n  the   scene "),
        (75.0, 77.0, "First render"),
    ]
    assert build_chapters(cues, min_gap_s=30.0) == [
        Chapter(0.0, "Intro to the tool"),
        Chapter(44.0, "Setup the scene"),
        Chapter(75.0, "First render"),
    ]

    # no cues means no chapters; a blank opening cue falls back to "Intro"
    assert build_chapters([]) == []
    assert build_chapters([(1.0, 2.0, "   ")]) == [Chapter(0.0, "Intro")]

    # a zero gap still refuses duplicate start times
    deduped = build_chapters([(0.0, 1.0, "A"), (0.0, 1.0, "B"), (1.0, 2.0, "C")], min_gap_s=0.0)
    assert deduped == [Chapter(0.0, "A"), Chapter(1.0, "C")]

    with pytest.raises(ValueError):
        build_chapters([(0.0, 1.0, "A")], min_gap_s=-1.0)

    # timestamps use m:ss and switch to h:mm:ss; fractions floor and negatives clamp
    assert format_timestamp(0.0) == "0:00"
    assert format_timestamp(59.9) == "0:59"
    assert format_timestamp(60.0) == "1:00"
    assert format_timestamp(3599.9) == "59:59"
    assert format_timestamp(3600.0) == "1:00:00"
    assert format_timestamp(3661.5) == "1:01:01"
    assert format_timestamp(-4.0) == "0:00"

    assert youtube_timestamps([]) == ""
    assert youtube_timestamps([Chapter(0.0, "Intro"), Chapter(90.0, "Setup"), Chapter(3661.0, "Wrap-up")]) == (
        "0:00 Intro\n1:30 Setup\n1:01:01 Wrap-up"
    )

    # ordered, in-range chapters from 0 pass; an empty list is vacuously valid
    assert validate_chapters([Chapter(0.0, "Intro"), Chapter(30.0, "Setup")], 120.0) == []
    assert validate_chapters([], 120.0) == []

    # each rule reports its own problem
    not_zero = validate_chapters([Chapter(5.0, "Intro")], 120.0)
    assert len(not_zero) == 1
    assert "must start at 0.0s" in not_zero[0]

    out_of_order = validate_chapters([Chapter(0.0, "Intro"), Chapter(50.0, "B"), Chapter(40.0, "C")], 120.0)
    assert any("before chapter 1" in error for error in out_of_order)

    duplicate = validate_chapters([Chapter(0.0, "Intro"), Chapter(30.0, "A"), Chapter(30.0, "B")], 120.0)
    assert len(duplicate) == 1
    assert "repeats the start time" in duplicate[0]

    assert any("outside" in error for error in validate_chapters([Chapter(-1.0, "Intro")], 120.0))
    at_end = validate_chapters([Chapter(0.0, "Intro"), Chapter(120.0, "End")], 120.0)
    assert any("outside" in error for error in at_end)


def test_publish_metadata() -> None:
    from vicp.core.metadata import PLATFORM_LIMITS, PublishMetadata, build_metadata, to_dict, validate_metadata

    assert set(PLATFORM_LIMITS) == {"youtube", "tiktok", "instagram", "linkedin"}
    for limits in PLATFORM_LIMITS.values():
        assert set(limits) == {"title_max", "desc_max", "tags_max"}
        assert all(value > 0 for value in limits.values())
        assert limits["title_max"] >= 100

    topic = "AI video editing without a timeline"
    summary = (
        "AI video editing turns raw footage into a finished cut. "
        "The editor removes silence, adds captions and music. "
        "AI video editing keeps the speaker's own voice."
    )
    meta = build_metadata(topic, summary)
    assert isinstance(meta, PublishMetadata)
    assert meta.title == topic
    assert meta.tags[:3] == ["ai", "video", "editing"]
    assert meta.tags == [tag.lower() for tag in meta.tags]
    assert len(meta.tags) == len(set(meta.tags))
    assert {"the", "and", "into"}.isdisjoint(meta.tags)
    assert summary.split(". ", maxsplit=1)[0] in meta.description
    assert meta.description.endswith(" ".join(meta.hashtags))
    assert validate_metadata(meta, "youtube") == []

    # every platform keeps the same payload inside its own caps and hashtags
    hashtags_by_platform: dict[str, tuple[str, ...]] = {}
    for platform, limits in PLATFORM_LIMITS.items():
        built = build_metadata(topic, summary, platform=platform, max_tags=4)
        hashtags_by_platform[platform] = tuple(built.hashtags)
        assert built.hashtags
        assert all(tag.startswith("#") for tag in built.hashtags)
        assert len(built.tags) == 4
        assert len(built.title) <= min(100, limits["title_max"])
        assert len(built.description) <= limits["desc_max"]
        assert validate_metadata(built, platform) == []
    assert len(set(hashtags_by_platform.values())) == len(PLATFORM_LIMITS)

    # titles clip to 100 characters at a word boundary, or mid-word when there is none
    clipped = build_metadata("word " * 40, summary)
    assert len(clipped.title) <= 100
    assert clipped.title.endswith("…")
    assert " " in clipped.title
    unbroken = build_metadata("x" * 150, summary)
    assert len(unbroken.title) == 100
    assert unbroken.title.endswith("…")

    # a long summary is clipped so the hashtag line still fits inside desc_max
    long_summary = " ".join(["sentence"] * 1200)
    for platform, limits in PLATFORM_LIMITS.items():
        long_meta = build_metadata("Long summary", long_summary, platform=platform)
        assert len(long_meta.description) <= limits["desc_max"]
        assert long_meta.description.endswith(" ".join(long_meta.hashtags))
        assert "\n\n" in long_meta.description

    # no summary leaves just the platform hashtags
    bare = build_metadata("Topic", "")
    assert bare.tags == []
    assert bare.description == " ".join(bare.hashtags)

    # tag count honours max_tags and never exceeds the platform cap
    many = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon"
    assert build_metadata("Topic", many, max_tags=0).tags == []
    assert len(build_metadata("Topic", many, max_tags=3).tags) == 3
    assert len(build_metadata("Topic", many, max_tags=99).tags) == PLATFORM_LIMITS["youtube"]["tags_max"]
    tiktok_tags = build_metadata("Topic", many, platform="tiktok", max_tags=99).tags
    assert len(tiktok_tags) == PLATFORM_LIMITS["tiktok"]["tags_max"]

    # limits are checked per platform; unknown platforms are a violation, not a crash
    over = PublishMetadata(
        title="t" * 101,
        description="d" * 5001,
        tags=[f"tag{index}" for index in range(16)],
        hashtags=["#video"],
    )
    issues = validate_metadata(over, "youtube")
    assert len(issues) == 3
    assert issues[0].startswith("title:")
    assert issues[1].startswith("description:")
    assert issues[2].startswith("tags:")
    at_cap = PublishMetadata(
        title="t" * 100,
        description="d" * 5000,
        tags=[f"tag{index}" for index in range(15)],
        hashtags=[],
    )
    assert validate_metadata(at_cap, "youtube") == []
    assert len(validate_metadata(over, "tiktok")) == 2  # title and description
    assert len(validate_metadata(over, "linkedin")) == 2  # description and tags
    assert validate_metadata(over, "myspace") == ["unknown platform: 'myspace'"]

    with pytest.raises(ValueError, match="unknown platform"):
        build_metadata(topic, summary, platform="myspace")

    # to_dict is JSON-ready and the lists are copies
    payload = to_dict(meta)
    assert payload == {
        "title": meta.title,
        "description": meta.description,
        "tags": meta.tags,
        "hashtags": meta.hashtags,
    }
    payload["tags"].append("mutation")
    assert "mutation" not in meta.tags
    assert to_dict(meta)["tags"] == meta.tags


def test_music_sync() -> None:
    from vicp.core.music_sync import beat_aligned_durations, nearest_beat_for_cuts, snap_cuts_to_beats

    cuts = [1.1, 2.9, 5.0]
    beats = [1.0, 3.0, 5.0]
    plan = snap_cuts_to_beats(cuts, beats, max_snap_s=0.25)
    assert plan.cuts_s == [1.0, 3.0, 5.0]
    assert plan.snapped is True
    assert plan.off_beat == []
    # no beats
    p2 = snap_cuts_to_beats([1.0], [], 0.2)
    assert p2.cuts_s == [1.0] and p2.snapped is False
    # durations
    d = beat_aligned_durations([1.0, 3.0, 5.0], 5.0)
    assert d == [1.0, 2.0, 2.0, 0.0]
    m = nearest_beat_for_cuts([1.0, 2.5], [1.0, 3.0])
    assert m["1.0"] == 0.0
    assert m["2.5"] == 0.5


def test_render_report() -> None:
    import shutil
    import subprocess
    from pathlib import Path

    from vicp.core.render_report import build_report, to_dict, verify_promise

    # missing file
    r = build_report("/nonexistent/render.mp4")
    assert r.ok is False
    assert r.issues
    assert to_dict(r)["ok"] is False

    # ffprobe unavailable (monkeypatch)
    orig_which = shutil.which

    def fake_which(name):
        if name == "ffprobe":
            return None
        return orig_which(name)

    # monkeypatch module-level shutil reference
    import shutil as _shutil

    old = _shutil.which
    _shutil.which = fake_which  # type: ignore[assignment]
    try:
        build_report("/tmp/does_not_matter.mp4")
    finally:
        _shutil.which = old  # type: ignore[assignment]
    # file doesn't exist anyway -> missing file; force existing path trick
    # Instead test ffprobe path by creating an empty file
    p = Path("/tmp/rr_empty.mp4")
    p.write_bytes(b"")
    old = _shutil.which
    _shutil.which = fake_which  # type: ignore[assignment]
    try:
        r3 = build_report(p)
    finally:
        _shutil.which = old  # type: ignore[assignment]
    assert r3.ok is False
    assert any("ffprobe" in i.lower() or "unavailable" in i.lower() for i in r3.issues)

    # real small video if ffmpeg+ffprobe available
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        return
    out = Path("/tmp/rr_test.mp4")
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=320x240:d=1",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=44100:cl=mono",
            "-shortest",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            str(out),
        ],
        capture_output=True,
        check=False,
    )
    if not out.exists():
        return
    r4 = build_report(out, has_subtitles=False)
    assert r4.ok is True or r4.has_video
    assert r4.duration_s > 0
    assert r4.fps is not None
    assert r4.width == 320
    assert r4.height == 240
    assert r4.has_audio is True
    assert r4.frame_count >= 1
    # verify_promise
    v = verify_promise(r4, min_duration_s=0.5)
    assert v == []
    v2 = verify_promise(r4, min_duration_s=10.0)
    assert v2


def test_shot_list() -> None:
    text = (
        "1. Intro wide shot (dur: 4s) [wide]\n"
        "2. Detail close-up (dur: 2.5s) [close]\n"
        "3. Outro with no duration or camera\n"
    )
    shots = parse_shot_list(text)
    assert len(shots) == 3
    assert shots[0] == Shot(index=1, description="Intro wide shot", duration_s=4.0, camera="wide")
    assert shots[1].duration_s == 2.5
    assert shots[1].camera == "close"
    assert shots[2].description == "Outro with no duration or camera"
    assert shots[2].duration_s == 0.0
    assert shots[2].camera == ""

    # camera/duration may appear in any order
    alt = parse_shot_list("1. Foo [cam] (dur: 3s)")
    assert alt[0].description == "Foo"
    assert alt[0].duration_s == 3.0
    assert alt[0].camera == "cam"

    # unnumbered lines get sequential indices
    unnumbered = parse_shot_list("First shot\nSecond shot (dur: 1s)")
    assert [s.index for s in unnumbered] == [1, 2]

    # roundtrip-ish: serialised output re-parses to equivalent shots
    md = to_markdown(shots)
    assert parse_shot_list(md) == shots

    assert total_duration(shots) == 6.5
    assert total_duration([]) == 0.0

    # empty input yields no shots
    assert parse_shot_list("") == []
    assert parse_shot_list("   \n\n  \n") == []
    assert to_markdown([]) == ""


def test_localize_dub() -> None:
    assert len(LOCALES) >= 12
    assert "ar" in LOCALES
    assert LOCALES["ar"].rtl is True
    assert validate_locale("en") is True
    assert validate_locale("zz") is False
    assert "ar" in rtl_locales()

    plan = plan_localization("en", ["es", "fr"], dub=True, subtitle_formats=["srt"])
    assert isinstance(plan, DubPlan)
    assert plan.source_lang == "en"
    assert plan.target_langs == ["es", "fr"]
    assert plan.dub is True
    assert plan.subtitle_formats == ["srt"]
    assert plan.translate is True

    default_plan = plan_localization("en", ["es"])
    assert default_plan.subtitle_formats == ["srt", "vtt"]

    cost = estimate_cost(plan, 2.0, 0.05)
    assert cost == pytest.approx(0.2)

    same = plan_localization("en", ["en"])
    assert same.translate is False


def test_publish_log() -> None:
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        log = PublishLog(Path(d) / "pub.json")
        log.append(
            PublishEntry(
                platform="youtube",
                title="t",
                url="http://x",
                status="published",
            )
        )
        assert len(log.read()) == 1
        assert len(log.for_platform("youtube")) == 1
        assert log.for_platform("tiktok") == []
        assert log.count() == 1
        assert log.count("youtube") == 1
        log.clear()
        assert log.read() == []
        assert log.count() == 0


def test_cost_log() -> None:
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        log = CostLog(Path(d) / "cost.json")
        log.append(CostEntry(provider="openai", capability="tts", amount_usd=0.1))
        log.append(CostEntry(provider="openai", capability="image", amount_usd=0.2))
        log.append(CostEntry(provider="replicate", capability="tts", amount_usd=0.05))
        assert len(log.read()) == 3
        assert log.total_usd() == pytest.approx(0.35)
        assert log.by_provider() == {"openai": pytest.approx(0.3), "replicate": pytest.approx(0.05)}
        assert log.by_capability() == {"tts": pytest.approx(0.15), "image": pytest.approx(0.2)}
        log.clear()
        assert log.read() == []
        assert log.total_usd() == 0.0


def test_version_diff() -> None:
    from vicp.core.version_diff import VersionDiff, diff_content, diff_versions, summarize

    diff = diff_versions(["a.txt", "b.txt", "b.txt"], ["b.txt", "c.txt"])
    assert diff.added == ["c.txt"]
    assert diff.removed == ["a.txt"]
    assert diff.unchanged == ["b.txt"]
    assert diff.changed == []
    assert isinstance(diff, VersionDiff)

    content = diff_content("alpha\nbeta\ngamma\n", "beta\ngamma\ndelta\n")
    assert content["added_lines"] == ["delta"]
    assert content["removed_lines"] == ["alpha"]
    assert content["unchanged_lines"] == ["beta", "gamma"]

    # empty inputs are handled gracefully
    empty = diff_versions([], [])
    assert empty.added == [] and empty.removed == [] and empty.changed == [] and empty.unchanged == []
    assert diff_content("", "") == {
        "added_lines": [],
        "removed_lines": [],
        "unchanged_lines": [],
    }

    assert summarize(diff) == "added 1, removed 1, changed 0, unchanged 1"


def test_script_check() -> None:
    from vicp.core.script_check import (
        ScriptReport,
        check_script,
        hook_score,
        reading_time,
    )

    assert reading_time(["hello world"], 150.0) == 2 / 150.0 * 60.0
    assert reading_time([], 150.0) == 0.0
    assert reading_time(["a b c"], 0.0) == 0.0

    assert 0.0 <= hook_score("") <= 1.0
    assert 0.0 <= hook_score("What is 5?") <= 1.0
    assert hook_score("Short?") >= hook_score("this is a very long hook line with many words in it")

    lines = ["", " ".join(["word"] * 45), "no cta here"]
    report = check_script(lines)
    assert isinstance(report, ScriptReport)
    assert report.word_count == 48
    assert report.reading_time_s == 48 / 150.0 * 60.0
    assert report.has_hook is False
    assert any("empty" in i.lower() for i in report.issues)
    assert any("too long" in i.lower() for i in report.issues)
    assert any("cta" in i.lower() for i in report.issues)

    clean = ["Short hook?", "Some body text here.", "Subscribe now!"]
    r2 = check_script(clean)
    assert r2.has_hook is True
    assert r2.issues == []

    r3 = check_script(["one two three four five", "body", "like"], hook_max_words=3)
    assert r3.has_hook is False


def test_batch_render() -> None:
    from vicp.core.batch_render import BatchPlan, RenderJob, partition, plan_batch, validate_jobs

    jobs = [
        {"id": "a", "timeline_path": "t1.json", "output_path": "out1.mp4", "start_f": 0, "end_f": 30},
        {"id": "b", "timeline_path": "t2.json", "output_path": "out2.mp4", "start_f": 10, "end_f": 40},
    ]
    assert validate_jobs(jobs) == []
    assert validate_jobs([{"id": "x"}])  # missing fields
    plan = plan_batch(jobs)
    assert isinstance(plan, BatchPlan)
    assert len(plan.jobs) == 2
    assert all(isinstance(j, RenderJob) for j in plan.jobs)
    assert plan.total_frames == 30 + 30
    assert plan.estimated_seconds == 60 / 30.0
    # invalid raises
    try:
        plan_batch([{"id": "z"}])
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")
    # partition round-robin
    buckets = partition(jobs, 2)
    assert len(buckets) == 2
    assert [j["id"] for j in buckets[0]] == ["a"]
    assert [j["id"] for j in buckets[1]] == ["b"]
    buckets3 = partition(jobs, 3)
    assert len(buckets3) == 3
    assert buckets3[2] == []


def test_frame_sampler() -> None:
    plan = plan_samples(10.0, 5, "uniform")
    assert isinstance(plan, SamplePlan)
    assert plan.count == 5
    assert plan.positions[0] == 0.0
    assert plan.positions[-1] == 10.0
    assert len(plan.positions) == 5

    kf = plan_samples(10.0, 5, "keyframes")
    assert kf.positions[0] == 0.0
    assert kf.positions[-1] == 10.0
    assert 2.5 in kf.positions
    assert 5.0 in kf.positions
    assert 7.5 in kf.positions

    # clamp
    clamped = clamp_positions([-1.0, 3.0, 100.0], 10.0)
    assert clamped == [0.0, 3.0, 10.0]

    # grid
    assert contact_sheet_grid(1) == (1, 1)
    assert contact_sheet_grid(4) == (2, 2)
    assert contact_sheet_grid(9) == (3, 3)
    assert contact_sheet_grid(10)[0] == 4


def test_shot_validator() -> None:
    # valid shot
    r = validate_shot({"description": "intro", "shot_type": "wide", "duration_s": 4.0, "start": 0, "end": 4})
    assert isinstance(r, ShotValidation)
    assert r.ok is True
    assert r.errors == []

    # missing description
    r2 = validate_shot({})
    assert r2.ok is False
    assert any("description" in e for e in r2.errors)

    # invalid shot_type
    r3 = validate_shot({"description": "x", "shot_type": "bogus"})
    assert r3.ok is False
    assert any("shot_type" in e for e in r3.errors)

    # non-positive duration
    r4 = validate_shot({"description": "x", "duration_s": 0})
    assert r4.ok is False
    assert any("duration_s" in e for e in r4.errors)

    # negative start/end
    r5 = validate_shot({"description": "x", "start": -1})
    assert r5.ok is False
    r6 = validate_shot({"description": "x", "end": -2})
    assert r6.ok is False

    # list aggregation
    res = validate_shot_list([{"description": "a"}, {"shot_type": "bogus"}])
    assert res["count"] == 2
    assert res["ok"] is False
    assert any("shot[1]" in e for e in res["errors"])
    ok_res = validate_shot_list([{"description": "a"}, {"description": "b"}])
    assert ok_res["ok"] is True
    assert ok_res["errors"] == []

    # fix_shot
    fixed = fix_shot({})
    assert fixed["description"] == "untitled"
    assert fixed["shot_type"] == "medium"
    assert fixed["duration_s"] == 3.0
    assert fix_shot({"description": "x"})["description"] == "x"
    # does not mutate original
    orig = {"description": ""}
    out = fix_shot(orig)
    assert orig["description"] == ""
    assert out is not orig


def test_palette_match() -> None:
    import tempfile
    from pathlib import Path

    from PIL import Image

    from vicp.core.palette_match import PaletteMatch, distance, dominant_colors, match_palette

    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "img.png"
        Image.new("RGB", (32, 24), (128, 64, 32)).save(src)
        # dominant colors count
        doms = dominant_colors(str(src), k=5)
        assert len(doms) == 5
        assert all(isinstance(c, tuple) and len(c) == 3 for c in doms)

        red_palette = [(255, 0, 0), (128, 0, 0), (64, 0, 0), (32, 0, 0), (16, 0, 0)]
        blue_palette = [(0, 0, 255), (0, 0, 128), (0, 0, 64), (0, 0, 32), (0, 0, 16)]
        palettes = {"red": red_palette, "blue": blue_palette}
        # image is brownish/orange; neither exact, but match returns a PaletteMatch
        m = match_palette(str(src), palettes)
        assert isinstance(m, PaletteMatch)
        assert m.palette_name in palettes
        assert m.distance >= 0.0
        assert len(m.dominant_colors) == 5
        assert 0.0 <= m.confidence <= 1.0

        # distance identical sets is zero
        assert distance(red_palette, red_palette) == 0.0
        # distance different sets is positive
        assert distance(red_palette, blue_palette) > 0.0


def test_transition_planner() -> None:
    from vicp.core.transition_planner import (
        TransitionChoice,
        by_name,
        plan_transitions,
        validate_choices,
    )

    shots = [
        {"id": 1, "tags": ["a"]},
        {"id": 2, "tags": ["a"]},
        {"id": 3, "tags": ["b"]},
        {"id": 4, "tags": ["b"], "transition": "zoom_punch"},
    ]
    choices = plan_transitions(shots)
    assert len(choices) == 3
    assert isinstance(choices[0], TransitionChoice)
    assert choices[0].transition == "crossfade"
    assert choices[0].from_shot == shots[0]
    assert choices[0].to_shot == shots[1]
    assert choices[1].transition == "whip_pan"
    assert choices[2].transition == "zoom_punch"

    # explicit transition on outgoing shot wins
    shots2 = [{"tags": ["x"], "transition": "flash"}, {"tags": ["y"]}]
    c2 = plan_transitions(shots2)
    assert c2[0].transition == "flash"

    # last pair fades to black when same topic
    shots3 = [{"tags": ["z"]}, {"tags": ["z"]}]
    c3 = plan_transitions(shots3, default="crossfade")
    assert c3[0].transition == "fade_black"

    # validate
    assert validate_choices(choices[:2]) == []
    bad = TransitionChoice(
        from_shot=shots[0],
        to_shot=shots[1],
        transition="nope",
        duration_f=0,
        reason="test",
    )
    errs = validate_choices([bad])
    assert errs
    assert any("unknown" in e for e in errs)
    assert any("non-positive" in e for e in errs)

    # by_name
    assert by_name("whip_pan") == "whip_pan"
    assert by_name("totally_unknown") == "crossfade"


def test_project_scan() -> None:
    import tempfile
    from pathlib import Path

    from vicp.core.project_scan import scan_project, summary

    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "a.mp4").write_bytes(b"\x00" * 10)
        (root / "b.wav").write_bytes(b"\x00" * 5)
        (root / "c.png").write_bytes(b"\x00" * 3)
        (root / "script.txt").write_text("hi")
        inv = scan_project(root)
        assert len(inv.files) == 4
        assert len(inv.by_kind("video")) == 1
        assert len(inv.by_kind("audio")) == 1
        assert len(inv.by_kind("image")) == 1
        s = summary(inv)
        assert s["total_files"] == 4
        assert s["by_kind"]["video"] == 1
    # missing dir
    inv2 = scan_project("/nonexistent/path")
    assert inv2.files == []


def test_render_queue_plan() -> None:
    from vicp.core.render_queue import plan_queue

    q = plan_queue(
        [
            {"id": "a", "timeline_path": "t.json", "output_path": "a.mp4"},
            {"timeline_path": "t2.json", "output_path": "b.mp4"},
        ]
    )
    assert q.summary()["total"] == 2
    assert q.pending()[0].id == "a"
    q.mark("a", "done")
    assert q.summary()["done"] == 1
    assert q.summary()["pending"] == 1


def test_subtitle_burn_missing() -> None:
    from vicp.core.subtitle_burn import burn_subtitles

    r = burn_subtitles("/nonexistent.mp4", "/nonexistent.srt", "/tmp/out.mp4")
    assert r["ok"] is False


def test_film_html_roundtrip() -> None:
    from vicp.core.film_html import extract_overrides, parse_film_html, timeline_to_film_html
    from vicp.core.schemas import Layer, TextSource, Timeline

    tl = Timeline(
        fps=30,
        width=320,
        height=180,
        duration_f=30,
        layers=[Layer(id="t", start_f=0, end_f=30, source=TextSource(text="Hi"))],
    )
    html = timeline_to_film_html(tl, "t")
    assert "stage" in html
    parsed = parse_film_html(html)
    assert parsed["width"] == 320 and parsed["height"] == 180
    ov = extract_overrides(html)
    assert ov.get("version") == 1
    assert extract_overrides("<html></html>") == {}


def test_film_html_source_elements() -> None:
    from types import SimpleNamespace

    from vicp.core.film_html import timeline_to_film_html
    from vicp.core.schemas import AudioTrack, ColorSource, ImageSource, Layer, TextSource, Timeline, VideoSource

    def export(*layers: Layer, audio: list[AudioTrack] | None = None) -> str:
        tl = Timeline(fps=30, width=320, height=180, duration_f=30, layers=list(layers), audio=audio or [])
        return timeline_to_film_html(tl, "t")

    def layer(layer_id: str, source: object) -> Layer:
        return Layer.model_construct(id=layer_id, start_f=0, end_f=30, source=source)

    video = export(layer("v", VideoSource(asset="v.mp4", loop=True)))
    assert "<video " in video and 'src="v.mp4"' in video
    assert 'data-muted="true"' in video and 'data-autoplay="true"' in video
    assert 'data-at="0.000" data-end="1.000"' in video

    image = export(layer("i", ImageSource(asset="i.png")))
    assert "<img " in image and 'src="i.png"' in image

    # timeline audio tracks become hidden <audio> clips
    audio = export(audio=[AudioTrack(asset="a.wav", duration_s=2.0, role="voice")])
    assert '<section data-track="audio" data-kind="audio" hidden>' in audio
    assert "<audio " in audio and 'src="a.wav"' in audio and 'data-role="voice"' in audio

    # an audio-kind layer is hidden too
    audio_layer = export(layer("a", SimpleNamespace(kind="audio", asset="a.mp3")))
    assert '<div class="audio" id="a" hidden><audio src="a.mp3"' in audio_layer

    # text is escaped into a text div
    text = export(layer("t", TextSource(text="Hi <b> & 'q'")))
    assert '<div class="text"' in text
    assert "Hi &lt;b&gt; &amp; &#x27;q&#x27;" in text

    # page-like sources become iframes
    page = export(layer("p", SimpleNamespace(kind="page", asset="p.html")))
    assert '<iframe src="p.html"' in page

    # unknown sources fall back to a plain div
    unknown = export(layer("c", ColorSource(color="#ff0000")))
    assert '<div class="clip"' in unknown and "<video" not in unknown


def test_film_overrides_roundtrip() -> None:
    from vicp.core.film_html import (
        apply_overrides,
        extract_overrides,
        override_for,
        remove_override,
        set_override,
        timeline_to_film_html,
        validate_overrides,
    )
    from vicp.core.schemas import Layer, TextSource, Timeline

    tl = Timeline(
        fps=30,
        width=320,
        height=180,
        duration_f=30,
        layers=[Layer(id="t", start_f=0, end_f=30, source=TextSource(text="Hi"))],
    )
    html = timeline_to_film_html(tl, "t")
    clip_markup = next(line for line in html.splitlines() if "data-at=" in line)
    assert clip_markup in html

    # set_override merges into one clip and round-trips through extract_overrides
    html = set_override(html, "t", {"volume": 0.5})
    html = set_override(html, "t", {"at": 1.0})
    assert override_for(html, "t") == {"volume": 0.5, "at": 1.0}
    assert override_for(html, "missing") == {}
    assert extract_overrides(html)["edits"] == {"t": {"volume": 0.5, "at": 1.0}}
    assert clip_markup in html  # re-serialising the block never touches the film markup

    # apply_overrides: overrides win on conflict, existing values survive where omitted
    merged = apply_overrides(html, {"edits": {"t": {"volume": 0.9}, "u": {"scale": 2.0}}})
    edits = extract_overrides(merged)["edits"]
    assert edits["t"] == {"volume": 0.9, "at": 1.0}
    assert edits["u"] == {"scale": 2.0}
    assert extract_overrides(merged)["version"] == 1

    # remove_override drops one clip only, and is a no-op without a block
    removed = remove_override(merged, "t")
    assert override_for(removed, "t") == {}
    assert override_for(removed, "u") == {"scale": 2.0}
    assert remove_override("<html></html>", "t") == "<html></html>"

    # a film without an overrides block gains one; a value cannot close the script tag
    bare = '<html><head></head><body><div class="clip">t</div></body></html>'
    assert extract_overrides(bare) == {}
    with_block = set_override(bare, "t", {"text": "</script>"})
    assert override_for(with_block, "t") == {"text": "</script>"}
    assert '<div class="clip">t</div>' in with_block

    # validate: unknown top-level keys, non-dict clips, non-serialisable values
    assert validate_overrides({"version": 1, "edits": {"t": {"volume": 0.5}}}) == []
    errors = validate_overrides({"version": "1", "bogus": True, "edits": {"t": 5, "u": {"bad": {1, 2}}}})
    assert any("bogus" in e for e in errors)
    assert any("'version'" in e for e in errors)
    assert any("clip 't'" in e for e in errors)
    assert any("serialisable" in e for e in errors)
    assert validate_overrides({"edits": []})


def test_budget_modes() -> None:
    # observe: always allowed even when over
    d = decide(BudgetMode.OBSERVE, 10.0, 5.0, 1.0)
    assert isinstance(d, BudgetDecision)
    assert d.allowed is True
    assert d.mode == BudgetMode.OBSERVE

    # warn: allowed, reason set when over
    d2 = decide(BudgetMode.WARN, 4.0, 5.0, 2.0)
    assert d2.allowed is True
    assert d2.reason != ""
    d3 = decide(BudgetMode.WARN, 1.0, 5.0, 1.0)
    assert d3.allowed is True
    assert d3.reason == ""

    # cap: blocked when over
    d4 = decide(BudgetMode.CAP, 4.0, 5.0, 2.0)
    assert d4.allowed is False
    d5 = decide(BudgetMode.CAP, 1.0, 5.0, 1.0)
    assert d5.allowed is True

    # mode_from_str
    assert mode_from_str("observe") == BudgetMode.OBSERVE
    assert mode_from_str("WARN") == BudgetMode.WARN
    try:
        mode_from_str("nope")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")

    # is_over_budget
    assert is_over_budget(6.0, 5.0) is True
    assert is_over_budget(4.0, 5.0) is False


def test_slideshow_risk() -> None:
    from vicp.core.slideshow_risk import DIMS, SlideshowRisk, score, to_dict, verdict_for

    assert len(DIMS) == 6
    dims = dict.fromkeys(DIMS, 0.1)
    r = score(dims)
    assert isinstance(r, SlideshowRisk)
    assert r.total == pytest.approx(0.1)
    assert r.verdict == "strong"
    # verdict boundaries
    assert verdict_for(0.0) == "strong"
    assert verdict_for(0.24) == "strong"
    assert verdict_for(0.25) == "acceptable"
    assert verdict_for(0.49) == "acceptable"
    assert verdict_for(0.5) == "revise"
    assert verdict_for(0.74) == "revise"
    assert verdict_for(0.75) == "fail"
    assert verdict_for(1.0) == "fail"
    # to_dict
    d = to_dict(r)
    assert set(d.keys()) == {"dims", "total", "verdict"}
    assert d["dims"] == dims
    # validation: unknown dim
    try:
        score({"foo": 0.1})
    except ValueError:
        pass
    else:
        raise AssertionError("unknown dim should raise")
    # out of range
    for bad in (-0.1, 1.1):
        try:
            score({"repetition": bad})
        except ValueError:
            pass
        else:
            raise AssertionError("out of range should raise")
    # empty
    try:
        score({})
    except ValueError:
        pass
    else:
        raise AssertionError("empty should raise")


def test_scoring() -> None:
    from vicp.core.scoring import ProviderScore, ScoreWeights, explain, rank_providers, score_provider

    dims = {
        "task_fit": 1.0,
        "output_quality": 0.8,
        "control": 0.6,
        "reliability": 0.9,
        "cost_efficiency": 0.7,
        "latency": 0.5,
        "continuity": 0.4,
    }
    score = score_provider("p1", dims)
    assert isinstance(score, ProviderScore)
    assert score.provider == "p1"
    assert 0.0 <= score.total <= 1.0
    expected = 1.0 * 0.30 + 0.8 * 0.20 + 0.6 * 0.15 + 0.9 * 0.15 + 0.7 * 0.10 + 0.5 * 0.05 + 0.4 * 0.05
    assert abs(score.total - expected) < 1e-9
    assert score.explanation == explain(score)

    # custom weights
    w = ScoreWeights(
        task_fit=1.0, output_quality=0.0, control=0.0, reliability=0.0, cost_efficiency=0.0, latency=0.0, continuity=0.0
    )
    s2 = score_provider("p2", {"task_fit": 0.25}, weights=w)
    assert abs(s2.total - 0.25) < 1e-9

    # rank
    a = score_provider("alpha", dims)
    b = score_provider("beta", dict.fromkeys(dims, 0.0))
    ranked = rank_providers([b, a])
    assert [s.provider for s in ranked] == ["alpha", "beta"]

    # tie-break by provider name
    t1 = score_provider("zebra", dict.fromkeys(dims, 0.5))
    t2 = score_provider("alpha", dict.fromkeys(dims, 0.5))
    ranked2 = rank_providers([t1, t2])
    assert [s.provider for s in ranked2] == ["alpha", "zebra"]

    # explain
    text = explain(score)
    assert "Provider: p1" in text
    assert "Total:" in text
    assert "task_fit" in text

    # validation errors
    import pytest

    with pytest.raises(ValueError):
        score_provider("bad", {"task_fit": 1.5})
    with pytest.raises(ValueError):
        score_provider("bad", {"nope": 0.5})
    with pytest.raises(ValueError):
        score_provider("bad", {"task_fit": -0.1})


def test_runtime_lock() -> None:
    import tempfile
    from pathlib import Path

    from vicp.core.runtime_lock import RuntimeLock, RuntimeLockStore

    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "lock.json"
        store = RuntimeLockStore(path)
        assert store.get() is None
        assert store.is_locked() is False
        lock = store.lock("local", by="alice")
        assert isinstance(lock, RuntimeLock)
        assert lock.runtime == "local"
        assert lock.locked_by == "alice"
        assert isinstance(lock.locked_at, float)
        assert store.is_locked() is True
        assert store.get() is not None
        assert store.get().runtime == "local"  # type: ignore[union-attr]

        # persistence
        store2 = RuntimeLockStore(path)
        assert store2.get() is not None
        assert store2.get().runtime == "local"  # type: ignore[union-attr]

        # swap rejected when different
        allowed, reason = store.swap_attempted("cloud")
        assert allowed is False
        assert "local" in reason

        # swap allowed when same
        allowed2, _ = store.swap_attempted("local")
        assert allowed2 is True

        # swap allowed when unlocked
        store.unlock()
        assert store.is_locked() is False
        assert store.get() is None
        allowed3, _ = store.swap_attempted("cloud")
        assert allowed3 is True


def test_selectors() -> None:
    caps = list_capabilities()
    assert "tts" in caps
    assert "image" in caps
    assert "video" in caps
    assert "music" in caps
    assert "stock" in caps

    chain = FALLBACKS["tts"]
    assert isinstance(chain, FallbackChain)
    assert chain.capability == "tts"
    assert chain.providers

    # user preference wins when available
    assert select("tts", ["piper", "coqui"], user_pref="piper") == "piper"
    # user preference ignored when unavailable -> fallback
    assert select("tts", [chain.providers[1]], user_pref="nope") == chain.providers[1]
    # first available in chain
    assert select("tts", [chain.providers[1]]) == chain.providers[1]
    # none available
    assert select("tts", ["definitely-not-a-provider"]) is None
    assert select("no-such-capability", ["coqui"]) is None

    # find_fallback returns next available
    assert find_fallback("tts", chain.providers[0], [chain.providers[1]]) == chain.providers[1]
    # none when nothing after / available
    assert find_fallback("tts", chain.providers[-1], []) is None
    assert find_fallback("no-such-capability", "x", ["y"]) is None
    assert find_fallback("tts", "not-a-provider", [chain.providers[0]]) is None

    # register adds/updates
    register("test_selector_cap", ["alpha", "beta"])
    assert "test_selector_cap" in list_capabilities()
    assert select("test_selector_cap", ["beta"]) == "beta"
    assert find_fallback("test_selector_cap", "alpha", ["beta"]) == "beta"
    assert find_fallback("test_selector_cap", "alpha", []) is None

    fc = FallbackChain(capability="custom", providers=["x", "y"])
    assert fc.capability == "custom"
    assert fc.providers == ["x", "y"]


def test_env_keys() -> None:
    from vicp.core.env_keys import (
        dump_env,
        get_key,
        mask_value,
        parse_env,
        set_key,
        validate_required,
    )

    text = '# comment\n\nFOO=bar\nBAZ="qux"\n'
    env = parse_env(text)
    assert env == {"FOO": "bar", "BAZ": "qux"}

    out = dump_env(env)
    assert out == "FOO=bar\nBAZ=qux\n"
    assert parse_env(out) == env

    assert get_key(env, "FOO") == "bar"
    assert get_key(env, "MISSING") is None
    assert get_key(env, "MISSING", "d") == "d"

    updated = set_key(env, "NEW", "v")
    assert updated == {"FOO": "bar", "BAZ": "qux", "NEW": "v"}
    assert env == {"FOO": "bar", "BAZ": "qux"}  # original unchanged

    assert validate_required(env, ["FOO", "NOPE"]) == ["NOPE"]
    assert validate_required({"FOO": "", "BAR": "x"}, ["FOO", "BAR"]) == ["FOO"]

    assert mask_value("abcdefghij") == "abcd**ghij"
    assert mask_value("short") == "*****"


def test_screen_capture() -> None:
    assert len(METHODS) >= 4
    names = {m.name for m in METHODS}
    assert "ffmpeg_x11grab" in names
    assert "ffmpeg_avfoundation" in names
    assert "ffmpeg_gdigrab" in names
    assert "playwright" in names

    # validate_method
    assert validate_method("playwright") is True
    assert validate_method("nope") is False

    # list_methods without filter
    assert len(list_methods()) == len(METHODS)

    # filter by platform includes cross-platform
    linux_methods = list_methods("linux")
    assert any(m.name == "ffmpeg_x11grab" for m in linux_methods)
    assert any(m.name == "playwright" for m in linux_methods)
    assert all(m.platform in ("linux", "all") for m in linux_methods)

    mac_methods = list_methods("macos")
    assert any(m.name == "ffmpeg_avfoundation" for m in mac_methods)

    win_methods = list_methods("windows")
    assert any(m.name == "ffmpeg_gdigrab" for m in win_methods)

    # select_method picks highest priority available
    m = select_method("linux")
    assert m is not None
    assert m.name == "ffmpeg_x11grab"

    # available allow-list
    m2 = select_method("linux", available=["playwright"])
    assert m2 is not None
    assert m2.name == "playwright"

    # no available
    assert select_method("linux", available=[]) is None

    # unknown platform
    assert select_method("bogus") is None

    # dataclass fields
    cm = CaptureMethod(name="x", platform="linux", available=True, priority=1)
    assert cm.name == "x"


def test_character_design() -> None:
    from vicp.core.character_design import (
        CharacterDesign,
        from_dict,
        to_dict,
        validate,
    )

    bad = CharacterDesign(id="", name="", palette=[], proportions={"head": 0.0})
    errors = validate(bad)
    assert errors
    assert any("id" in e for e in errors)
    assert any("name" in e for e in errors)
    assert any("palette" in e for e in errors)
    assert any("proportion" in e for e in errors)

    good = CharacterDesign(
        id="hero",
        name="Hero",
        palette=["#ffffff", "#000000"],
        style="toon",
        silhouette="tall",
        proportions={"head": 1.0, "body": 2.0},
        notes="ok",
    )
    assert validate(good) == []

    invalid_prop = CharacterDesign(id="x", name="y", palette=["#000"], proportions={"leg": -1.0})
    assert validate(invalid_prop)

    roundtrip = from_dict(to_dict(good))
    assert roundtrip == good


def test_pose_library() -> None:
    from vicp.core.pose_library import (
        Pose,
        PoseLibrary,
        from_dict,
        get_pose,
        to_dict,
        validate,
    )

    lib = PoseLibrary(
        character_id="c1",
        poses=[Pose(name="idle", joints={"head": (0.0, 1.0)}, expression="neutral", transition_hint="snap")],
    )
    assert validate(lib) == []
    assert get_pose(lib, "idle") is not None
    assert get_pose(lib, "missing") is None

    # empty character_id
    bad = PoseLibrary(character_id="", poses=[Pose(name="idle", joints={"head": (0.0, 1.0)})])
    assert validate(bad)

    # duplicate pose names
    dup = PoseLibrary(
        character_id="c1",
        poses=[
            Pose(name="idle", joints={"head": (0.0, 1.0)}),
            Pose(name="idle", joints={"head": (0.0, 1.0)}),
        ],
    )
    assert any("duplicate" in e for e in validate(dup))

    # empty joints
    empty = PoseLibrary(character_id="c1", poses=[Pose(name="idle", joints={})])
    assert any("empty" in e for e in validate(empty))

    # roundtrip
    data = to_dict(lib)
    assert from_dict(data) == lib


def test_character_qa() -> None:
    from vicp.core.character_qa import CharacterQA, build_qa, from_dict, to_dict

    # pass
    qa = build_qa("c1", True, True, True, ["none"])
    assert isinstance(qa, CharacterQA)
    assert qa.verdict == "pass"
    assert qa.issues == ["none"]

    # fail
    qa2 = build_qa("c2", True, False, True)
    assert qa2.verdict == "fail"
    assert qa2.issues == []

    # roundtrip
    d = to_dict(qa)
    assert d["character_id"] == "c1"
    assert d["verdict"] == "pass"
    qa3 = from_dict(d)
    assert qa3 == qa
    assert to_dict(qa3) == d


def test_action_timeline() -> None:
    from vicp.core.action_timeline import (
        Action,
        ActionTimeline,
        from_dict,
        to_dict,
        total_duration_f,
        validate,
    )

    tl = ActionTimeline(character_id="c1", actions=[Action("idle", 0, 30), Action("wave", 30, 60)])
    assert validate(tl) == []
    assert total_duration_f(tl) == 60

    bad = ActionTimeline(character_id="", actions=[Action("x", 10, 10), Action("y", 5, 15, "nope")])
    errors = validate(bad)
    assert errors
    assert any("character_id" in e for e in errors)
    assert any("non-positive" in e for e in errors)
    assert any("overlap" in e for e in errors)
    assert any("unknown easing" in e for e in errors)

    d = to_dict(tl)
    assert d["character_id"] == "c1"
    assert d["fps"] == 30
    assert len(d["actions"]) == 2
    rt = from_dict(d)
    assert rt == tl
    assert to_dict(rt) == d


def test_rig_plan() -> None:
    from vicp.core.rig_plan import RigPart, RigPlan, from_dict, to_dict, validate

    bad = RigPlan(
        character_id="",
        parts=[
            RigPart(name="a", pivot=(0.0, 0.0), parent="missing"),
            RigPart(name="a", pivot=(1.0, 1.0)),
        ],
        views=[],
    )
    errors = validate(bad)
    assert errors
    assert any("character_id" in e for e in errors)
    assert any("duplicate" in e for e in errors)
    assert any("unknown parent" in e for e in errors)
    assert any("views" in e for e in errors)

    good = RigPlan(
        character_id="hero",
        parts=[
            RigPart(name="root", pivot=(0.0, 0.0), constraints=["root"]),
            RigPart(name="arm", pivot=(1.0, 2.0), parent="root", constraints=["ik"]),
        ],
        views=["front", "side"],
    )
    assert validate(good) == []

    roundtrip = from_dict(to_dict(good))
    assert roundtrip == good


def test_screen_capture_unavailable(monkeypatch) -> None:
    from vicp.core import screen_capture as sc

    monkeypatch.setattr(
        sc,
        "METHODS",
        [CaptureMethod(name="ghost", platform="linux", available=False, priority=10)],
    )
    assert sc.select_method("linux") is None
    assert len(sc.list_methods("linux")) == 1
    monkeypatch.undo()


def test_face_enhance() -> None:
    p = plan_face()
    assert p.model == "gfpgan"
    assert p.strength == 0.5
    assert validate_face(p) == []
    f = ffmpeg_filter(p)
    assert "unsharp" in f
    assert "hqdn3d" in f
    assert to_dict_face(p)["model"] == "gfpgan"

    bad = FaceEnhancePlan(strength=2.0)
    assert validate_face(bad)
    assert any("strength" in e for e in validate_face(bad))


def test_screen_recorder() -> None:
    p = plan_screen()
    assert p.method == "ffmpeg_x11grab"
    assert p.region is None
    assert p.fps == 30
    assert p.cursor is True
    assert p.audio is False
    assert validate_screen(p) == []

    bad = plan_screen(method="ffmpeg_x11grab", fps=1)
    # force invalid for validate
    bad.method = "nope"
    bad.fps = 0
    bad.region = (1, 2, 0, 4)
    bad.cursor = "yes"  # type: ignore[assignment]
    bad.audio = "no"  # type: ignore[assignment]
    errors = validate_screen(bad)
    assert errors

    region_plan = plan_screen(region=(10, 20, 320, 240), fps=15, cursor=False, audio=True)
    assert region_plan.region == (10, 20, 320, 240)
    cmd = ffmpeg_command(region_plan, "out.mp4")
    assert cmd[0] == "ffmpeg"
    assert "out.mp4" in cmd
    assert "-video_size" in cmd
    assert "320x240" in cmd
    assert True

    pw = plan_screen(method="playwright")
    assert ffmpeg_command(pw, "out.mp4") == []

    d = to_dict_screen(plan_screen())
    assert d["method"] == "ffmpeg_x11grab"
    assert isinstance(d, dict)


def test_screen_record_success(tmp_path: Path, monkeypatch) -> None:
    import subprocess

    from vicp.core import screen_recorder as sr

    calls: list[tuple[list[str], dict]] = []

    def fake_run(args, **kwargs):
        calls.append((args, kwargs))
        Path(args[-1]).write_bytes(b"fake capture")
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(sr.subprocess, "run", fake_run)
    out = str(tmp_path / "capture.mp4")
    result = record(plan_screen(region=(10, 20, 320, 240), fps=15), out, 5.0)
    assert result == {"ok": True, "out": out, "duration_s": 5.0, "error": None}
    assert Path(out).read_bytes() == b"fake capture"

    argv, kwargs = calls[0]
    assert argv[0] == "ffmpeg"
    # the planned argv is kept, with -t inserted right before the output
    assert argv[:-3] == ffmpeg_command(plan_screen(region=(10, 20, 320, 240), fps=15), out)[:-1]
    assert argv[-3:] == ["-t", "5.0", out]
    assert kwargs["timeout"] == 35.0  # default: duration + 30 s
    assert kwargs["check"] is False

    # custom binary and timeout win
    result = record(plan_screen(), str(tmp_path / "b.mp4"), 1, timeout_s=2.5, ffmpeg="/opt/ff")
    assert result["ok"] is True
    argv, kwargs = calls[1]
    assert argv[0] == "/opt/ff"
    assert "-t" in argv
    assert kwargs["timeout"] == 2.5


def test_screen_record_failures(monkeypatch) -> None:
    import subprocess

    from vicp.core import screen_recorder as sr

    def fake_timeout(args, **kwargs):
        raise subprocess.TimeoutExpired(args, kwargs.get("timeout"))

    monkeypatch.setattr(sr.subprocess, "run", fake_timeout)
    result = record(plan_screen(), "out.mp4", 2.0)
    assert result == {"ok": False, "out": "out.mp4", "duration_s": 2.0, "error": "capture timed out after 32 s"}

    def fake_failure(args, **kwargs):
        return subprocess.CompletedProcess(args, 1, "", "Cannot open display :0.0")

    monkeypatch.setattr(sr.subprocess, "run", fake_failure)
    result = record(plan_screen(), "out.mp4", 1.0)
    assert result["ok"] is False
    assert "Cannot open display" in result["error"]

    # an ffmpeg that fails without saying anything still explains itself
    def fake_silent_failure(args, **kwargs):
        return subprocess.CompletedProcess(args, 2, "", "")

    monkeypatch.setattr(sr.subprocess, "run", fake_silent_failure)
    result = record(plan_screen(), "out.mp4", 1.0)
    assert result["ok"] is False
    assert "code 2" in result["error"]

    def fake_oserror(args, **kwargs):
        raise FileNotFoundError("ffmpeg")

    monkeypatch.setattr(sr.subprocess, "run", fake_oserror)
    result = record(plan_screen(), "out.mp4", 1.0)
    assert result["ok"] is False
    assert "ffmpeg" in result["error"]


def test_screen_record_never_raises(monkeypatch) -> None:
    from vicp.core import screen_recorder as sr

    def fail_run(args, **kwargs):
        raise AssertionError("a recording must never start")

    monkeypatch.setattr(sr.subprocess, "run", fail_run)
    for bad in (0, -1.0, float("nan"), True, "5"):
        result = record(plan_screen(), "out.mp4", bad)
        assert result["ok"] is False
        assert "duration_s" in result["error"]
    result = record(plan_screen(), "out.mp4", 1.0, timeout_s=0)
    assert result["ok"] is False
    assert "timeout_s" in result["error"]

    # an invalid plan is reported, not raised
    bad_plan = plan_screen()
    bad_plan.fps = 0
    result = record(bad_plan, "out.mp4", 1.0)
    assert result["ok"] is False
    assert "fps" in result["error"]

    # playwright plans have no ffmpeg argv to run
    result = record(plan_screen(method="playwright"), "out.mp4", 1.0)
    assert result["ok"] is False
    assert "playwright" in result["error"]


def test_screen_record_available(monkeypatch) -> None:
    from vicp.core import screen_recorder as sr

    # the module probe is a plain importlib lookup
    assert sr._module_available("json") is True
    assert sr._module_available("definitely-not-a-module-xyz") is False

    # playwright depends on the module, not on the platform
    monkeypatch.setattr(sr, "_module_available", lambda name: False)
    ok, reason = record_available(plan_screen(method="playwright"))
    assert ok is False
    assert "playwright" in reason
    monkeypatch.setattr(sr, "_module_available", lambda name: True)
    ok, reason = record_available(plan_screen(method="playwright"))
    assert ok is True
    assert "playwright" in reason

    # an invalid plan is reported before any host check
    bad = plan_screen()
    bad.fps = 0
    ok, reason = record_available(bad)
    assert ok is False
    assert "fps" in reason

    # x11grab: linux + DISPLAY + ffmpeg
    monkeypatch.setattr(sr.sys, "platform", "linux")
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(sr.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    ok, reason = record_available(plan_screen())
    assert ok is True
    assert "x11grab" in reason

    monkeypatch.delenv("DISPLAY")
    ok, reason = record_available(plan_screen())
    assert ok is False
    assert "DISPLAY" in reason

    # the method must match the platform
    monkeypatch.setattr(sr.sys, "platform", "darwin")
    ok, reason = record_available(plan_screen())
    assert ok is False
    assert "linux" in reason
    ok, reason = record_available(plan_screen(method="ffmpeg_avfoundation"))
    assert ok is True
    monkeypatch.setattr(sr.sys, "platform", "linux")
    ok, reason = record_available(plan_screen(method="ffmpeg_avfoundation"))
    assert ok is False
    assert "macos" in reason
    monkeypatch.setattr(sr.sys, "platform", "win32")
    ok, reason = record_available(plan_screen(method="ffmpeg_gdigrab"))
    assert ok is True
    monkeypatch.setattr(sr.sys, "platform", "linux")
    ok, reason = record_available(plan_screen(method="ffmpeg_gdigrab"))
    assert ok is False
    assert "windows" in reason

    # ffmpeg must be on PATH
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(sr.shutil, "which", lambda name: None)
    ok, reason = record_available(plan_screen())
    assert ok is False
    assert "ffmpeg" in reason


def test_checkpoint() -> None:
    import tempfile
    from pathlib import Path

    from vicp.core.checkpoint import (
        Checkpoint,
        CheckpointStatus,
        CheckpointStore,
        can_complete,
    )

    with tempfile.TemporaryDirectory() as d:
        store = CheckpointStore(Path(d) / "cp.json")
        cp = Checkpoint(
            stage="script",
            status=CheckpointStatus.PENDING,
            data={"x": 1},
            approved=False,
            created_at=1.0,
            updated_at=2.0,
        )
        store.save(cp)
        loaded = store.load("script")
        assert loaded is not None
        assert loaded == cp
        assert loaded.status == CheckpointStatus.PENDING
        assert len(store.list()) == 1

        assert store.delete("script") is True
        assert store.load("script") is None
        assert store.delete("script") is False

        store.save(Checkpoint(stage="a", created_at=1.0, updated_at=2.0))
        store.save(Checkpoint(stage="b", created_at=1.0, updated_at=2.0))
        assert len(store.list()) == 2
        store.clear()
        assert store.list() == []

    gated = Checkpoint(
        stage="s",
        status=CheckpointStatus.COMPLETED,
        data={},
        approved=False,
        created_at=1.0,
        updated_at=2.0,
    )
    assert can_complete(gated, human_gate=True) is False

    approved = Checkpoint(
        stage="s",
        status=CheckpointStatus.COMPLETED,
        data={},
        approved=True,
        created_at=1.0,
        updated_at=2.0,
    )
    assert can_complete(approved, human_gate=True) is True
    assert can_complete(gated, human_gate=False) is True


def test_checkpoint_policies_and_archive(tmp_path: Path) -> None:
    from vicp.core.checkpoint import (
        CheckpointPolicy,
        CheckpointStatus,
        CheckpointStore,
        can_complete,
        stage_policy,
    )

    cases = [
        (CheckpointPolicy.MANUAL_ALL, True, CheckpointStatus.AWAITING_HUMAN),
        (CheckpointPolicy.MANUAL_ALL, False, CheckpointStatus.AWAITING_HUMAN),
        (CheckpointPolicy.GUIDED, True, CheckpointStatus.AWAITING_HUMAN),
        (CheckpointPolicy.GUIDED, False, CheckpointStatus.IN_PROGRESS),
        (CheckpointPolicy.AUTO_NONCREATIVE, True, CheckpointStatus.AWAITING_HUMAN),
        (CheckpointPolicy.AUTO_NONCREATIVE, False, CheckpointStatus.IN_PROGRESS),
    ]
    for policy, creative, expected in cases:
        assert stage_policy("script", policy, creative=creative) == expected
    with pytest.raises(ValueError, match="stage"):
        stage_policy("", CheckpointPolicy.GUIDED, creative=False)

    store = CheckpointStore(tmp_path / "policies.json")
    first = store.advance("script", CheckpointPolicy.MANUAL_ALL, creative=True, data={"take": 1})
    assert first.status == CheckpointStatus.AWAITING_HUMAN
    assert first.approved is False
    second = store.advance("script", CheckpointPolicy.AUTO_NONCREATIVE, creative=False, data={"take": 2})
    assert second.status == CheckpointStatus.IN_PROGRESS
    assert second.approved is True
    assert store.load("script") == second
    # re-advancing archives the previous checkpoint instead of dropping it
    assert store.superseded("script") == [first]
    third = store.advance("script", CheckpointPolicy.GUIDED, creative=False, data={"take": 3})
    assert third.status == CheckpointStatus.IN_PROGRESS and third.approved is False
    assert store.superseded("script") == [first, second]
    store.save(third)

    # guided holds a non-creative stage whose data asks for review
    guided = store.advance("render", CheckpointPolicy.GUIDED, creative=False, data={"requires_review": True})
    assert guided.status == CheckpointStatus.AWAITING_HUMAN
    plain = store.advance("render", CheckpointPolicy.GUIDED, creative=False, data={"requires_review": False})
    assert plain.status == CheckpointStatus.IN_PROGRESS
    assert store.superseded("render") == [guided]

    # a completed human-gated stage is still rejected until it is approved
    guided.status = CheckpointStatus.COMPLETED
    assert can_complete(guided, human_gate=True) is False
    guided.approved = True
    assert can_complete(guided, human_gate=True) is True

    assert store.delete("script") is True
    assert store.superseded("script") == []


def test_checkpoint_store_reads_legacy_and_corrupt_files(tmp_path: Path) -> None:
    from vicp.core.checkpoint import CheckpointStore

    directory = CheckpointStore(tmp_path)
    assert directory.path == tmp_path / "checkpoints.json"
    nested = CheckpointStore(tmp_path / "nested")
    assert nested.path == tmp_path / "nested" / "checkpoints.json"

    legacy = tmp_path / "legacy.json"
    legacy.write_text(json.dumps({"script": {"stage": "script", "status": "completed"}}), encoding="utf-8")
    legacy_store = CheckpointStore(legacy)
    loaded = legacy_store.load("script")
    assert loaded is not None and loaded.status == "completed"
    assert legacy_store.load("missing") is None

    mixed = tmp_path / "mixed.json"
    mixed.write_text(
        json.dumps({"checkpoints": [{"stage": "a", "status": "bogus", "data": []}], "history": "nope"}),
        encoding="utf-8",
    )
    items = CheckpointStore(mixed).list()
    assert len(items) == 1 and items[0].status == "pending" and items[0].data == {}

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not json", encoding="utf-8")
    assert CheckpointStore(corrupt).list() == []

    scalar = tmp_path / "scalar.json"
    scalar.write_text('"x"', encoding="utf-8")
    assert CheckpointStore(scalar).list() == []

    missing = tmp_path / "missing.json"
    store = CheckpointStore(missing)
    missing.unlink()
    assert store.list() == []


def test_backlot_board() -> None:
    from vicp.core.backlot_board import derive_state, from_dict, to_dict, update_stage

    stages = [
        {"name": "research", "status": "completed", "cost_usd": 0.1, "duration_s": 2.0},
        {"name": "render", "status": "pending"},
    ]
    state = derive_state("proj", stages)
    assert state.project == "proj"
    assert len(state.stages) == 2
    assert state.total_cost_usd == 0.1
    assert state.total_duration_s == 2.0

    state = update_stage(state, "render", "in_progress", cost_usd=0.2, duration_s=3.0)
    assert state.stages[1].status == "in_progress"
    assert state.stages[1].cost_usd == 0.2
    assert state.total_cost_usd == 0.3
    assert state.total_duration_s == 5.0

    data = to_dict(state)
    restored = from_dict(data)
    assert restored == state
    assert restored.project == "proj"


def test_qa_integration() -> None:
    from vicp.core.qa_integration import (
        QACheck,
        QAReport,
        check_ffmpeg_available,
        check_ffprobe_available,
        check_python_version,
        run_checks,
        to_dict,
    )

    checks = [
        QACheck(name="a", passed=True, message="ok", severity="info"),
        QACheck(name="b", passed=False, message="boom", severity="error"),
    ]
    report = run_checks(checks)
    assert isinstance(report, QAReport)
    assert report.passed is False
    assert report.errors == ["boom"]
    assert report.warnings == []
    assert len(report.checks) == 2

    ok_report = run_checks([QACheck(name="c", passed=True, message="fine", severity="info")])
    assert ok_report.passed is True

    warn_report = run_checks([QACheck(name="d", passed=False, message="careful", severity="warning")])
    assert warn_report.warnings == ["careful"]

    c1 = check_ffprobe_available()
    assert isinstance(c1, QACheck)
    assert isinstance(c1.passed, bool)

    c2 = check_ffmpeg_available()
    assert isinstance(c2, QACheck)
    assert isinstance(c2.passed, bool)

    c3 = check_python_version()
    assert c3.passed is True

    c4 = check_python_version(min_major=99, min_minor=0)
    assert c4.passed is False

    d = to_dict(ok_report)
    assert isinstance(d, dict)
    assert "checks" in d
    assert "passed" in d
    assert "errors" in d
    assert "warnings" in d
    assert isinstance(d["checks"], list)


def test_stage_skills() -> None:
    import tempfile
    from pathlib import Path

    from vicp.core.stage_skills import StageSkill, load_skills, parse_skill, render_skill, validate_skill

    text = (
        "# Research\n\n## Instructions\nDo research.\n\n"
        "## Tools\n- search\n- fetch\n\n"
        "## Success Criteria\n- brief written\n"
    )
    sk = parse_skill(text)
    assert sk.title == "Research"
    assert sk.stage == "research"
    assert "search" in sk.tools
    assert "brief written" in sk.success_criteria
    assert validate_skill(sk) == []
    rendered = render_skill(sk)
    assert "Research" in rendered
    assert "search" in rendered

    bad = StageSkill(stage="", title="", instructions="")
    assert validate_skill(bad)

    with tempfile.TemporaryDirectory() as d:
        Path(d, "a.md").write_text(text)
        Path(d, "b.txt").write_text("not md")
        skills = load_skills(d)
        assert len(skills) == 1
    assert load_skills("/nonexistent") == []


def test_creative_gates() -> None:
    gate = CreativeGate(name="g1", waiting=False, reason="", answer=None)
    held = hold(gate, "need approval")
    assert is_waiting(held) is True
    assert held.waiting is True
    assert held.reason == "need approval"

    resolved = answer(held, "yes")
    assert is_waiting(resolved) is False
    assert resolved.waiting is False
    assert resolved.answer == "yes"

    g2 = CreativeGate(name="g2", waiting=True, reason="r", answer=None)
    pending = pending_gates([gate, g2])
    assert [g.name for g in pending] == ["g2"]

    d = to_dict(resolved)
    assert d == {"name": "g1", "waiting": False, "reason": "need approval", "answer": "yes"}


def test_keeps_changes_cost() -> None:
    from vicp.core.keeps_changes_cost import (
        KeepsChangesCost,
        build,
        from_dict,
        to_dict,
        validate,
    )

    kcc = build(
        keeps=["hook", "pacing"],
        changes=["color grade", "music"],
        cost_usd=1.25,
        target_duration_s=30.0,
        look="warm cinematic",
    )
    assert isinstance(kcc, KeepsChangesCost)
    assert kcc.keeps == ["hook", "pacing"]
    assert kcc.changes == ["color grade", "music"]
    assert kcc.cost_usd == 1.25
    assert kcc.target_duration_s == 30.0
    assert kcc.look == "warm cinematic"
    assert validate(kcc) == []

    bad = KeepsChangesCost(keeps=[], changes=[], cost_usd=-1.0, target_duration_s=-2.0, look="")
    errors = validate(bad)
    assert errors
    assert any("keeps" in e for e in errors)
    assert any("changes" in e for e in errors)
    assert any("cost" in e for e in errors)
    assert any("duration" in e for e in errors)

    data = to_dict(kcc)
    assert data["keeps"] == kcc.keeps
    restored = from_dict(data)
    assert restored == kcc
    assert to_dict(restored) == data


def test_library_view(tmp_path) -> None:
    import json

    from vicp.core.library_view import (
        LibraryEntry,
        filter_by_status,
        scan_library,
        sort_by_recent,
        to_dict,
    )

    # project a: done, recent
    pa = tmp_path / "alpha"
    pa.mkdir()
    (pa / "project.json").write_text(json.dumps({"status": "done", "updated_at": 20.0, "size_bytes": 42}))
    # project b: pending, older
    pb = tmp_path / "beta"
    pb.mkdir()
    (pb / "project.json").write_text(json.dumps({"status": "pending", "updated_at": 10.0}))
    # not a project (no marker)
    (tmp_path / "loose").mkdir()

    entries = scan_library(str(tmp_path))
    assert len(entries) == 2
    assert all(isinstance(e, LibraryEntry) for e in entries)
    by_name = {e.project: e for e in entries}
    assert by_name["alpha"].status == "done"
    assert by_name["alpha"].size_bytes == 42
    assert by_name["beta"].status == "pending"

    # sort_by_recent: most recent first
    ordered = sort_by_recent(entries)
    assert [e.project for e in ordered] == ["alpha", "beta"]

    # filter_by_status
    done = filter_by_status(entries, "done")
    assert len(done) == 1
    assert done[0].project == "alpha"
    assert filter_by_status(entries, "nope") == []

    # to_dict
    dicts = to_dict(entries)
    assert isinstance(dicts, list)
    assert len(dicts) == 2
    assert set(dicts[0].keys()) == {
        "project",
        "path",
        "status",
        "updated_at",
        "size_bytes",
    }
    assert any(d["project"] == "alpha" for d in dicts)

    # empty / missing root
    assert scan_library(str(tmp_path / "does_not_exist")) == []


def test_replay_run() -> None:
    from vicp.core.replay_run import ReplayRun, build_replay, frames_at, nearest_frame, to_dict

    events = [
        {"timestamp_s": 2.0, "stage": "render", "event": "done", "payload": {"ok": True}},
        {"timestamp": 1.0, "phase": "script", "name": "start", "data": {"x": 1}},
        {"ts": 3.0, "stage": "export", "event": "final"},
    ]
    run = build_replay("proj", events)
    assert run.project == "proj"
    assert len(run.frames) == 3
    assert [f.timestamp_s for f in run.frames] == [1.0, 2.0, 3.0]
    assert run.frames[0].stage == "script"
    assert run.frames[0].event == "start"
    assert run.frames[0].payload == {"x": 1}
    assert run.frames[2].payload == {}

    # frames_at
    early = frames_at(run, 1.5)
    assert len(early) == 1
    assert early[0].timestamp_s == 1.0
    all_frames = frames_at(run, 10.0)
    assert len(all_frames) == 3

    # nearest_frame
    nf = nearest_frame(run, 1.6)
    assert nf is not None
    assert nf.timestamp_s == 2.0 or nf.timestamp_s == 1.0
    assert nearest_frame(run, 1.4).timestamp_s == 1.0
    empty = ReplayRun(project="empty", frames=[])
    assert nearest_frame(empty, 5.0) is None

    # to_dict
    d = to_dict(run)
    assert d["project"] == "proj"
    assert isinstance(d["frames"], list)
    assert len(d["frames"]) == 3
    assert d["frames"][0]["timestamp_s"] == 1.0
    assert set(d["frames"][0].keys()) == {"timestamp_s", "stage", "event", "payload"}

    # flat event dict payload fallback
    flat_run = build_replay("p2", [{"t": 0.5, "stage": "a", "event": "b", "foo": "bar"}])
    assert flat_run.frames[0].payload == {"foo": "bar"}


def test_per_action_approval() -> None:
    from vicp.core.per_action_approval import (
        ApprovalThreshold,
        decide,
        needs_approval,
        validate_threshold,
    )

    t = ApprovalThreshold(threshold_usd=5.0, require_approval_above=True)
    assert needs_approval(6.0, t) is True
    assert needs_approval(4.0, t) is False
    assert needs_approval(6.0, ApprovalThreshold(5.0, False)) is False

    # decide
    allowed, reason = decide(6.0, t)
    assert allowed is False
    assert isinstance(reason, str) and reason != ""
    allowed2, _ = decide(6.0, t, approved=True)
    assert allowed2 is True
    allowed3, _ = decide(4.0, t)
    assert allowed3 is True

    # validate
    assert validate_threshold(ApprovalThreshold(5.0, True)) == []
    errs = validate_threshold(ApprovalThreshold(-1.0, True))
    assert isinstance(errs, list) and len(errs) > 0


def test_compatible_playbooks() -> None:
    assert {"clean-professional", "flat-motion-graphics", "minimalist-diagram"} <= set(PLAYBOOKS)

    # compatible: filters by pipeline and sorts the names
    assert compatible("animated_explainer") == ["flat-motion-graphics", "minimalist-diagram"]
    assert compatible("talking_head") == ["clean-professional"]
    assert compatible("no-such-pipeline") == []

    # get_playbook: hit and miss
    pb = get_playbook("clean-professional")
    assert pb is not None
    assert pb.pipeline == "talking_head"
    assert get_playbook("missing") is None

    # validate_playbook: a shipped playbook is valid, an empty one reports every problem
    assert validate_playbook(pb) == []
    problems = validate_playbook(Playbook("", "", {}, {}, {}, {}, {}))
    assert any("name" in p for p in problems)
    assert any("pipeline" in p for p in problems)
    assert any("colors" in p for p in problems)

    # to_dict: plain data that keeps the sections
    data = playbook_to_dict(pb)
    assert data["name"] == pb.name
    assert data["pipeline"] == pb.pipeline
    assert data["typography"] == pb.typography
    assert data["quality"] == pb.quality


def test_eval_harness() -> None:
    from vicp.core.eval_harness import EvalCase, compare, run_case, run_suite, summarize

    # compare: exact match
    ok, diff = compare({"a": 1, "b": "x"}, {"a": 1, "b": "x"})
    assert ok is True and diff == []

    # compare: numbers within tolerance pass, outside fail
    ok, diff = compare({"a": 1.04}, {"a": 1.0}, tolerance=0.05)
    assert ok is True and diff == []
    ok, diff = compare({"a": 1.2}, {"a": 1.0}, tolerance=0.05)
    assert ok is False and len(diff) == 1 and "tolerance" in diff[0]

    # compare: missing and unexpected keys are differences
    ok, diff = compare({}, {"a": 1})
    assert ok is False and "missing" in diff[0]
    ok, diff = compare({"a": 1, "extra": 2}, {"a": 1})
    assert ok is False and "unexpected" in diff[0]

    # compare: booleans are exact, never matched by tolerance
    ok, _ = compare({"flag": True}, {"flag": 0}, tolerance=1.0)
    assert ok is False

    # compare: non-numeric mismatch
    ok, diff = compare({"b": "x"}, {"b": "y"})
    assert ok is False and "x" in diff[0] and "y" in diff[0]

    # run_case: a passing case
    case = EvalCase("double", {"n": 2}, {"result": 4})
    result = run_case(case, lambda data: {"result": data["n"] * 2})
    assert result.case_name == "double"
    assert result.passed is True
    assert result.actual == {"result": 4}
    assert result.diff == []
    assert result.message == "ok"

    # run_case: a failing case keeps the actual output and the diff
    bad = run_case(EvalCase("bad", {"n": 2}, {"result": 5}), lambda data: {"result": data["n"] * 2})
    assert bad.passed is False
    assert bad.actual == {"result": 4}
    assert bad.diff
    assert "difference" in bad.message

    # run_case: an exception is a failed case, not a crashed harness
    def boom(_: dict) -> dict:
        raise ValueError("nope")

    crashed = run_case(EvalCase("boom", {}, {}), boom)
    assert crashed.passed is False
    assert crashed.actual == {}
    assert crashed.diff == ["raised ValueError: nope"]
    assert "ValueError" in crashed.message

    # run_suite: every case runs, in order, with its own tolerance
    cases = [
        EvalCase("ok", {"n": 1}, {"result": 2}),
        EvalCase("tolerant", {"n": 3}, {"result": 6.01}, tolerance=0.02),
        EvalCase("fail", {"n": 2}, {"result": 5}),
    ]
    results = run_suite(cases, lambda data: {"result": data["n"] * 2})
    assert [r.case_name for r in results] == ["ok", "tolerant", "fail"]
    assert [r.passed for r in results] == [True, True, False]

    # summarize: counts and pass rate, empty suite is a 0.0 rate
    assert summarize(results) == {"total": 3, "passed": 2, "failed": 1, "pass_rate": 2 / 3}
    assert summarize([]) == {"total": 0, "passed": 0, "failed": 0, "pass_rate": 0.0}


def test_loose_context() -> None:
    from vicp.core.loose_context import NormalizedContext, extract_signals, normalize, to_dict

    # extract_signals: vague phrases become named keywords, de-duplicated in brief order
    signals = extract_signals("Pixar-style animated short")
    assert signals == [
        "3d",
        "cartoon",
        "warm",
        "character-led",
        "animation",
        "illustrated",
        "vertical",
        "fast-paced",
        "hook",
    ]
    assert extract_signals("") == []
    assert extract_signals("a quiet DOCUMENTARY about tea") == extract_signals("A quiet documentary about tea")

    # normalize: first explicit intent/style wins, brief kept and expanded
    ctx = normalize("Pixar-style animated short about a lonely robot")
    assert isinstance(ctx, NormalizedContext)
    assert ctx.intent == "short-form"
    assert ctx.style == "3d-cartoon"
    assert ctx.signals == signals
    assert ctx.expanded_brief.startswith("Pixar-style animated short about a lonely robot [")
    assert "intent: short-form" in ctx.expanded_brief
    assert "style: 3d-cartoon" in ctx.expanded_brief
    assert "signals: 3d, cartoon" in ctx.expanded_brief

    # specific look beats generic wording wherever it appears
    assert normalize("animated film in the style of Pixar").style == "animation"
    assert normalize("Pixar take on an animated film").style == "3d-cartoon"

    # no recognisable phrase: neutral defaults, no signals
    fallback = normalize("  something about tea  ")
    assert (fallback.intent, fallback.style, fallback.signals) == ("general", "neutral", [])
    assert fallback.expanded_brief == "something about tea [intent: general | style: neutral]"
    assert normalize("").expanded_brief == "[intent: general | style: neutral]"

    # to_dict: plain, JSON-friendly copy
    d = to_dict(ctx)
    assert d == {
        "intent": "short-form",
        "style": "3d-cartoon",
        "signals": signals,
        "expanded_brief": ctx.expanded_brief,
    }
    assert d["signals"] is not ctx.signals
    assert to_dict(fallback)["signals"] == []


def test_agent_skills() -> None:
    from vicp.core.agent_skills import (
        AgentSkill,
        list_all,
        register_skill,
        skills_for_capability,
        skills_for_provider,
        to_dict,
    )

    fal_skill = register_skill("agent_skills_test_fal", "fal", "fal helper", "/skills/fal/SKILL.md")
    assert isinstance(fal_skill, AgentSkill)
    assert (fal_skill.name, fal_skill.provider, fal_skill.description, fal_skill.path) == (
        "agent_skills_test_fal",
        "fal",
        "fal helper",
        "/skills/fal/SKILL.md",
    )

    provider = "agent_skills_test_provider"
    video = register_skill("video", provider, "video helper", "/skills/video/SKILL.md")
    audio = register_skill("audio", provider, "audio helper", "/skills/audio/SKILL.md")
    assert skills_for_provider(provider) == [audio, video]  # sorted by skill name
    assert skills_for_provider("agent_skills_test_nobody") == []

    # a provider contract surfaces every skill of that provider for its capabilities
    assert skills_for_capability("video_gen", "fal") == [fal_skill]
    assert skills_for_capability("tts", "fal") == []
    # a skill named after the capability is surfaced even without a contract
    assert skills_for_capability("video", provider) == [video]
    assert skills_for_capability("music", provider) == []

    # re-registering the same provider+name replaces that entry only
    replaced = register_skill("video", provider, "video helper v2", "/skills/video/v2.md")
    assert replaced.description == "video helper v2"
    assert skills_for_provider(provider) == [audio, replaced]

    everything = list_all()
    assert fal_skill in everything
    assert audio in everything
    assert replaced in everything
    assert everything == sorted(everything, key=lambda s: (s.provider, s.name))

    assert fal_skill.requires == []
    assert to_dict(replaced) == {
        "name": "video",
        "provider": provider,
        "description": "video helper v2",
        "path": "/skills/video/v2.md",
        "requires": [],
    }


def test_agent_skills_requires_resolution() -> None:
    from vicp.core.agent_skills import (
        AgentSkill,
        list_all,
        load_order,
        register_skill,
        resolve_requirements,
        to_dict,
    )

    provider = "agent_skills_requires_provider"
    base = register_skill("req_base", provider, "base", "/skills/base.md")
    middle = register_skill(
        "req_middle", provider, "middle", "/skills/middle.md", requires=["req_base", "req_base", "", 7]
    )
    top = register_skill("req_top", provider, "top", "/skills/top.md", requires=["req_middle", "req_base"])

    # requires is parsed on registration, deduplicated, and malformed entries are dropped
    assert base.requires == []
    assert middle.requires == ["req_base"]
    assert top.requires == ["req_middle", "req_base"]
    assert to_dict(top)["requires"] == ["req_middle", "req_base"]

    # dependencies come first, whatever the insertion order of the manifest
    manifest = {(s.provider, s.name): s for s in (top, middle, base)}
    ordered, errors = resolve_requirements(manifest)
    assert errors == []
    assert [s.name for s in ordered] == ["req_base", "req_middle", "req_top"]

    # independent skills keep a stable name tie-break
    tie_a = register_skill("tie_a", provider, "a", "/a")
    tie_b = register_skill("tie_b", provider, "b", "/b")
    tie_c = register_skill("tie_c", provider, "c", "/c", requires=["tie_b"])
    ties = {(s.provider, s.name): s for s in (tie_c, tie_b, tie_a)}
    assert [s.name for s in resolve_requirements(ties)[0]] == ["tie_a", "tie_b", "tie_c"]

    # a missing dependency is reported, the skill itself is still returned
    orphan = register_skill("req_orphan", provider, "orphan", "/o", requires=["req_ghost"])
    ordered_orphan, orphan_errors = resolve_requirements({(orphan.provider, orphan.name): orphan})
    assert [s.name for s in ordered_orphan] == ["req_orphan"]
    assert orphan_errors == [f"missing dependency: {provider}/req_orphan requires req_ghost"]

    # every cycle is named by its members (a one-skill cycle too), and a skill
    # downstream of a cycle is returned without being blamed for it
    cycle_a = register_skill("cycle_a", provider, "ca", "/ca", requires=["cycle_b"])
    cycle_b = register_skill("cycle_b", provider, "cb", "/cb", requires=["cycle_a"])
    self_cycle = register_skill("cycle_self", provider, "cs", "/cs", requires=["cycle_self"])
    downstream = register_skill("cycle_downstream", provider, "cd", "/cd", requires=["cycle_a"])
    cyclic = {(s.provider, s.name): s for s in (cycle_b, downstream, self_cycle, cycle_a)}
    ordered_cycle, cycle_errors = resolve_requirements(cyclic)
    assert sorted(s.name for s in ordered_cycle) == [
        "cycle_a",
        "cycle_b",
        "cycle_downstream",
        "cycle_self",
    ]
    assert len(cycle_errors) == 2
    assert any("cycle_a" in e and "cycle_b" in e for e in cycle_errors)
    assert any("cycle_self" in e and "cycle_downstream" not in e for e in cycle_errors)

    # malformed manifest data is skipped, never raised
    malformed = {
        "not-a-tuple-key": base,
        ("only-one",): base,
        ("p", "not-a-skill"): "nope",
        (1, "x"): base,
        ("p", 2): base,
        ("", "empty-provider"): base,
        ("p", ""): base,
        ("wrong", "key"): base,
    }
    assert resolve_requirements(malformed) == ([], [])
    assert resolve_requirements([]) == ([], [])
    weird = AgentSkill("req_weird", provider, "weird", "/w", requires=None)
    assert resolve_requirements({(weird.provider, weird.name): weird}) == ([weird], [])

    # the default registry resolves every skill exactly once
    everything, _ = resolve_requirements()
    assert len(everything) == len(list_all())
    assert {(s.provider, s.name) for s in everything} == {(s.provider, s.name) for s in list_all()}

    # load_order is per provider and puts dependencies first
    order_provider = "agent_skills_load_order_provider"
    register_skill("a_dependent", order_provider, "dependent", "/ad", requires=["z_dependency"])
    register_skill("z_dependency", order_provider, "dependency", "/zd")
    register_skill("m_solo", order_provider, "solo", "/ms")
    register_skill("a_dependent", "agent_skills_load_order_other", "elsewhere", "/other")
    assert load_order(order_provider) == ["m_solo", "z_dependency", "a_dependent"]
    assert load_order("agent_skills_load_order_nobody") == []

    # long chains stay iterative: no recursion limit
    deep = {
        ("deep", f"s{index:05d}"): AgentSkill(
            f"s{index:05d}", "deep", "", "/d", requires=[f"s{index - 1:05d}"] if index else []
        )
        for index in range(2000)
    }
    ordered_deep, deep_errors = resolve_requirements(deep)
    assert deep_errors == []
    assert [s.name for s in ordered_deep] == [f"s{index:05d}" for index in range(2000)]

    # a long ring is one cycle, still found without recursion
    ring = {
        ("ring", f"r{index:04d}"): AgentSkill(
            f"r{index:04d}", "ring", "", "/r", requires=[f"r{(index - 1) % 1500:04d}"]
        )
        for index in range(1500)
    }
    ordered_ring, ring_errors = resolve_requirements(ring)
    assert len(ordered_ring) == 1500
    assert len(ring_errors) == 1
    assert ring_errors[0].startswith("dependency cycle: ")
    assert "ring/r0000" in ring_errors[0] and "ring/r1499" in ring_errors[0]


def test_video_tags() -> None:
    from vicp.core.video_tags import FrameTags, build_scene, scene_label, tags_from_frame, to_dict

    # A black frame: no brightness, no contrast, black flag set, nothing to compare against.
    black = tags_from_frame([(0, 0, 0)] * 4, 0.0)
    assert black.is_black
    assert not black.is_static
    assert black.brightness == 0.0
    assert (black.contrast, black.dominant_color) == (0.0, (0, 0, 0))

    # Dominant colour is the most common colour; a minority colour does not flip it.
    red = tags_from_frame([(255, 0, 0)] * 8, 1.0)
    assert red.dominant_color == (255, 0, 0)
    assert not red.is_black
    assert red.brightness == pytest.approx(0.2126 * 255)
    odd = tags_from_frame([(255, 0, 0)] * 7 + [(0, 0, 255)], 1.0)
    assert odd.dominant_color == (255, 0, 0)
    assert odd.brightness == pytest.approx((7 * 0.2126 * 255 + 0.0722 * 255) / 8)

    # Contrast is the luma standard deviation: half black, half white is 127.5.
    half = tags_from_frame([(0, 0, 0), (255, 255, 255)], 2.0)
    assert half.contrast == pytest.approx(127.5)

    # Static: same dominant colour and a small contrast change from the previous frame.
    same = tags_from_frame([(255, 0, 0)] * 8, 1.1, prev=red)
    assert same.is_static
    moved = tags_from_frame([(0, 255, 0)] * 8, 1.2, prev=red)
    assert not moved.is_static

    # Scene labels summarise the frames.
    assert scene_label([]) == "mixed"
    assert scene_label([black]) == "black"
    assert scene_label([red, same, same]) == "static"
    busy = [
        FrameTags(
            timestamp_s=0.0,
            brightness=128.0,
            contrast=90.0,
            dominant_color=(10, 10, 10),
            is_black=False,
            is_static=False,
        ),
        FrameTags(
            timestamp_s=0.5,
            brightness=130.0,
            contrast=80.0,
            dominant_color=(200, 200, 200),
            is_black=False,
            is_static=False,
        ),
    ]
    assert scene_label(busy) == "fast-motion"
    calm = [FrameTags(0.0, 128.0, 5.0, (10, 10, 10), False, False)]
    assert scene_label(calm) == "mixed"

    # build_scene keeps the span, copies the frames and derives the label.
    frames = [red, same]
    scene = build_scene(0.0, 2.0, frames)
    assert (scene.start_s, scene.end_s) == (0.0, 2.0)
    assert scene.frames == frames
    assert scene.frames is not frames
    assert scene.label == "static"

    # to_dict is plain and JSON-friendly (colours as lists, no dataclasses left).
    payload = to_dict(scene)
    assert payload["start_s"] == 0.0
    assert payload["end_s"] == 2.0
    assert payload["label"] == "static"
    assert payload["frames"][0] == {
        "timestamp_s": red.timestamp_s,
        "brightness": red.brightness,
        "contrast": red.contrast,
        "dominant_color": [255, 0, 0],
        "is_black": False,
        "is_static": False,
    }


def test_svg_scene() -> None:
    from vicp.core.svg_scene import SvgNode, circle, group, path, rect, render, svg, text, validate

    r = rect(1, 2, 30, 40, fill="#fff", stroke="#000", stroke_width=2, rx=4)
    assert r.tag == "rect"
    assert r.attrs == {
        "x": "1",
        "y": "2",
        "width": "30",
        "height": "40",
        "fill": "#fff",
        "stroke": "#000",
        "stroke-width": "2",
        "rx": "4",
    }
    assert rect(0, 0, 1, 1).attrs["fill"] == "none"
    assert "stroke" not in rect(0, 0, 1, 1).attrs

    c = circle(5, 6, 7, stroke="red", stroke_width=1.5)
    assert c.tag == "circle"
    assert c.attrs == {"cx": "5", "cy": "6", "r": "7", "fill": "none", "stroke": "red", "stroke-width": "1.5"}

    t = text(10, 20, "a < b & c", size=24, anchor="middle")
    assert t.tag == "text"
    assert t.text == "a < b & c"
    assert t.attrs == {"x": "10", "y": "20", "font-size": "24", "fill": "#000", "text-anchor": "middle"}
    assert text(0, 0, "hi").attrs["fill"] == "#000"

    g = group([r, t], transform="translate(1 2)", opacity=0.5)
    assert g.tag == "g"
    assert g.children == [r, t]
    assert g.attrs == {"transform": "translate(1 2)", "opacity": "0.5"}
    assert group([]).attrs == {}

    p = path("M 0 0 L 10 10")
    assert p.tag == "path"
    assert p.attrs == {"d": "M 0 0 L 10 10", "fill": "none", "stroke": "#000", "stroke-width": "1"}

    root = svg(100, 50, [g, c, p])
    assert root.tag == "svg"
    assert root.attrs["width"] == "100"
    assert root.attrs["height"] == "50"
    assert root.attrs["viewBox"] == "0 0 100 50"
    assert root.attrs["xmlns"] == "http://www.w3.org/2000/svg"
    assert root.children == [g, c, p]

    out = render(root)
    assert out.startswith('<svg xmlns="http://www.w3.org/2000/svg"')
    assert out.endswith("</svg>")
    for fragment in ("<g ", "<rect ", "<circle ", "<path ", '<text x="10" y="20"'):
        assert fragment in out
    assert "a &lt; b &amp; c" in out
    assert render(rect(0, 0, 1, 1)) == '<rect x="0" y="0" width="1" height="1" fill="none"/>'

    # attribute values are escaped too
    quoted = render(rect(0, 0, 1, 1, fill='a"b'))
    assert "fill='a\"b'" in quoted

    assert validate(root) == []
    assert validate(SvgNode("rect", {"width": "10"})) == []

    bad = SvgNode("", {"width": "wide"})
    errors = validate(bad)
    assert any("empty tag" in e for e in errors)
    assert any("width" in e for e in errors)
    nested = svg(1, 1, [SvgNode("circle", {"r": "nope"})])
    assert any("'r'" in e for e in validate(nested))


def test_ink_theater() -> None:
    from vicp.core.ink_theater import InkStroke, plan_mocap, plan_scene, to_dict, wobble

    points = [(10.0, 20.0), (30.0, 40.0)]

    # wobble is deterministic: same seed, same result; no global random state
    first = wobble(points, seed=7, amplitude=2.0)
    assert first == wobble(points, seed=7, amplitude=2.0)
    assert len(first) == len(points)
    assert all(abs(x - px) <= 2.0 and abs(y - py) <= 2.0 for (x, y), (px, py) in zip(first, points, strict=True))
    assert wobble(points, seed=8, amplitude=2.0) != first
    # zero amplitude keeps the line exactly; empty input is empty output
    assert wobble(points, seed=7, amplitude=0.0) == points
    assert wobble([], seed=7) == []
    # the default amplitude is applied when unspecified
    assert wobble(points) != points

    # plan_scene validates the duration and keeps the strokes/puppet
    stroke = InkStroke([(0.0, 0.0), (5.0, 5.0)], width=3.0, jitter=1.0)
    scene = plan_scene([stroke], 2.5, puppet="hero")
    assert scene.strokes == [stroke]
    assert scene.duration_s == 2.5
    assert scene.puppet == "hero"
    assert plan_scene([], 1.0).puppet is None
    with pytest.raises(ValueError, match="duration_s"):
        plan_scene([stroke], 0)
    with pytest.raises(ValueError, match="duration_s"):
        plan_scene([stroke], -1.0)

    # plan_mocap maps each joint onto a same-named bone, collapsing duplicates
    mocap = plan_mocap("hero", ["head", "hand_l", "head"])
    assert mocap.puppet == "hero"
    assert mocap.joint_map == {"head": "head", "hand_l": "hand_l"}
    assert list(mocap.joint_map) == ["head", "hand_l"]
    assert mocap.fps == 30
    assert plan_mocap("hero", [], fps=24).fps == 24
    with pytest.raises(ValueError, match="puppet"):
        plan_mocap("  ", ["head"])
    with pytest.raises(ValueError, match="fps"):
        plan_mocap("hero", ["head"], fps=0)

    # to_dict is a plain, JSON-friendly copy
    d = to_dict(scene)
    assert d == {
        "strokes": [{"points": [[0.0, 0.0], [5.0, 5.0]], "width": 3.0, "jitter": 1.0}],
        "duration_s": 2.5,
        "puppet": "hero",
    }
    assert d["strokes"] is not scene.strokes


def test_atlas_gateway() -> None:
    gateway = atlas_gateway()
    assert gateway.name == "atlas-cloud"
    assert len(gateway.routes) >= 8
    assert {route.family for route in gateway.routes} >= {"seedance", "minimax", "hunyuan", "kling"}
    assert {route.capability for route in gateway.routes} >= {"video", "image", "tts"}
    assert validate_gateway(gateway) == []

    route = find_route(gateway, "kling-2.6")
    assert route is not None
    assert (route.family, route.capability, route.endpoint) == ("kling", "video", "/v1/video/kling-2.6")
    assert find_route(gateway, "no-such-model") is None

    video_routes = routes_for(gateway, "video")
    assert video_routes
    assert all(r.capability == "video" for r in video_routes)
    assert routes_for(gateway, "music") == []

    cheapest_video = cheapest(gateway, "video")
    assert cheapest_video is not None
    assert cheapest_video.cost_per_unit == min(r.cost_per_unit for r in video_routes)
    assert cheapest(gateway, "music") is None

    broken = Gateway(
        name="broken",
        routes=[
            Route("dup", "", "video", "/v1/video/dup", -1.0),
            Route("dup", "kling", "video", "/v1/video/dup", 0.5),
        ],
    )
    errors = validate_gateway(broken)
    assert any("duplicate model: dup" in error for error in errors)
    assert any("negative cost for dup" in error for error in errors)
    assert any("empty family for dup" in error for error in errors)


def test_local_gpu() -> None:
    from vicp.core.local_gpu import GpuGate, describe, evaluate, from_env, to_dict

    # allowed: flag on, device present, enough VRAM
    gate = evaluate(True, "cuda:0", 24.0)
    assert isinstance(gate, GpuGate)
    assert gate.enabled is True
    assert gate.device == "cuda:0"
    assert gate.reason == ""
    assert gate.vram_gb == 24.0

    # blocked: flag off
    off = evaluate(False, "cuda:0", 24.0)
    assert off.enabled is False
    assert "disabled" in off.reason

    # blocked: no device
    no_device = evaluate(True, None, 24.0)
    assert no_device.enabled is False
    assert no_device.device is None
    assert "device" in no_device.reason
    assert evaluate(True, "  ", 24.0).enabled is False

    # blocked: unknown VRAM, and insufficient VRAM (default minimum is 12 GB)
    assert evaluate(True, "cuda:0", None).enabled is False
    low = evaluate(True, "cuda:0", 8.0)
    assert low.enabled is False
    assert "VRAM" in low.reason
    # exactly the minimum is enough; a custom minimum is honoured
    assert evaluate(True, "cuda:0", 12.0).enabled is True
    assert evaluate(True, "cuda:0", 8.0, min_vram_gb=6.0).enabled is True

    # from_env reads an explicit dict (os.environ is never touched)
    env_gate = from_env({"VIDEO_GEN_LOCAL_ENABLED": "true", "VICP_GPU_DEVICE": "cuda:1", "VICP_GPU_VRAM_GB": "16"})
    assert (env_gate.enabled, env_gate.device, env_gate.vram_gb) == (True, "cuda:1", 16.0)
    assert from_env({"VIDEO_GEN_LOCAL_ENABLED": "1", "VICP_GPU_DEVICE": "mps", "VICP_GPU_VRAM_GB": "20"}).enabled
    assert from_env({}).enabled is False
    flagged_off = from_env({"VIDEO_GEN_LOCAL_ENABLED": "0", "VICP_GPU_DEVICE": "cuda:0", "VICP_GPU_VRAM_GB": "24"})
    assert flagged_off.enabled is False
    # missing or unparsable VRAM blocks generation
    unparsed = from_env({"VIDEO_GEN_LOCAL_ENABLED": "yes", "VICP_GPU_DEVICE": "cuda:0", "VICP_GPU_VRAM_GB": "lots"})
    assert unparsed.enabled is False
    assert unparsed.vram_gb is None
    assert from_env({"VIDEO_GEN_LOCAL_ENABLED": "on", "VICP_GPU_DEVICE": "cuda:0"}).enabled is False

    # describe is human-readable for both states
    assert "allowed" in describe(gate) and "cuda:0" in describe(gate)
    assert "blocked" in describe(low) and low.reason in describe(low)
    assert "blocked" in describe(GpuGate(False, None, "no GPU device configured", None))

    # to_dict is JSON-friendly and copies the fields
    assert to_dict(gate) == {"enabled": True, "device": "cuda:0", "reason": "", "vram_gb": 24.0}
    assert to_dict(low) == {"enabled": False, "device": "cuda:0", "reason": low.reason, "vram_gb": 8.0}
    assert to_dict(gate) is not to_dict(gate)


def test_editor_state() -> None:
    from vicp.core.editor_state import (
        EditorState,
        Inspector,
        Selection,
        TransportState,
        from_dict,
        new_state,
        pause,
        play,
        push_undo,
        redo,
        seek,
        select,
        set_rate,
        to_dict,
        undo,
    )

    state = new_state(100)
    assert isinstance(state, EditorState)
    assert state.transport == TransportState(playing=False, position_f=0, duration_f=100, rate=1.0, loop=False)
    assert state.selection == Selection()
    assert state.inspector == Inspector()
    assert state.undo_stack == [] and state.redo_stack == []
    assert new_state(-5).transport.duration_f == 0

    # transport transitions return new states and leave the original untouched
    playing = play(state)
    assert playing.transport.playing is True
    assert state.transport.playing is False
    assert playing is not state and playing.transport is not state.transport
    assert pause(playing).transport.playing is False

    # seek clamps into the timeline
    assert seek(state, -5).transport.position_f == 0
    assert seek(state, 42).transport.position_f == 42
    assert seek(state, 500).transport.position_f == 100
    assert seek(new_state(0), 10).transport.position_f == 0

    # rate must be a positive finite number
    assert set_rate(state, 2.5).transport.rate == 2.5
    for bad in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            set_rate(state, bad)

    # selection replaces only what is given
    selected = select(state, layer_ids=["l1"])
    assert selected.selection.layer_ids == ["l1"]
    assert selected.selection.clip_ids == []
    more = select(selected, clip_ids=["c1"], scene_id="s1")
    assert more.selection.layer_ids == ["l1"]
    assert more.selection.clip_ids == ["c1"]
    assert more.selection.scene_id == "s1"
    assert select(more, scene_id="").selection.scene_id is None
    cleared = select(more, layer_ids=[], clip_ids=[])
    assert cleared.selection.layer_ids == [] and cleared.selection.clip_ids == []
    # caller lists are copied, not aliased
    source = ["x"]
    aliased = select(state, layer_ids=source)
    source.append("y")
    assert aliased.selection.layer_ids == ["x"]

    # undo / redo round-trip
    pushed = push_undo(push_undo(state, "a"), "b")
    assert pushed.undo_stack == ["a", "b"]
    undone, undone_label = undo(pushed)
    assert undone_label == "b"
    assert undone.undo_stack == ["a"] and undone.redo_stack == ["b"]
    redone, redone_label = redo(undone)
    assert redone_label == "b"
    assert redone.undo_stack == ["a", "b"] and redone.redo_stack == []
    empty_undo, no_label = undo(state)
    assert no_label is None
    assert empty_undo == state and empty_undo is not state
    assert redo(state)[1] is None
    # a new action drops the stale redo stack
    assert push_undo(undone, "c").redo_stack == []

    # to_dict / from_dict round-trip, including the stacks
    rich = EditorState(
        transport=TransportState(playing=True, position_f=30, duration_f=100, rate=0.5, loop=True),
        selection=Selection(layer_ids=["l1"], clip_ids=["c1"], scene_id="s1"),
        inspector=Inspector(target_id="clip:c1", fields={"opacity": "0.5"}),
        undo_stack=["a", "b"],
        redo_stack=["c"],
    )
    assert from_dict(to_dict(rich)) == rich
    # serialization copies its containers
    serialized = to_dict(rich)
    assert serialized["selection"]["layer_ids"] is not rich.selection.layer_ids
    assert serialized["inspector"]["fields"] is not rich.inspector.fields

    # missing or malformed data falls back to safe defaults
    empty = from_dict({})
    assert empty.transport == TransportState()
    assert empty.selection == Selection() and empty.inspector == Inspector()
    loaded = from_dict(
        {
            "transport": {"position_f": 999, "duration_f": 10, "rate": -2.0, "playing": "yes"},
            "selection": {"layer_ids": "nope", "clip_ids": ["c1", 5], "scene_id": 7},
            "inspector": {"target_id": None, "fields": {"a": 1, "b": "x"}},
            "undo_stack": ["u", 1],
        }
    )
    assert loaded.transport.position_f == 10
    assert loaded.transport.rate == 1.0
    assert loaded.transport.playing is False
    assert loaded.selection.layer_ids == []
    assert loaded.selection.clip_ids == ["c1"]
    assert loaded.selection.scene_id is None
    assert loaded.inspector.target_id is None
    assert loaded.inspector.fields == {"a": "1", "b": "x"}
    assert loaded.undo_stack == ["u"] and loaded.redo_stack == []


def test_film_html_roundtrip_timing() -> None:
    """Exported film.html parses back with the clip id and its timing intact."""
    from vicp.core.film.parser import parse_film
    from vicp.core.film_html import timeline_to_film_html
    from vicp.core.schemas import Layer, TextSource, Timeline

    timeline = Timeline(
        fps=30,
        width=320,
        height=180,
        duration_f=90,
        layers=[Layer(id="a", start_f=30, end_f=60, source=TextSource(text="Hi"))],
    )
    film = parse_film(timeline_to_film_html(timeline, "t"))
    clips = [c for track in film.tracks for c in track.clips]
    assert [(c.clip_id, c.tag, c.at) for c in clips] == [("a", "div", 1.0)]
