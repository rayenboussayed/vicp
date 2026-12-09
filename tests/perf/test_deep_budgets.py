"""Performance budgets for modules not yet covered by other perf tests.

Budgets are generous upper bounds, not targets: each one leaves a wide margin over what the code
costs on a modest CPU-only machine, so it only fails when a change makes the work pathologically
slower (an accidental O(n^2) loop, a per-call re-parse, a regex compiled inside the loop). Every
measurement is the best of a few runs, so a noisy neighbour on a shared box cannot fail the suite.

Coverage check before writing (grep over ``tests/perf`` for each name): ``chapters``,
``music_sync``, ``ducking``, ``loudness``, ``metadata``, ``version_diff``, ``frame_sampler``,
``templates``, ``watermark``, ``localize``, ``thumbnails``, ``logo_anim``, ``color_match`` and
``scene_components`` had no perf coverage at all. ``subtitle_burn`` was dropped: its only API
shells out to ffmpeg, so it is not a unit-level budget. ``caption_edit.validate`` and
``text_layout.measure`` are single APIs of modules that already have perf tests for other
functions (split/merge/SRT roundtrip, layout_block/overflow), kept here because those specific
paths were untested.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import pytest


def best_of(n: int, fn: Callable[[], Any]) -> float:
    """Return the fastest of ``n`` runs of ``fn``, in seconds (same helper as tests/perf/test_budgets.py)."""
    times: list[float] = []
    for _ in range(n):
        began = time.perf_counter()
        fn()
        times.append(time.perf_counter() - began)
    return min(times)


@pytest.mark.perf
def test_caption_edit_validate_100_cues_2000_calls_budget() -> None:
    from vicp.core.caption_edit import validate
    from vicp.core.subtitle_sync import Cue

    cues = [Cue(2.0 * index, 2.0 * index + 1.5, f"line {index} spoken here") for index in range(100)]
    broken = [Cue(0.0, 5.0, "first"), Cue(2.0, 3.0, "overlapping"), Cue(4.0, 4.0, " ")]

    def work() -> None:
        for _ in range(2000):
            assert validate(cues) == []
        assert len(validate(broken)) == 3

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_text_layout_measure_fallback_5000_calls_budget() -> None:
    from vicp.core.text_layout import FontQuery, measure

    font = FontQuery("missing-family", 32, path=None)
    text = "A deterministic fallback keeps layout working without any installed font.\n第二行 mixed script text."

    def work() -> None:
        for _ in range(5000):
            metrics = measure(text, font)
            assert metrics.line_count == 2
            assert metrics.width > 0.0 and metrics.height > 0.0
            assert metrics.lines[0].startswith("A deterministic")

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_chapters_build_validate_and_timestamps_100_cues_2000_calls_budget() -> None:
    from vicp.core.chapters import build_chapters, format_timestamp, validate_chapters, youtube_timestamps

    cues = [(index * 12.0, index * 12.0 + 10.0, f"chapter topic {index}") for index in range(100)]

    def work() -> None:
        for _ in range(2000):
            chapters = build_chapters(cues, min_gap_s=30.0)
            assert len(chapters) == 34
            assert chapters[0].start_s == 0.0
            assert validate_chapters(chapters, 1200.0) == []
            text = youtube_timestamps(chapters)
            assert text.startswith("0:00 chapter topic 0")
            assert format_timestamp(3725.4) == "1:02:05"

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_music_sync_snap_and_nearest_40_cuts_500_calls_budget() -> None:
    from vicp.core.music_sync import beat_aligned_durations, nearest_beat_for_cuts, snap_cuts_to_beats

    beats = [index * 0.5 for index in range(120)]
    cuts = [index * 1.5 + 0.13 for index in range(40)]

    def work() -> None:
        for _ in range(500):
            plan = snap_cuts_to_beats(cuts, beats, max_snap_s=0.25)
            assert len(plan.cuts_s) == 40
            assert plan.snapped is True
            assert len(plan.beats_used) + len(plan.off_beat) == 40
            assert len(nearest_beat_for_cuts(cuts, beats)) == 40
            assert len(beat_aligned_durations(beats, 60.0)) == len(set(beats)) + 1

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_ducking_envelope_and_sidechain_100_segments_1000_calls_budget() -> None:
    from vicp.core.ducking import DuckConfig, duck_envelope, ffmpeg_sidechain_filter, plan_ducking

    config = DuckConfig(depth_db=-12.0, attack_s=0.05, release_s=0.35, hold_s=0.2)
    segments = [(index * 6.0, index * 6.0 + 4.0) for index in range(100)]

    def work() -> None:
        for _ in range(1000):
            envelope = duck_envelope(segments, config, 600.0)
            assert envelope[0][0] == 0.0 and envelope[-1][0] == 600.0
            plan = plan_ducking(segments, -6.0, config, 600.0)
            assert len(plan) == len(envelope)
            assert plan[0]["t"] == 0.0
            assert ffmpeg_sidechain_filter(config).startswith("sidechaincompress=")

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_loudness_profiles_and_filters_5000_calls_budget() -> None:
    from vicp.core.loudness import LoudnessProfile, get_profile, list_profiles, loudnorm_filter, validate_profile

    names = list_profiles()
    bad = LoudnessProfile("bad", -3.0, 3.0, 80.0)

    def work() -> None:
        for index in range(5000):
            profile = get_profile(names[index % len(names)])
            assert profile is not None
            assert validate_profile(profile) == []
            assert loudnorm_filter(profile).startswith("loudnorm=I=")
        assert get_profile("missing") is None
        assert len(validate_profile(bad)) == 3

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_metadata_build_validate_and_dict_1000_calls_budget() -> None:
    from vicp.core.metadata import build_metadata, to_dict, validate_metadata

    topic = "How a tiny rendering engine keeps every frame deterministic"
    summary = (
        "A deterministic renderer treats each frame as a pure function of time. "
        "It caches fonts, measures text once and reuses the same timeline math for previews and exports."
    )

    def work() -> None:
        for _ in range(1000):
            for platform in ("youtube", "tiktok", "instagram", "linkedin"):
                meta = build_metadata(topic, summary, platform=platform, max_tags=6)
                assert meta.title and meta.description and 0 < len(meta.tags) <= 6
                assert validate_metadata(meta, platform) == []
                payload = to_dict(meta)
                assert payload["title"] == meta.title and payload["tags"] == meta.tags
        assert validate_metadata(meta, "unknown-platform") == ["unknown platform: 'unknown-platform'"]

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_version_diff_200_files_and_content_2000_calls_budget() -> None:
    from vicp.core.version_diff import diff_content, diff_versions, summarize

    old_files = [f"scene_{index:03d}.json" for index in range(200)]
    new_files = old_files[50:] + [f"extra_{index:03d}.json" for index in range(20)]
    old_text = "\n".join(f"line {index}" for index in range(200))
    new_text = "\n".join(f"line {index}" for index in range(100, 250))

    def work() -> None:
        for _ in range(2000):
            diff = diff_versions(old_files, new_files)
            assert len(diff.added) == 20 and len(diff.removed) == 50 and len(diff.unchanged) == 150
            assert summarize(diff) == "added 20, removed 50, changed 0, unchanged 150"
            content = diff_content(old_text, new_text)
            assert len(content["added_lines"]) == 50
            assert len(content["removed_lines"]) == 100
            assert len(content["unchanged_lines"]) == 100

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_frame_sampler_plans_and_grids_5000_calls_budget() -> None:
    from vicp.core.frame_sampler import clamp_positions, contact_sheet_grid, plan_samples

    positions = [index * 7.5 for index in range(20)] + [-3.0, 500.0]

    def work() -> None:
        for index in range(5000):
            plan = plan_samples(123.4, 12, "keyframes" if index % 2 else "uniform")
            assert plan.count == 12 and plan.positions == sorted(plan.positions)
            assert plan.positions[0] >= 0.0 and plan.positions[-1] <= 123.4
            assert clamp_positions(positions, 100.0)[0] == 0.0
            cols, rows = contact_sheet_grid(12)
            assert cols * rows >= 12
        assert plan_samples(-5.0, 3).positions == [0.0, 0.0, 0.0]

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_templates_lookup_and_instantiate_5000_calls_budget() -> None:
    from vicp.core.templates import get_template, instantiate, list_templates, required_roles

    names = list_templates()
    fills = {role: f"content for {role}" for name in names for role in required_roles(name)}

    def work() -> None:
        for _ in range(5000):
            for name in names:
                assert get_template(name) is not None
                assert required_roles(name)
                timeline = instantiate(name, fills)
                assert len(timeline["slots"]) >= len(timeline["filled"])
                assert timeline["filled"]
        assert get_template("missing") is None

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_watermark_validate_and_filter_5000_calls_budget() -> None:
    from vicp.core.watermark import POSITIONS, Watermark, ffmpeg_args, overlay_filter, validate

    def work() -> None:
        for index in range(5000):
            mark = Watermark("logo.png", position=POSITIONS[index % len(POSITIONS)], opacity=0.8, scale=0.12)
            assert validate(mark) == []
            fragment = overlay_filter(mark, 1920, 1080)
            assert fragment.startswith("[1:v]format=rgba") and fragment.endswith("[wm]")
            args = ffmpeg_args(mark, 1920, 1080)
            assert args[0] == "-i" and args[-1] == "[wm]"
        assert len(validate(Watermark("logo.png", opacity=2.0, scale=0.0, margin_px=-1))) == 3

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_localize_plan_and_validation_5000_calls_budget() -> None:
    from vicp.core.localize import estimate_cost, plan_localization, rtl_locales, validate_locale

    targets = ["es", "fr", "ar", "ja"]

    def work() -> None:
        for _ in range(5000):
            plan = plan_localization("en", targets, dub=True)
            assert plan.translate is True and plan.subtitle_formats == ["srt", "vtt"]
            assert estimate_cost(plan, 10.0) == 2.0
            assert validate_locale("ar") and not validate_locale("xx")
            assert rtl_locales() == ["ar"]

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_thumbnails_plan_and_choose_5000_calls_budget() -> None:
    from vicp.core.thumbnails import candidate_frames, choose, plan_thumbnail

    scenes = [(index * 10.0, index * 10.0 + 8.0) for index in range(30)]

    def work() -> None:
        for _ in range(5000):
            candidates = candidate_frames(300.0, 5)
            assert len(candidates) == 5
            chosen, reason = choose(candidates, 300.0)
            assert 0.0 < chosen < 300.0 and reason
            plan = plan_thumbnail(300.0, scenes)
            assert plan.chosen_s == 94.0
            assert 0.0 <= plan.score <= 1.0

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_logo_anim_keyframes_for_every_reveal_5000_calls_budget() -> None:
    from vicp.core.logo_anim import get_reveal, keyframes, list_reveals

    names = list_reveals()

    def work() -> None:
        for index in range(5000):
            reveal = get_reveal(names[index % len(names)])
            assert reveal is not None
            fps = 30 if index % 2 else 60
            frames = keyframes(reveal, fps)
            assert len(frames) == 8
            assert frames[0]["f"] == 0
            assert frames[-1]["f"] == max(2, round(reveal.duration_f * fps / 30)) - 1
            assert 0.0 <= frames[-1]["opacity"] <= 1.0

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_color_match_stats_and_gains_250_pixels_1000_calls_budget() -> None:
    from vicp.core.color_match import ffmpeg_colorbalance, match_gains, stats_from_pixels, summarize

    src_pixels = [((index * 7) % 256, (index * 13) % 256, (index * 29) % 256) for index in range(250)]
    ref_pixels = [((index * 5 + 40) % 256, (index * 11 + 30) % 256, (index * 23 + 20) % 256) for index in range(250)]

    def work() -> None:
        for _ in range(1000):
            gains = match_gains(stats_from_pixels(src_pixels), stats_from_pixels(ref_pixels))
            assert set(gains) == {"r", "g", "b", "luma_offset"}
            assert 0.25 <= gains["r"] <= 4.0
            assert ffmpeg_colorbalance(gains).startswith("colorbalance=rs=")
            assert summarize(gains).startswith("color match: ")

    assert best_of(3, work) < 1.5


@pytest.mark.perf
def test_scene_components_svg_builders_1000_calls_budget() -> None:
    from vicp.core.scene_components import bar_chart, caption_line, stat_card, text_card

    values = [3.0, 7.5, 2.0, 9.5, 5.0, 6.5]
    labels = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]

    def work() -> None:
        for _ in range(1000):
            card = text_card("Deterministic frames", "every frame is a pure function of time")
            assert card.tag == "svg" and card.attrs["width"] == "1080"
            stat = stat_card("renders", "12,480")
            assert stat.tag == "svg" and len(stat.children) == 3
            chart = bar_chart(values, labels)
            assert chart.tag == "svg" and len(chart.children) >= len(values)
            line = caption_line("one caption per spoken line")
            assert line.tag == "svg" and len(line.children) == 2

    assert best_of(3, work) < 1.0
