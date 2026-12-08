"""Memory smoke tests for more core modules: bounded state, no retained payloads.

Same style as ``test_memory_modules.py`` and ``test_phase3_memory.py``: a warm-up
call so module imports and shared caches are not counted as growth, then
``tracemalloc`` over a repeated loop, plus weakrefs where retention is the risk.
Bounds are deliberately generous (whole mebibytes, never absolute allocation
counts) - these tests catch leaks and unbounded growth, they do not measure
exact allocations.
"""

from __future__ import annotations

import gc
import tracemalloc
import weakref

MIB = 1024 * 1024


def test_storyboard_builds_are_collectable() -> None:
    from vicp.core.storyboard import generate_storyboard

    lines = ["Establish the city at dawn", "We build the launch", "The number is 42 percent"]
    refs = []
    for i in range(5000):
        board = generate_storyboard(f"topic-{i}", lines)
        refs.append(weakref.ref(board))
    del board
    gc.collect()

    # No module-level cache may hold on to any built storyboard.
    assert [ref for ref in refs if ref() is not None] == []


def test_caption_styles_lookup_does_not_grow_memory() -> None:
    from vicp.core.caption_styles import get_style, resolve_size

    style = get_style("karaoke")
    assert style is not None
    resolve_size(style, 1080)  # warm-up: nothing lazy on the first call

    tracemalloc.start()
    for i in range(5000):
        get_style("karaoke")
        resolve_size(style, 720 + (i % 4) * 120)
    _, peak = tracemalloc.get_traced_memory()
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 5 * MIB
    assert current < 5 * MIB


def test_layouts_to_pixels_does_not_grow_memory() -> None:
    from vicp.core.layouts import get_layout, to_pixels

    layout = get_layout("pip_corner")
    assert layout is not None
    box = layout.boxes["main"]
    to_pixels(box, 1920, 1080)  # warm-up

    tracemalloc.start()
    for i in range(5000):
        to_pixels(box, 1080 + i % 100, 1920 - i % 100)
    _, peak = tracemalloc.get_traced_memory()
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 5 * MIB
    assert current < 5 * MIB


def test_palettes_blend_and_css_vars_do_not_grow_memory() -> None:
    from vicp.core.palettes import blend, get_palette, to_css_vars, validate_hex

    palette = get_palette("midnight")
    assert palette is not None
    blend(palette.background, palette.foreground, 0.5)  # warm-up: hex parsing and formatting

    tracemalloc.start()
    for i in range(5000):
        blend(palette.background, palette.foreground, (i % 100) / 100)
        to_css_vars(palette)
        validate_hex(palette.accent)
    _, peak = tracemalloc.get_traced_memory()
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 5 * MIB
    assert current < 5 * MIB


def test_shot_list_parse_does_not_grow_memory() -> None:
    from vicp.core.shot_list import parse_shot_list, to_markdown, total_duration

    text = "\n".join(f"{i}. shot number {i} of the day (dur: {i % 7 + 1}s) [wide lens]" for i in range(1, 21))
    shots = parse_shot_list(text)
    assert len(shots) == 20
    to_markdown(shots)  # warm-up

    tracemalloc.start()
    for _ in range(2000):
        parsed = parse_shot_list(text)
        to_markdown(parsed)
        total_duration(parsed)
    _, peak = tracemalloc.get_traced_memory()
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 5 * MIB
    assert current < 5 * MIB


def test_shot_validator_does_not_grow_memory() -> None:
    from vicp.core.shot_validator import fix_shot, validate_shot_list

    shots = [{"description": f"shot {i}", "shot_type": "wide", "duration_s": 2.0, "start": i} for i in range(20)]
    partial = {"duration_s": 2.0}
    validate_shot_list(shots)  # warm-up

    tracemalloc.start()
    for _ in range(2000):
        report = validate_shot_list(shots)
        fix_shot(partial)
    _, peak = tracemalloc.get_traced_memory()
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert report["ok"] is True
    assert peak < 5 * MIB
    assert current < 5 * MIB


def test_storyboard_diff_does_not_grow_memory() -> None:
    from vicp.core.storyboard_diff import diff_storyboards, summarize, to_dict

    old = [{"id": f"scene-{i}", "prompt": f"old prompt {i}", "duration_s": 3.0} for i in range(30)]
    new = [
        {"id": f"scene-{i}", "prompt": f"new prompt {i}" if i % 3 == 0 else f"old prompt {i}", "duration_s": 3.0}
        for i in range(25)
    ] + [{"id": "scene-extra", "prompt": "fresh", "duration_s": 2.0}]
    diff_storyboards(old, new)  # warm-up

    tracemalloc.start()
    for _ in range(2000):
        diff = diff_storyboards(old, new)
        summarize(diff)
        to_dict(diff)
    _, peak = tracemalloc.get_traced_memory()
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert len(diff.added) == 1
    assert len(diff.removed) == 5
    assert peak < 5 * MIB
    assert current < 5 * MIB


def test_chapters_build_does_not_grow_memory() -> None:
    from vicp.core.chapters import build_chapters, validate_chapters, youtube_timestamps

    cues = [(i * 10.0, i * 10.0 + 8.0, f"section {i} talks about topic {i % 5}") for i in range(60)]
    chapters = build_chapters(cues)
    assert len(chapters) > 1
    youtube_timestamps(chapters)  # warm-up

    tracemalloc.start()
    for _ in range(2000):
        built = build_chapters(cues)
        youtube_timestamps(built)
        validate_chapters(built, 600.0)
    _, peak = tracemalloc.get_traced_memory()
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert validate_chapters(built, 600.0) == []
    assert peak < 5 * MIB
    assert current < 5 * MIB


def test_waveform_peaks_do_not_grow_memory() -> None:
    from vicp.core.waveform import from_samples, to_dict, to_svg

    samples = [(i % 200) / 100.0 - 1.0 for i in range(10_000)]
    peaks = from_samples(samples, buckets=100)
    assert peaks.buckets == 100
    to_svg(peaks)  # warm-up

    tracemalloc.start()
    for _ in range(500):
        rendered = from_samples(samples, buckets=100)
        to_svg(rendered)
        to_dict(rendered)
    _, peak = tracemalloc.get_traced_memory()
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_music_sync_does_not_grow_memory() -> None:
    from vicp.core.music_sync import beat_aligned_durations, nearest_beat_for_cuts, snap_cuts_to_beats

    cuts = [i * 0.5 for i in range(20)]
    beats = [i * 0.25 for i in range(40)]
    snap_cuts_to_beats(cuts, beats)  # warm-up

    tracemalloc.start()
    for _ in range(1000):
        snap_cuts_to_beats(cuts, beats)
        beat_aligned_durations(beats, 10.0)
        nearest_beat_for_cuts(cuts, beats)
    _, peak = tracemalloc.get_traced_memory()
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 5 * MIB
    assert current < 5 * MIB


def test_ducking_envelope_does_not_grow_memory() -> None:
    from vicp.core.ducking import DuckConfig, duck_envelope, ffmpeg_sidechain_filter, plan_ducking

    segments = [(i * 2.0, i * 2.0 + 1.2) for i in range(20)]
    config = DuckConfig()
    duck_envelope(segments, config, 60.0)  # warm-up

    tracemalloc.start()
    for _ in range(2000):
        duck_envelope(segments, config, 60.0)
        plan_ducking(segments, -6.0, config, 60.0)
        ffmpeg_sidechain_filter(config)
    _, peak = tracemalloc.get_traced_memory()
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 5 * MIB
    assert current < 5 * MIB


def test_metadata_build_does_not_grow_memory() -> None:
    from vicp.core.metadata import build_metadata, to_dict, validate_metadata

    summary = (
        "A tool that renders videos from code with captions, music and motion graphics "
        "for social platforms, product launches and explainer channels."
    )
    build_metadata("Rendering videos from code", summary)  # warm-up

    tracemalloc.start()
    for i in range(2000):
        meta = build_metadata(f"Rendering videos from code {i}", summary, platform="youtube")
        validate_metadata(meta, "youtube")
        to_dict(meta)
    _, peak = tracemalloc.get_traced_memory()
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 5 * MIB
    assert current < 5 * MIB
