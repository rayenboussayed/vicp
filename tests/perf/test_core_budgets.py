"""Performance budgets for core modules not covered by the other perf suites.

Budgets are generous upper bounds, not targets: each one leaves a wide margin over what the code
costs on a modest CPU-only machine, so it only fails when a change makes the work pathologically
slower (an accidental O(n^2) loop, a per-call re-parse, a whole-file read, ...). Every measurement
is the best of a few runs, so a noisy neighbour on a shared box cannot fail the suite.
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
def test_timeline_edit_1000_ops_on_100_layers_budget() -> None:
    from vicp.core.schemas import Layer, TextSource, Timeline
    from vicp.core.timeline_edit import reorder, set_enabled, split, trim

    tl = Timeline(
        fps=30,
        width=320,
        height=180,
        duration_f=300,
        layers=[Layer(id=f"l{i}", start_f=0, end_f=300, z=i, source=TextSource(text="Hi")) for i in range(100)],
    )
    order = [f"l{i}" for i in range(100)]

    def work() -> None:
        for i in range(1000):
            lid = f"l{i % 100}"
            trim(tl, lid, 10, 200)
            split(tl, lid, 150)
            reorder(tl, order[i % 100 :] + order[: i % 100])
            set_enabled(tl, lid, i % 2 == 0)

    assert best_of(3, work) < 2.0


@pytest.mark.perf
def test_subtitle_sync_1000_checks_on_500_cues_budget() -> None:
    from vicp.core.subtitle_sync import Cue, check_sync

    cues = [Cue(start_s=i * 2.0, end_s=i * 2.0 + 1.8, text="five small words here") for i in range(500)]

    assert best_of(3, lambda: [check_sync(cues) for _ in range(1000)]) < 2.0


@pytest.mark.perf
def test_storyboard_1000_constructions_budget() -> None:
    from vicp.core.storyboard import Shot, Storyboard, to_dict

    def work() -> None:
        for i in range(1000):
            shots = [
                Shot(index=j, line=f"line {j}", shot_type="medium", duration_s=2.0, prompt=f"shot {j}")
                for j in range(10)
            ]
            board = Storyboard(topic=f"topic {i}", shots=shots, total_s=20.0)
            to_dict(board)

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_media_profiles_1000_lookups_and_args_budget() -> None:
    from vicp.core.media_profiles import get_profile, list_profiles

    names = list_profiles()

    def work() -> None:
        for i in range(1000):
            profile = get_profile(names[i % len(names)])
            if profile is not None:
                profile.ffmpeg_output_args()

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_caption_styles_1000_resolves_budget() -> None:
    from vicp.core.caption_styles import get_style, list_styles, resolve_size

    names = list_styles()

    def work() -> None:
        for i in range(1000):
            style = get_style(names[i % len(names)])
            if style is not None:
                resolve_size(style, 1080 + i % 100)

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_layouts_1000_to_pixels_budget() -> None:
    from vicp.core.layouts import LAYOUTS, get_layout, to_pixels

    boxes = [box for layout in LAYOUTS.values() for box in layout.boxes.values()]

    def work() -> None:
        for i in range(1000):
            get_layout("grid_2x2")
            to_pixels(boxes[i % len(boxes)], 1920, 1080)

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_palettes_1000_blends_and_css_vars_budget() -> None:
    from vicp.core.palettes import PALETTES, blend, to_css_vars

    palettes = list(PALETTES.values())

    def work() -> None:
        for i in range(1000):
            palette = palettes[i % len(palettes)]
            blend(palette.background, palette.foreground, (i % 100) / 100)
            to_css_vars(palette)

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_typography_1000_word_times_and_staggers_budget() -> None:
    from vicp.core.typography import stagger_offsets, word_times

    words = [f"word{i}" for i in range(20)]

    def work() -> None:
        for i in range(1000):
            word_times(words, i / 100, wps=2.5)
            stagger_offsets(20, 0.05)

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_transition_lib_1000_lookups_budget() -> None:
    from vicp.core.transition_lib import ffmpeg_filter, get_transition, list_transitions

    names = list_transitions()

    def work() -> None:
        for i in range(1000):
            spec = get_transition(names[i % len(names)])
            if spec is not None:
                ffmpeg_filter(spec, i / 30)

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_sound_design_1000_cue_plans_budget() -> None:
    from vicp.core.sound_design import KINDS, cue_plan, total_duration

    events: list[dict[str, object]] = [{"t": i * 0.7, "kind": KINDS[i % len(KINDS)]} for i in range(100)]

    def work() -> None:
        for _ in range(1000):
            cue_plan("documentary", events)
        total_duration("documentary")

    assert best_of(3, work) < 2.0


@pytest.mark.perf
def test_reframe_1000_1080p_to_vertical_plans_budget() -> None:
    from vicp.core.reframe import plan_reframe

    def work() -> None:
        for _ in range(1000):
            plan_reframe(1920, 1080, 1080, 1920).ffmpeg_crop()

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_silence_cutter_1000_cut_plans_on_10_min_budget() -> None:
    from vicp.core.silence_cutter import cut_plan

    intervals = [{"start": i * 4.0 + 1.0, "end": i * 4.0 + 3.0} for i in range(150)]

    def work() -> None:
        for _ in range(1000):
            cut_plan(intervals, 600.0)

    assert best_of(3, work) < 1.0
