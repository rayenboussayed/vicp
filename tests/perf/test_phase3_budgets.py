"""Performance budgets for the newest Phase 3 core modules.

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
def test_chroma_key_plan_and_filter_budget() -> None:
    from vicp.core.chroma_key import ffmpeg_filter, plan

    def work() -> None:
        for _ in range(1000):
            ffmpeg_filter(plan(color=(0, 255, 0), similarity=0.1, blend=0.1, despill=0.5))

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_beauty_plan_and_filter_budget() -> None:
    from vicp.core.beauty import ffmpeg_filter, plan

    def work() -> None:
        for _ in range(1000):
            ffmpeg_filter(plan(smoothing=0.4, sharpen=0.2, brightness=0.05, warmth=0.1))

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_proxy_media_4k_plan_budget() -> None:
    from vicp.core.proxy_media import plan

    def work() -> None:
        for _ in range(1000):
            plan(3840, 2160, "half")

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_multicam_switch_plan_budget() -> None:
    from vicp.core.multicam import Angle, plan_switches

    angles = [Angle(name=f"cam{i}", offset_s=float(i), duration_s=3600.0) for i in range(50)]

    assert best_of(3, lambda: plan_switches(angles, 3600.0)) < 1.0


@pytest.mark.perf
def test_face_tracking_budget() -> None:
    from vicp.core.face_tracking import Box, track_faces

    frames = [[Box(x=10.0 + f + 100.0 * j, y=20.0, w=80.0, h=80.0) for j in range(5)] for f in range(300)]

    assert best_of(3, lambda: track_faces(frames)) < 1.0


@pytest.mark.perf
def test_editor_command_search_budget() -> None:
    from vicp.core.editor_commands import search

    queries = ("", "zoom", "clip")

    def work() -> None:
        for i in range(1000):
            search(queries[i % len(queries)])

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_plugin_manifest_parse_budget() -> None:
    from vicp.core.plugin_manifest import parse_manifest

    data: dict[str, object] = {
        "name": "demo",
        "version": "1.2.0",
        "kind": "effect",
        "entry": "main.py",
        "capabilities": ["grade", "key"],
        "description": "demo plugin",
    }

    def work() -> None:
        for _ in range(1000):
            parse_manifest(data)

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_video_tags_frame_budget() -> None:
    from vicp.core.video_tags import tags_from_frame

    pixels = [((x * 7 + y * 13) % 256, (x * 11) % 256, (y * 17) % 256) for y in range(48) for x in range(64)]

    def work() -> None:
        prev = tags_from_frame(pixels, 0.0)
        for i in range(1, 1000):
            prev = tags_from_frame(pixels, i / 30.0, prev)

    assert best_of(3, work) < 2.0
