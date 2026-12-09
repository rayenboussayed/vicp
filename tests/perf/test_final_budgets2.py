"""Performance budgets for the newest modules, final round.

Budgets are generous upper bounds, not targets: each one leaves a wide margin over what the code
costs on a modest CPU-only machine, so it only fails when a change makes the work pathologically
slower (an accidental O(n^2) loop, a per-call re-parse, a regex compiled inside the loop). Every
measurement is the best of a few runs, so a noisy neighbour on a shared box cannot fail the suite.

Coverage check before writing (grep over ``tests/perf`` for each name): ``lipsync_render`` and
``local_video_gen`` had no perf coverage at all. ``determinism.compare_runs`` (100 frames),
``artifact_schema.validate_named``, ``interchange`` (from_fcpxml/from_edl), ``film_html.apply_overrides``
and ``scene_components`` (svg builders bundle) already had perf tests for other APIs; the budgets here
pin the exact call shapes and volumes requested: ``compare_runs`` on 50 PNGs, ``timecode`` and
``validate_named`` at 5000 calls, ``apply_overrides`` at 2000 and ``bar_chart`` alone at 500.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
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
def test_lipsync_render_mouth_states_10s_audio_100_calls_budget() -> None:
    import numpy as np

    from vicp.core.lipsync_render import mouth_states

    rate = 16_000
    samples = np.sin(np.arange(rate * 10, dtype=np.float64) / 40.0)

    def work() -> None:
        for _ in range(100):
            states = mouth_states(samples, rate)
            assert len(states) == 300
            assert states[0].at_s == 0.0 and states[-1].at_s == pytest.approx(299 / 30)
            assert all(0.0 <= state.openness <= 1.0 for state in states)
            assert all(0.6 <= state.width_scale <= 1.4 for state in states)

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_local_video_gen_plan_5000_calls_budget() -> None:
    from vicp.core.local_video_gen import plan

    def work() -> None:
        for index in range(5000):
            request = plan(f"prompt {index}", width=320, height=192, frames=9, fps=8, model="wan", seed=index)
            assert request.width == 320 and request.height == 192
            assert request.frames == 9 and request.fps == 8
            assert request.model == "wan" and request.seed == index
            assert request.prompt == f"prompt {index}"

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_local_video_gen_encode_args_5000_calls_budget() -> None:
    from vicp.core.local_video_gen import encode_args

    def work() -> None:
        for _ in range(5000):
            args = encode_args("frames", "clip.mp4", 24)
            assert args[0] == "-y" and args[-1] == "clip.mp4"
            assert args[args.index("-framerate") + 1] == "24"
            assert args[args.index("-i") + 1].endswith("frame_%04d.png")

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_determinism_compare_runs_50_pngs_50_calls_budget(tmp_path: Path) -> None:
    from PIL import Image

    from vicp.core.determinism import compare_runs

    def save_run(folder: Path) -> list[str]:
        folder.mkdir()
        paths: list[str] = []
        for index in range(50):
            path = folder / f"frame_{index:04d}.png"
            Image.new("RGB", (4, 3), (index % 256, 10, 20)).save(path)
            paths.append(str(path))
        return paths

    first = save_run(tmp_path / "first")
    second = save_run(tmp_path / "second")

    def work() -> None:
        for _ in range(50):
            report = compare_runs(first, second)
            assert report.ok and report.checked == 50
            assert report.mismatches == [] and report.missing == []

    assert best_of(3, work) < 2.0


@pytest.mark.perf
def test_artifact_schema_validate_named_5000_calls_budget() -> None:
    from vicp.core.artifact_schema import SCHEMAS, validate_named

    names = sorted(SCHEMAS)
    payloads: dict[str, dict[str, Any]] = {
        "script": {"lines": ["a", "b"], "word_count": 2},
        "render_report": {"output": "out.mp4", "ok": True, "duration_s": 1.5},
        "review": {"verdict": "ok", "score": 0.9, "notes": ["n"]},
    }

    def work() -> None:
        for index in range(5000):
            name = names[index % len(names)]
            errors = validate_named(name, payloads.get(name, {}))
            if name in payloads:
                assert not errors
        assert validate_named("missing-schema", {}) == ["unknown artifact schema: missing-schema"]

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_interchange_timecode_5000_calls_budget() -> None:
    from vicp.core.interchange import timecode

    def work() -> None:
        for frame in range(5000):
            stamp = timecode(frame, 29.97)
            assert len(stamp) == 11 and stamp.count(":") == 3
        assert timecode(0, 30) == "00:00:00:00"
        assert timecode(5000, 29.97) == "00:02:46:20"

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_film_html_apply_overrides_2000_calls_budget() -> None:
    from vicp.core.film_html import apply_overrides

    document = "<!doctype html>\n<html>\n<head>\n<title>film</title>\n</head>\n<body><p>stage</p></body>\n</html>\n"

    def work() -> None:
        current = document
        for index in range(2000):
            current = apply_overrides(current, {"edits": {f"clip-{index % 5}": {"x": index, "scale": 1.5}}})
        assert current.count("clip-4") == 1
        assert '"x": 1999' in current

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_scene_components_bar_chart_500_calls_budget() -> None:
    from vicp.core.scene_components import bar_chart

    values = [3.0, 7.5, 2.0, 9.5, 5.0, 6.5]
    labels = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]

    def work() -> None:
        for _ in range(500):
            chart = bar_chart(values, labels)
            assert chart.tag == "svg"
            assert len(chart.children) == 1 + len(values) + len(labels)

    assert best_of(3, work) < 1.0
