"""Memory smoke tests for the newest modules: bounded state, no retained payloads.

Same style as ``test_memory_more_modules.py`` and ``test_memory_extra_modules.py``:
a warm-up call so module imports and shared caches are not counted as growth, then
``tracemalloc`` over a repeated loop, plus a weakref where retention is the risk.
Bounds are deliberately generous (whole mebibytes, never absolute allocation
counts) - these tests catch leaks and unbounded growth, they do not measure
exact allocations.
"""

from __future__ import annotations

import gc
import json
import math
import tracemalloc
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from numpy.typing import NDArray

MIB = 1024 * 1024


def _static(value: Any) -> dict[str, Any]:
    return {"a": 0, "k": value}


def _lottie_data() -> dict[str, Any]:
    """A small two-layer animation: a static shape layer and a moving one."""
    return {
        "v": "5.7.4",
        "fr": 30,
        "ip": 0,
        "op": 90,
        "w": 100,
        "h": 80,
        "layers": [
            {
                "ty": 4,
                "nm": "shape",
                "ip": 0,
                "op": 90,
                "ks": {},
                "shapes": [
                    {
                        "ty": "gr",
                        "it": [
                            {"ty": "el", "p": _static([50, 40]), "s": _static([40, 30])},
                            {"ty": "rc", "p": _static([20, 20]), "s": _static([10, 6]), "r": _static(2)},
                            {"ty": "fl", "c": _static([1, 0.5, 0, 1])},
                        ],
                    }
                ],
            },
            {
                "ty": 4,
                "nm": "moving",
                "ip": 0,
                "op": 90,
                "ks": {"p": {"a": 1, "k": [{"t": 0, "s": [0, 0]}, {"t": 30, "s": [50, 60]}]}},
                "shapes": [{"ty": "gr", "it": [{"ty": "rc", "p": _static([0, 0]), "s": _static([8, 8])}]}],
            },
        ],
    }


class _FakeCompositor:
    """Minimal compositor stand-in: the previewer only reads ``tl.duration_f`` and ``frame``."""

    def __init__(self, duration_f: int) -> None:
        self.tl = SimpleNamespace(duration_f=duration_f)

    def frame(self, f: int) -> NDArray[np.uint8]:
        return np.full((4, 4, 3), f % 256, np.uint8)


def test_spectrum_frames_does_not_grow_memory() -> None:
    from vicp.core.spectrum import frames

    rate = 16000
    samples = [math.sin(2 * math.pi * 440 * i / rate) for i in range(rate * 10)]
    frames(samples, rate, fps=30)  # warm-up

    tracemalloc.start()
    for _ in range(10):
        result = frames(samples, rate, fps=30)
        assert len(result) >= 300  # 10 s at 30 fps
    _, peak = tracemalloc.get_traced_memory()
    del result
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 10 * MIB


def test_lottie_render_frame_does_not_grow_memory() -> None:
    from vicp.core.lottie import parse_lottie, render_frame

    anim = parse_lottie(_lottie_data())
    render_frame(anim, 0)  # warm-up

    tracemalloc.start()
    for i in range(1000):
        node = render_frame(anim, i % 90)
        assert node.tag == "svg"
    _, peak = tracemalloc.get_traced_memory()
    del node
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 10 * MIB


def test_batch_render_execute_results_are_collectable() -> None:
    from vicp.core.batch_render import RenderJob, execute, plan_batch

    jobs: list[dict[str, object]] = [
        {
            "id": f"job-{i}",
            "timeline_path": f"/tmp/timeline-{i}.json",
            "output_path": f"/tmp/output-{i}.mp4",
            "start_f": i,
            "end_f": i + 10,
        }
        for i in range(200)
    ]
    plan = plan_batch(jobs)

    def fake_render(job: RenderJob) -> str:
        return job.output_path

    first = execute(plan, fake_render)
    assert len(first) == 200
    assert all(result.ok for result in first)
    refs = [weakref.ref(result) for result in first]
    del first

    second = execute(plan, fake_render)
    gc.collect()

    # No module-level cache may hold on to an earlier batch's results.
    assert [ref for ref in refs if ref() is not None] == []
    assert len(second) == 200


def test_scene_graph_planning_does_not_grow_memory() -> None:
    from vicp.core.scene_graph import get_scene_info, plan_scenes

    lengths = [2.0, 3.5, 1.0, 4.0, 2.5]
    plan_scenes(lengths, overlap_s=0.25)  # warm-up

    tracemalloc.start()
    for i in range(2000):
        planned = plan_scenes(lengths, overlap_s=0.25)
        info = get_scene_info(planned, (i % 20) * 0.5)
        assert info
    _, peak = tracemalloc.get_traced_memory()
    del planned, info
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 5 * MIB
    assert current < 5 * MIB


def test_shelf_eq_does_not_grow_memory() -> None:
    from vicp.core.audio_dsp import shelf_eq

    rate = 16000
    samples = np.sin(2 * np.pi * 440 * np.arange(rate, dtype=np.float64) / rate)
    shelf_eq(samples, rate, low_gain_db=3.0, high_gain_db=-3.0)  # warm-up

    tracemalloc.start()
    for _ in range(500):
        filtered = shelf_eq(samples, rate, low_gain_db=3.0, high_gain_db=-3.0)
        assert filtered.shape == samples.shape
    _, peak = tracemalloc.get_traced_memory()
    del filtered
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 20 * MIB
    assert current < 20 * MIB


def test_provider_request_building_does_not_grow_memory() -> None:
    from vicp.core.provider_client import build_request

    payload: dict[str, Any] = {"input": "hello", "voice": "alloy"}
    build_request("openai", "tts", payload, api_key="sk-test")  # warm-up

    tracemalloc.start()
    for i in range(2000):
        request = build_request("openai", "tts", {**payload, "speed": i % 3}, api_key="sk-test")
        assert request.headers["Authorization"] == "Bearer sk-test"
    _, peak = tracemalloc.get_traced_memory()
    del request
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 5 * MIB
    assert current < 5 * MIB


def test_previewer_cache_stays_bounded() -> None:
    from vicp.core.previewer import Previewer, PreviewOptions

    previewer = Previewer(_FakeCompositor(1000), PreviewOptions(cache_frames=16))  # type: ignore[arg-type]
    for f in range(1000):
        previewer.frame(f)

    # There is no public length for the LRU (stats() only exposes counters), so the
    # bound is asserted on the cache itself: 1000 rendered frames, 16 kept.
    assert len(previewer._cache) == 16
    assert previewer.stats() == {
        "hits": 0,
        "misses": 1000,
        "rendered": 1000,
        "prepared": 0,
        "evictions": 0,
        "prepared_scenes": 0,
        "reused": 0,
    }


def test_checkpoint_history_is_bounded_by_design(tmp_path: Path) -> None:
    from vicp.core.checkpoint import CheckpointPolicy, CheckpointStore

    store = CheckpointStore(tmp_path / "checkpoints.json")
    for i in range(200):
        store.advance("script", CheckpointPolicy.GUIDED, creative=False, data={"take": i})

    # One current checkpoint per stage, one archived entry per superseded advance:
    # 200 advances leave exactly 199 in history, never a growing duplicate.
    assert store.load("script") is not None
    assert len(store.list()) == 1
    assert len(store.superseded("script")) == 199


def test_plugin_discovery_does_not_retain_previous_results(tmp_path: Path) -> None:
    from vicp.core.plugin_manifest import discover

    for i in range(100):
        plugin_dir = tmp_path / f"plugin-{i:03d}"
        plugin_dir.mkdir()
        manifest = {"name": f"plugin-{i:03d}", "version": "1.0.0", "kind": "effect", "entry": "plugin.py"}
        (plugin_dir / "plugin.json").write_text(json.dumps(manifest), encoding="utf-8")

    first = discover(tmp_path)
    assert len(first) == 100
    refs = [weakref.ref(manifest) for manifest in first]
    del first

    second = discover(tmp_path)
    gc.collect()

    # A second discovery must not hand back (or cache) the first run's manifests.
    assert [ref for ref in refs if ref() is not None] == []
    assert [manifest.name for manifest in second] == [f"plugin-{i:03d}" for i in range(100)]
