"""Performance budgets for the newest modules.

Budgets are generous upper bounds, not targets: each one leaves a wide margin over what the code
costs on a modest CPU-only machine, so it only fails when a change makes the work pathologically
slower (an accidental O(n^2) loop, a per-call re-parse, a whole-file read, ...). Every measurement
is the best of a few runs, so a noisy neighbour on a shared box cannot fail the suite.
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
def test_spectrum_bands_and_frames_budget() -> None:
    import numpy as np

    from vicp.core.spectrum import frames, spectrum_bands

    t = np.arange(16000) / 16000
    samples = (0.8 * np.sin(2 * np.pi * 440 * t)).tolist()

    def work() -> None:
        for _ in range(5):
            spectrum_bands(samples, 16000)
            frames(samples, 16000, fps=30)

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_lottie_parse_and_render_frames_budget() -> None:
    from vicp.core.lottie import parse_lottie, render_frame

    def static(value: Any) -> dict[str, Any]:
        return {"a": 0, "k": value}

    path_value = {"a": 0, "k": {"i": [[0, 0]] * 3, "o": [[0, 0]] * 3, "v": [[0, 0], [10, 0], [10, 10]], "c": True}}
    layers: list[dict[str, Any]] = [
        {
            "ty": 4,
            "nm": "shapes",
            "ip": 0,
            "op": 60,
            "ks": {
                "p": {"a": 1, "k": [{"t": 0, "s": [0, 0], "e": [50, 50]}, {"t": 30, "s": [50, 50]}]},
                "o": static(100),
            },
            "shapes": [
                {
                    "ty": "gr",
                    "it": [
                        {"ty": "el", "p": static([10, 20]), "s": static([4, 4])},
                        {"ty": "rc", "p": static([30, 40]), "s": static([10, 6]), "r": static(2)},
                        {"ty": "sh", "ks": path_value},
                        {"ty": "fl", "c": static([1, 0.5, 0, 1])},
                    ],
                }
            ],
        },
        {"ty": 1, "nm": "solid", "ip": 0, "op": 60, "ks": {}, "sw": 100, "sh": 80, "sc": "#123456"},
    ]
    data: dict[str, Any] = {"v": "5.7.4", "fr": 30, "ip": 0, "op": 60, "w": 100, "h": 80, "layers": layers}

    def work() -> None:
        anim = parse_lottie(data)
        for frame in range(60):
            render_frame(anim, frame)
        for _ in range(5):
            parse_lottie(data)

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_batch_render_execute_100_jobs_budget() -> None:
    from vicp.core.batch_render import execute, plan_batch

    plan = plan_batch(
        [
            {
                "id": f"job-{i}",
                "timeline_path": f"tl-{i}.json",
                "output_path": f"out-{i}.mp4",
                "start_f": 0,
                "end_f": 30,
            }
            for i in range(100)
        ]
    )

    def render(job: Any) -> str:
        return job.output_path

    def work() -> list[Any]:
        return execute(plan, render)

    assert len(work()) == 100
    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_scene_graph_render_50_frames_budget() -> None:
    from PIL import Image

    from vicp.core.scene_graph import plan_scenes, render_scenes
    from vicp.core.schemas import Timeline

    class FakeCompositor:
        """Duck-typed compositor: a real timeline and solid-colour frames."""

        def __init__(self) -> None:
            self.tl = Timeline(fps=10, duration_f=50)

        def frame(self, f: int) -> Image.Image:
            return Image.new("RGB", (8, 8), (f % 256, 0, 0))

    plan = plan_scenes([2.0, 3.0])  # 50 frames at 10 fps

    def work() -> list[Image.Image]:
        return render_scenes(FakeCompositor(), plan)

    assert len(work()) == 50
    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_audio_dsp_shelf_eq_and_mid_side_budget() -> None:
    import numpy as np

    from vicp.core.audio_dsp import mid_side_width, shelf_eq

    rate = 48000
    t = np.arange(rate) / rate
    stereo = np.stack([0.5 * np.sin(2 * np.pi * 440 * t), 0.4 * np.sin(2 * np.pi * 660 * t)], axis=1)

    def work() -> None:
        shelf_eq(stereo, rate, low_gain_db=3.0, high_gain_db=-3.0)
        mid_side_width(stereo, 0.5)

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_provider_client_build_and_parse_1000_calls_budget() -> None:
    from vicp.core.provider_client import build_request, parse_response

    payload = {"prompt": "a cat", "num_frames": 16}
    response = {"video": {"url": "https://cdn.example/a.mp4"}, "request_id": "req-1", "seed": 7, "model": "m"}

    def work() -> None:
        for _ in range(1000):
            req = build_request("fal", "video_gen", payload, api_key="sk-test")
            parsed = parse_response(req.provider, req.capability, response)
        assert parsed["asset_url"] == "https://cdn.example/a.mp4"

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_determinism_compare_100_frames_budget(tmp_path: Path) -> None:
    from PIL import Image

    from vicp.core.determinism import compare_runs

    def save_run(folder: Path) -> list[str]:
        folder.mkdir()
        paths: list[str] = []
        for i in range(100):
            path = folder / f"frame_{i:04d}.png"
            Image.new("RGB", (4, 3), (i % 256, 10, 20)).save(path)
            paths.append(str(path))
        return paths

    first = save_run(tmp_path / "first")
    second = save_run(tmp_path / "second")
    assert compare_runs(first, second).ok
    assert best_of(3, lambda: compare_runs(first, second)) < 2.0


@pytest.mark.perf
def test_previewer_1000_cache_hits_budget() -> None:
    from types import SimpleNamespace

    import numpy as np

    from vicp.core.previewer import Previewer, PreviewOptions

    class FakeCompositor:
        """Minimal compositor stand-in: solid frames tagged with the frame number."""

        def __init__(self) -> None:
            self.tl = SimpleNamespace(duration_f=10)

        def frame(self, f: int) -> Any:
            return np.full((6, 8, 3), f % 256, np.uint8)

    previewer = Previewer(FakeCompositor(), PreviewOptions(cache_frames=4))
    first = previewer.frame(3)

    def work() -> None:
        for _ in range(1000):
            previewer.frame(3)

    assert best_of(3, work) < 1.0
    assert previewer.stats() == {
        "hits": 3000,
        "misses": 1,
        "rendered": 1,
        "prepared": 0,
        "evictions": 0,
        "prepared_scenes": 0,
        "reused": 0,
    }
    assert previewer.frame(3) is first


@pytest.mark.perf
def test_checkpoint_stage_policy_and_advance_budget(tmp_path: Path) -> None:
    from vicp.core.checkpoint import CheckpointPolicy, CheckpointStore, stage_policy

    store = CheckpointStore(tmp_path / "checkpoints.json")

    def work() -> None:
        for i in range(1000):
            stage_policy("script", CheckpointPolicy.GUIDED, creative=i % 2 == 0)
        for i in range(25):
            store.advance("script", CheckpointPolicy.AUTO_NONCREATIVE, creative=False, data={"take": i})

    assert best_of(3, work) < 2.0


@pytest.mark.perf
def test_plugin_manifest_parse_1000_budget() -> None:
    from vicp.core.plugin_manifest import parse_manifest

    data: dict[str, object] = {
        "name": "subtitle-burner",
        "version": "1.2.0",
        "kind": "effect",
        "entry": "plugin.py",
        "capabilities": ["subtitle_burn", "caption_style"],
        "description": "Burn subtitles into a clip.",
        "workbenches": ["edit"],
        "services": [{"name": "tts", "kind": "speech"}],
        "connectors": ["github"],
        "requires": ["ffmpeg"],
    }

    def work() -> None:
        for _ in range(1000):
            manifest = parse_manifest(data)
        assert manifest.name == "subtitle-burner"

    assert best_of(3, work) < 1.0
