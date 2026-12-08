"""More performance budgets for the newest modules.

Budgets are generous upper bounds, not targets: each one leaves a wide margin over what the code
costs on a modest CPU-only machine, so it only fails when a change makes the work pathologically
slower (an accidental O(n^2) loop, a per-call re-parse, a whole-file read, ...). Every measurement
is the best of a few runs, so a noisy neighbour on a shared box cannot fail the suite.

Every API from the candidate list exists in this codebase, so nothing was dropped:
``previewer.Previewer`` with prefetch, ``audio_dsp.limiter``, ``audio_dsp.resample_sinc``,
``plugin_runtime.PluginRegistry.summary``, ``timeline_waveform.to_svg_strip``,
``transform_anim.sample``, ``color.Color.from_hex``/``to_css`` and ``frame_inspect.every_times``.
The two sinc-resampler budgets are larger because 20 band-limited resamples of 5 s of audio
genuinely cost seconds; the rest stay at 1 s.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

PLUGIN_ENTRY = """\
def run(params):
    return {"params": params, "ok": True}
"""


def best_of(n: int, fn: Callable[[], Any]) -> float:
    """Return the fastest of ``n`` runs of ``fn``, in seconds (same helper as tests/perf/test_budgets.py)."""
    times: list[float] = []
    for _ in range(n):
        began = time.perf_counter()
        fn()
        times.append(time.perf_counter() - began)
    return min(times)


def _write_plugin_tree(root: Path, count: int) -> None:
    """Write ``count`` minimal plugins under ``root``, each declaring one workbench, service and connector."""
    for index in range(count):
        folder = root / f"plugin-{index:02d}"
        folder.mkdir()
        manifest: dict[str, object] = {
            "name": f"plugin-{index:02d}",
            "version": "1.0.0",
            "kind": "editor",
            "entry": "main.py",
            "workbenches": [f"workbench-{index:02d}"],
            "services": [{"name": f"service-{index:02d}", "kind": "speech"}],
            "connectors": [f"connector-{index:02d}"],
        }
        (folder / "plugin.json").write_text(json.dumps(manifest), encoding="utf-8")
        (folder / "main.py").write_text(PLUGIN_ENTRY, encoding="utf-8")


@pytest.mark.perf
def test_previewer_prefetch_50_seeks_budget() -> None:
    from types import SimpleNamespace

    import numpy as np

    from vicp.core.previewer import Previewer, PreviewOptions

    class FakeCompositor:
        """Minimal compositor stand-in: solid frames tagged with the frame number."""

        def __init__(self) -> None:
            self.tl = SimpleNamespace(duration_f=200)

        def frame(self, f: int) -> Any:
            return np.full((6, 8, 3), f % 256, np.uint8)

    previewer = Previewer(FakeCompositor(), PreviewOptions(prefetch=8, cache_frames=16))

    def work() -> None:
        for index in range(50):
            previewer.seek((index * 37) % 180)
        stats = previewer.stats()
        assert stats["prepared"] > 0 and stats["misses"] > 0

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_audio_dsp_limiter_5s_20_calls_budget() -> None:
    import numpy as np

    from vicp.core.audio_dsp import limiter

    rate = 48000
    signal = 2.0 * np.sin(2 * np.pi * 440 * np.arange(5 * rate) / rate)  # hot enough that it limits

    def work() -> None:
        for _ in range(20):
            limited = limiter(signal, rate, ceiling_db=-1.0)
        assert limited.shape == signal.shape and np.max(np.abs(limited)) < 1.0

    assert best_of(3, work) < 4.0


@pytest.mark.perf
def test_audio_dsp_resample_sinc_5s_20_calls_budget() -> None:
    import numpy as np

    from vicp.core.audio_dsp import resample_sinc

    signal = np.sin(2 * np.pi * 440 * np.arange(5 * 48000) / 48000)

    def work() -> None:
        for _ in range(20):
            converted = resample_sinc(signal, 48000, 44100)
        assert len(converted) == round(len(signal) * 44100 / 48000)

    assert best_of(3, work) < 10.0


@pytest.mark.perf
def test_plugin_registry_summary_1000_calls_budget(tmp_path: Path) -> None:
    from vicp.core.plugin_runtime import PluginRegistry

    _write_plugin_tree(tmp_path, 10)
    registry = PluginRegistry(sandboxed=False)
    assert len(registry.load(str(tmp_path))) == 10

    def work() -> None:
        for _ in range(1000):
            counts = registry.summary()
        assert counts == {"workbench": 10, "service": 10, "connector": 10}

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_timeline_waveform_to_svg_strip_100_calls_budget() -> None:
    from vicp.core.timeline_waveform import from_audio_samples, to_svg_strip

    waveforms = [
        from_audio_samples(
            [((i * 7 + row) % 200 - 100) / 100 for i in range(2000)],
            f"audio-{row}",
            f"audio-{row}.wav",
            row * 30,
        )
        for row in range(4)
    ]

    def work() -> None:
        for _ in range(100):
            markup = to_svg_strip(waveforms)
        assert markup.startswith("<svg") and markup.count("<rect") == 400

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_transform_anim_sample_5000_calls_budget() -> None:
    from vicp.core.transform_anim import from_keyframes, sample

    track = from_keyframes(
        {
            "x": [
                {"t": 0.0, "value": 10.0},
                {"t": 30.0, "value": 50.0, "easing": "ease_in_out"},
                {"t": 60.0, "value": 20.0},
            ],
            "y": [{"t": 0.0, "value": 5.0}, {"t": 60.0, "value": 45.0}],
            "opacity": [{"t": 0.0, "value": 1.0}, {"t": 15.0, "value": 0.5}, {"t": 60.0, "value": 1.0}],
            "rotation": [{"t": 0.0, "value": 0.0}, {"t": 60.0, "value": 90.0, "easing": "ease_out"}],
        }
    )

    def work() -> None:
        for index in range(5000):
            transform = sample(track, (index % 6000) / 100)
        assert 20.0 <= transform.x <= 50.0 and 0.5 <= transform.opacity <= 1.0

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_color_from_hex_to_css_5000_calls_budget() -> None:
    from vicp.core.color import Color

    def work() -> None:
        for index in range(5000):
            css = Color.from_hex(f"#{index % 0xFFFFFF:06x}").to_css()
        assert css.startswith("rgb(")

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_frame_inspect_every_times_5000_calls_budget() -> None:
    from vicp.core.frame_inspect import every_times

    def work() -> None:
        for _ in range(5000):
            times = every_times(120.0, 0.5)
        assert len(times) == 240 and times[0] == 0.0 and times[-1] == 119.5

    assert best_of(3, work) < 1.0
