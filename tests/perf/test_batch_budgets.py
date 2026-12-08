"""Performance budgets for batch workloads in the newest modules.

Budgets are generous upper bounds, not targets: each one leaves a wide margin over what the code
costs on a modest CPU-only machine, so it only fails when a change makes the work pathologically
slower (an accidental O(n^2) loop, a per-call re-parse, a whole-file read, ...). Every measurement
is the best of a few runs, so a noisy neighbour on a shared box cannot fail the suite.

Every API from the candidate list exists in this codebase, so nothing was dropped:
``plugin_runtime.PluginRegistry.load``, ``transform_anim.samples``,
``timeline_waveform.build_timeline_waveforms``, ``interchange.from_edl``,
``text_layout.overflow`` (MARKER mode), ``media_dir.register_fonts``,
``checkpoint.CheckpointStore.advance`` and ``storyboard_diff.diff_storyboards``.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from vicp.core.schemas import AudioTrack, Timeline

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


def _edl(event_count: int) -> str:
    """A CMX3600 EDL with ``event_count`` consecutive one-second events at 30 fps."""

    def tc(frames: int) -> str:
        return f"{frames // 108000:02d}:{frames // 1800 % 60:02d}:{frames // 30 % 60:02d}:{frames % 30:02d}"

    lines = ["TITLE: perf", "FCM: NON-DROP FRAME"]
    for index in range(event_count):
        record_in = index * 30
        lines.append(
            f"{index + 1:03d}  AX       V     C        "
            f"{tc(index * 15)} {tc(index * 15 + 30)} {tc(record_in)} {tc(record_in + 30)}"
        )
        lines.append(f"* FROM CLIP NAME: clip-{index:03d}.mp4")
    return "\n".join(lines) + "\n"


@pytest.mark.perf
def test_plugin_registry_load_20_plugins_10_times_budget(tmp_path: Path) -> None:
    from vicp.core.plugin_runtime import PluginRegistry

    _write_plugin_tree(tmp_path, 20)
    # Direct mode on purpose: the default sandbox spawns a subprocess per entry, which would
    # measure process startup instead of the registry's discovery and bookkeeping.
    registry = PluginRegistry(sandboxed=False)

    def work() -> None:
        for _ in range(10):
            loaded = registry.load(str(tmp_path))
        assert len(loaded) == 20
        assert all(plugin.errors == [] for plugin in loaded)
        assert registry.get("workbench", "workbench-00") is not None
        assert registry.list("connector") == [f"connector-{index:02d}" for index in range(20)]

    assert best_of(3, work) < 2.0


@pytest.mark.perf
def test_transform_anim_samples_1_min_track_20_runs_budget() -> None:
    from vicp.core.transform_anim import from_keyframes, samples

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
        for _ in range(20):
            sampled = samples(track, 60.0, fps=30)
        assert len(sampled) == 1800
        assert sampled[0][0] == 0 and sampled[-1][0] == 1799

    assert best_of(3, work) < 2.0


@pytest.mark.perf
def test_timeline_waveform_build_10_tracks_100_runs_budget() -> None:
    from vicp.core.timeline_waveform import build_timeline_waveforms

    tracks = [
        AudioTrack(asset=f"audio-{index}.wav", start_f=index * 30, role="voice" if index % 2 else "music")
        for index in range(10)
    ]
    tl = Timeline(duration_f=900, audio=tracks)
    samples_by_asset = {
        track.asset: [((i * 7 + index) % 200 - 100) / 100 for i in range(2000)] for index, track in enumerate(tracks)
    }

    def work() -> None:
        for _ in range(100):
            waveforms = build_timeline_waveforms(tl, samples_by_asset)
        assert len(waveforms) == 10
        assert waveforms[0].track_id == "audio-0" and waveforms[-1].track_id == "audio-9"

    assert best_of(3, work) < 2.0


@pytest.mark.perf
def test_interchange_from_edl_50_events_100_calls_budget() -> None:
    from vicp.core.interchange import from_edl

    edl = _edl(50)

    def work() -> None:
        for _ in range(100):
            timeline = from_edl(edl)
        assert len(timeline.layers) == 50
        assert timeline.duration_f == 50 * 30

    assert best_of(3, work) < 2.0


@pytest.mark.perf
def test_text_layout_overflow_marker_2000_calls_budget() -> None:
    from vicp.core.text_layout import FontQuery, TextOverflow, overflow

    font = FontQuery("Sans", 16)
    text = "The quick brown fox jumps over the lazy dog. " * 2

    def work() -> None:
        for _ in range(2000):
            truncated = overflow(text, 300, font, TextOverflow.MARKER)
        assert truncated.endswith("…") and len(truncated) < len(text)

    assert best_of(3, work) < 2.0


@pytest.mark.perf
def test_media_dir_register_fonts_50_fonts_100_calls_budget() -> None:
    from vicp.core.media_dir import MediaEntry, register_fonts

    entries = [
        MediaEntry(
            name=f"fonts/Family{index // 2}-{'Bold' if index % 2 else 'Regular'}.ttf",
            path=f"/media/fonts/family{index // 2}-{index % 2}.ttf",
            kind="font",
            size_bytes=1000 + index,
        )
        for index in range(50)
    ]

    def work() -> None:
        for _ in range(100):
            fonts = register_fonts(entries)
        assert len(fonts) == 50

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_checkpoint_advance_100_times_budget(tmp_path: Path) -> None:
    from vicp.core.checkpoint import CheckpointPolicy, CheckpointStore

    store = CheckpointStore(tmp_path / "checkpoints.json")

    def work() -> None:
        for take in range(100):
            store.advance("script", CheckpointPolicy.GUIDED, creative=False, data={"take": take})
        current = store.load("script")
        assert current is not None and current.data == {"take": 99}

    assert best_of(3, work) < 2.0


@pytest.mark.perf
def test_storyboard_diff_100_scenes_1000_calls_budget() -> None:
    from vicp.core.storyboard_diff import diff_storyboards

    old = [
        {
            "id": f"scene-{index:03d}",
            "title": f"Scene {index}",
            "duration_s": 3.0,
            "shot": "wide",
            "narration": f"line {index}",
        }
        for index in range(100)
    ]
    new = [dict(scene) for scene in old]
    for index in range(0, 100, 10):
        new[index]["title"] = f"Rewritten {index}"
    new = [scene for index, scene in enumerate(new) if index != 5]
    new.append({"id": "scene-extra", "title": "Extra", "duration_s": 2.0})

    def work() -> None:
        for _ in range(1000):
            diff = diff_storyboards(old, new)
        assert diff.added == ["scene-extra"]
        assert len(diff.changed) == 10 and len(diff.removed) == 1 and len(diff.unchanged) == 89

    assert best_of(3, work) < 2.0
