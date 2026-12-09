"""Performance budgets for recently added modules.

Budgets are generous upper bounds, not targets: each one leaves a wide margin over what the code
costs on a modest CPU-only machine, so it only fails when a change makes the work pathologically
slower (an accidental O(n^2) loop, a per-call re-parse, a whole-file read, ...). Every measurement
is the best of a few runs, so a noisy neighbour on a shared box cannot fail the suite.

Every API from the candidate list is present in this codebase, so nothing was dropped:
``interchange.from_fcpxml``/``to_fcpxml``, ``caption_edit.split``/``merge``,
``storyboard_diff.diff_storyboards`` (the module has no ``storyboard_diff`` function),
``plugin_manifest.discover``, ``checkpoint.stage_policy``, ``editor_state.select``/``seek``,
``frame_inspect.every_times`` and ``svg_scene.SubtreeCache.render``.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

POLICIES = ("guided", "manual_all", "auto_noncreative")


def best_of(n: int, fn: Callable[[], Any]) -> float:
    """Return the fastest of ``n`` runs of ``fn``, in seconds (same helper as tests/perf/test_budgets.py)."""
    times: list[float] = []
    for _ in range(n):
        began = time.perf_counter()
        fn()
        times.append(time.perf_counter() - began)
    return min(times)


def _timeline() -> Any:
    """A 20-layer Timeline (10 video layers with trims, 10 colour layers) for the FCPXML round-trip."""
    from vicp.schemas import Timeline

    layers: list[dict[str, object]] = []
    for index in range(10):
        layers.append(
            {
                "id": f"video-{index:02d}.mp4",
                "start_f": 30 * index,
                "end_f": 30 * index + 45,
                "z": index,
                "source": {"kind": "video", "asset": f"video-{index:02d}.mp4", "start_s": 0.5 * index},
            }
        )
    for index in range(10):
        layers.append(
            {
                "id": f"color-{index:02d}",
                "start_f": 15 * index,
                "end_f": 15 * index + 20,
                "z": 10 + index,
                "source": {"kind": "color", "color": f"#10{index:02d}18"},
            }
        )
    return Timeline.model_validate({"fps": 30, "width": 1920, "height": 1080, "duration_f": 600, "layers": layers})


def _write_plugin_tree(root: Path, count: int) -> None:
    """Write ``count`` minimal valid plugins under ``root``, each declaring one workbench, service and connector."""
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
        (folder / "main.py").write_text("def run(params):\n    return params\n", encoding="utf-8")


@pytest.mark.perf
def test_interchange_fcpxml_round_trip_50_times_budget() -> None:
    from vicp.core.interchange import from_fcpxml, to_fcpxml

    timeline = _timeline()

    def work() -> None:
        for _ in range(50):
            restored = from_fcpxml(to_fcpxml(timeline))
            assert len(restored.layers) == 20
            assert restored.duration_f == timeline.duration_f

    assert best_of(3, work) < 2.0


@pytest.mark.perf
def test_caption_edit_split_and_merge_1000_cues_100_calls_budget() -> None:
    from vicp.core.caption_edit import merge, split
    from vicp.core.subtitle_sync import Cue

    cues = [Cue(2.0 * index, 2.0 * index + 1.5, f"word {index} spoken here") for index in range(1000)]

    def work() -> None:
        for _ in range(100):
            halves = [piece for cue in cues for piece in split(cue, cue.start_s + 0.75)]
            assert len(halves) == 2000
            joined = merge(halves)
            assert len(joined) == 1000
            assert joined[0].start_s == 0.0 and joined[-1].end_s == 999 * 2.0 + 1.5

    assert best_of(3, work) < 2.0


@pytest.mark.perf
def test_storyboard_diff_200_scenes_500_calls_budget() -> None:
    from vicp.core.storyboard_diff import diff_storyboards

    old = [
        {
            "id": f"scene-{index:03d}",
            "title": f"Scene {index}",
            "duration_s": 3.0,
            "shot": "wide",
            "narration": f"line {index}",
        }
        for index in range(200)
    ]
    new = [dict(scene) for scene in old]
    for index in range(0, 200, 10):
        new[index]["title"] = f"Rewritten {index}"
    new = [scene for index, scene in enumerate(new) if index != 5]
    new.append({"id": "scene-extra", "title": "Extra", "duration_s": 2.0})

    def work() -> None:
        for _ in range(500):
            diff = diff_storyboards(old, new)
            assert len(diff.changed) == 20 and len(diff.removed) == 1 and len(diff.unchanged) == 179
        assert diff.added == ["scene-extra"]

    assert best_of(3, work) < 2.0


@pytest.mark.perf
def test_plugin_manifest_discover_50_plugins_10_calls_budget(tmp_path: Path) -> None:
    from vicp.core.plugin_manifest import discover

    _write_plugin_tree(tmp_path, 50)

    def work() -> None:
        for _ in range(10):
            manifests = discover(tmp_path)
            assert len(manifests) == 50
            assert manifests[0].name == "plugin-00" and manifests[-1].name == "plugin-49"

    assert best_of(3, work) < 2.0


@pytest.mark.perf
def test_checkpoint_stage_policy_5000_calls_budget() -> None:
    from vicp.core.checkpoint import CheckpointPolicy, stage_policy

    def work() -> None:
        for index in range(5000):
            policy = CheckpointPolicy(POLICIES[index % len(POLICIES)])
            status = stage_policy(f"stage-{index % 7}", policy, creative=index % 2 == 0)
            assert status in {"awaiting_human", "in_progress"}

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_editor_state_select_and_seek_5000_calls_budget() -> None:
    from vicp.core.editor_state import new_state, seek, select

    state = new_state(10_000)

    def work() -> None:
        current = state
        for index in range(5000):
            current = seek(current, index % 10_000)
            current = select(current, layer_ids=[f"layer-{index % 7}"], clip_ids=[f"clip-{index % 5}"])
        assert current.transport.position_f == 4999
        assert current.selection.layer_ids == ["layer-1"]

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_frame_inspect_every_times_5000_calls_budget() -> None:
    from vicp.core.frame_inspect import every_times

    def work() -> None:
        for _ in range(5000):
            times = every_times(60.0, 0.1, limit=120)
            assert len(times) == 120 and times[0] == 0.0 and times[-1] == round(119 * 0.1, 9)

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_svg_scene_subtree_cache_render_dynamic_children_1000_calls_budget() -> None:
    from vicp.core.svg_scene import SubtreeCache, group, rect, svg, text

    # The dynamic text (and so every ancestor) is never cached; the ten static rects are.
    tree = svg(1920, 1080, [group([rect(i, i, 10, 10) for i in range(10)] + [text(10, 20, "frame {frame}")])])
    cache = SubtreeCache()

    def work() -> None:
        for _ in range(1000):
            markup = cache.render(tree)
            assert "{frame}" in markup

    assert best_of(3, work) < 1.0
    stats = cache.stats()
    assert stats.cache_misses == 10  # only the static rects are ever cached
    assert stats.cache_hits >= 9990  # every render after the first hits them
