"""Performance budgets for the newest modules, eighth round.

Budgets are generous upper bounds, not targets: each one leaves a wide margin over what the code
costs on a modest CPU-only machine, so it only fails when a change makes the work pathologically
slower (an accidental O(n^2) loop, a per-call re-parse, a regex compiled inside the loop, a
whole-file read per call). Every measurement is the best of a few runs, so a noisy neighbour on a
shared box cannot fail the suite.

Coverage check before writing (grep over ``tests/perf`` for each name): ``actions.ActionRegistry``
(``invoke``), ``agent_skills.load_order``, ``playback.ClipTransform.to_source``,
``overrides.read_store`` and ``plugin_runtime.describe_connectors`` had no perf test.
``job_events.JobEventLog.read``, ``canvas_editor.board_to_timeline`` and
``color_scopes.apply_wheels`` are already budgeted in ``test_latest7_budgets.py`` (on different
inputs) and are pinned again here at the requested volumes.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

PLUGIN_ENTRY = """\
def run(params):
    return params
"""


def best_of(n: int, fn: Callable[[], Any]) -> float:
    """Return the fastest of ``n`` runs of ``fn``, in seconds (same helper as tests/perf/test_budgets.py)."""
    times: list[float] = []
    for _ in range(n):
        began = time.perf_counter()
        fn()
        times.append(time.perf_counter() - began)
    return min(times)


@pytest.mark.perf
def test_actions_registry_invoke_2000_calls_budget() -> None:
    from vicp.core.actions import ActionDescriptor, ActionRegistry

    def echo(arguments: dict[str, Any]) -> Any:
        return arguments.get("value")

    registry = ActionRegistry()
    registry.register(
        ActionDescriptor(
            name="echo",
            summary="Return the value argument",
            input_schema={
                "type": "object",
                "properties": {
                    "value": {"type": "integer"},
                    "mode": {"type": "string", "enum": ["fast", "full"]},
                },
                "required": ["value"],
            },
            effects=frozenset({"read"}),
            handler=echo,
        )
    )

    def work() -> None:
        for index in range(2000):
            result = registry.invoke("echo", {"value": index, "mode": "fast" if index % 2 else "full"})
            assert result == index

    assert best_of(3, work) < 1.0
    with pytest.raises(ValueError):
        registry.invoke("echo", {"value": "not an integer"})
    with pytest.raises(KeyError):
        registry.invoke("missing", {})


@pytest.mark.perf
def test_job_events_read_2000_events_100_calls_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    from vicp.core.job_events import JobEventLog, event

    # fsync is the OS durability cost of the setup appends, not the read path under test.
    monkeypatch.setattr(os, "fsync", lambda fd: None)
    log = JobEventLog(tmp_path / "events" / "job.jsonl")
    for index in range(2000):
        log.append(event("job-1", "progress", progress=(index % 100) / 100.0, message=f"step {index}", at=float(index)))

    def work() -> None:
        for _ in range(100):
            batch = log.read(limit=2000)
            assert len(batch) == 2000
            assert batch[0].kind == "progress" and batch[0].message == "step 0"
            assert batch[-1].message == "step 1999"

    assert best_of(3, work) < 2.0


@pytest.mark.perf
def test_canvas_editor_board_to_timeline_100_calls_budget() -> None:
    from vicp.server.web.canvas_editor import board_to_timeline

    kinds = ("note", "text", "image", "clip", "voice", "number", "data")
    nodes = [
        {
            "id": f"node-{index}",
            "kind": kinds[index % len(kinds)],
            "x": (index * 37) % 1920,
            "y": (index * 53) % 1080,
            "text": f"node {index}",
            "start": index * 30,
            "end": index * 30 + 30,
            "asset": f"media-{index}.mp4",
        }
        for index in range(50)
    ]
    wires = [{"source": f"node-{index}", "target": f"node-{index + 1}"} for index in range(0, 49, 2)]

    def work() -> None:
        for _ in range(100):
            timeline = board_to_timeline(nodes, wires)
            assert len(timeline.layers) == 50

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_color_scopes_apply_wheels_128x128_100_calls_budget() -> None:
    import numpy as np
    from PIL import Image

    from vicp.core.color_scopes import ColorWheel, apply_wheels

    ramp = np.linspace(0, 255, 128, dtype=np.uint8)
    pixels = np.stack(
        [np.tile(ramp, (128, 1)), np.tile(ramp[:, None], (1, 128)), np.full((128, 128), 128, np.uint8)], axis=-1
    )
    image = Image.fromarray(pixels)
    lift = ColorWheel(hue=30.0, saturation=0.4, lift=0.1)
    gamma = ColorWheel(hue=140.0, saturation=0.3, lift=-0.05)
    gain = ColorWheel(hue=260.0, saturation=0.5, lift=0.08)

    def work() -> None:
        for _ in range(100):
            graded = apply_wheels(image, lift, gamma, gain)
            assert graded.size == (128, 128)
            assert graded.mode == "RGB"

    assert best_of(3, work) < 1.0
    neutral = apply_wheels(image, ColorWheel(), ColorWheel(), ColorWheel())
    assert neutral.tobytes() == image.tobytes()


@pytest.mark.perf
def test_agent_skills_load_order_2000_calls_budget() -> None:
    from vicp.core.agent_skills import load_order, register_skill

    # 20 skills, each requiring the two before it: a 20-node chain the order must resolve.
    for index in range(20):
        register_skill(
            name=f"perf-skill-{index:02d}",
            provider="perf-provider",
            description=f"demo skill {index}",
            path=f"/skills/perf/{index}.md",
            requires=[f"perf-skill-{earlier:02d}" for earlier in range(max(0, index - 2), index)],
        )

    def work() -> None:
        for _ in range(2000):
            order = load_order("perf-provider")
            assert len(order) == 20
            assert order[0] == "perf-skill-00" and order[-1] == "perf-skill-19"

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_playback_clip_transform_to_source_5000_calls_budget() -> None:
    from vicp.core.playback import ClipTransform
    from vicp.core.schemas import VideoSource

    source = VideoSource.model_validate({"asset": "clip.mp4", "speed": 2.5, "reverse": True, "volume_db": -3.0})
    view = ClipTransform.from_source(source)

    def work() -> None:
        for _ in range(5000):
            copy = view.to_source()
            assert copy is not source  # a copy safe to mutate, never the wrapped object
            assert copy.asset == "clip.mp4" and copy.speed == 2.5

    assert best_of(3, work) < 1.0
    copy = view.to_source()
    copy.speed = 1.0
    assert source.speed == 2.5


@pytest.mark.perf
def test_overrides_read_store_5000_calls_budget(tmp_path: Path) -> None:
    import json

    from vicp.core.overrides import read_store

    store = {
        f"clip-{index}": {"text": f"line {index}", "transform": {"x": index / 10.0, "y": 0.2}, "fade": 0.5}
        for index in range(10)
    }
    path = tmp_path / "overrides.json"
    path.write_text(json.dumps(store), encoding="utf-8")

    def work() -> None:
        for _ in range(5000):
            data = read_store(path)
            assert len(data) == 10
            assert data["clip-0"]["text"] == "line 0"

    assert best_of(3, work) < 2.0
    assert read_store(tmp_path / "missing.json") == {}


@pytest.mark.perf
def test_plugin_runtime_describe_connectors_2000_calls_budget(tmp_path: Path) -> None:
    import json

    from vicp.core.plugin_runtime import PluginRegistry

    for index in range(3):
        folder = tmp_path / f"plugin-{index:02d}"
        folder.mkdir()
        manifest: dict[str, object] = {
            "name": f"plugin-{index:02d}",
            "version": "1.0.0",
            "kind": "editor",
            "entry": "main.py",
            "connectors": [f"store-{index}", f"queue-{index}"],
        }
        (folder / "plugin.json").write_text(json.dumps(manifest), encoding="utf-8")
        (folder / "main.py").write_text(PLUGIN_ENTRY, encoding="utf-8")
    registry = PluginRegistry(sandboxed=False)
    assert len(registry.load(str(tmp_path))) == 3

    def work() -> None:
        for _ in range(2000):
            connectors = registry.describe_connectors()
            assert len(connectors) == 6
            assert connectors[0].name == "store-0" and connectors[0].plugin == "plugin-00"
            assert connectors[1].name == "queue-0" and connectors[1].target == ""
            assert connectors[-1].plugin == "plugin-02"

    assert best_of(3, work) < 1.0
