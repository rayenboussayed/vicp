"""Performance budgets for the newest modules, tenth round.

Budgets are generous upper bounds, not targets: each one leaves a wide margin over what the code
costs on a modest CPU-only machine, so it only fails when a change makes the work pathologically
slower (an accidental O(n^2) loop, a per-call re-parse, a regex compiled inside the loop, a
whole-file read per call). Every measurement is the best of a few runs, so a noisy neighbour on a
shared box cannot fail the suite.

Coverage check before writing (grep over ``tests/perf`` for each name): all eight APIs exist and
none was dropped. ``actions.ActionRegistry.invoke`` is already budgeted in
``test_latest8_budgets.py`` at the same 2000 calls and is pinned again here. ``plugin_runtime``
is covered for ``load``/``registry_state``/``service_status``/``summary``/``describe_services``/
``describe_connectors``/``loaded`` but never for ``call_plugin_tool``; ``color_scopes`` for
``apply_wheels`` but never ``wheel_to_rgb_offset``; ``checkpoint`` for ``stage_policy`` and
``CheckpointStore.advance`` but never ``can_complete``; ``job_events`` for ``append``/``read``
but never ``latest``. ``chroma_key`` is budgeted for ``plan``/``ffmpeg_filter`` only,
``rig_player`` for ``RigPlayer.frame`` only, and ``interchange`` for ``from_edl``/
``from_fcpxml``/``to_fcpxml``/``timecode``/endpoints but never ``to_edl``.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

TOOL_ENTRY = """\
def double(x):
    return {"doubled": x * 2}


def tool_ping():
    return {"pong": True}


TOOLS = {"double": double}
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


@pytest.mark.perf
def test_plugin_runtime_call_plugin_tool_2000_calls_budget(tmp_path: Path) -> None:
    from vicp.core.plugin_runtime import PluginRegistry, call_plugin_tool

    folder = tmp_path / "plugin-00"
    folder.mkdir()
    manifest: dict[str, object] = {
        "name": "plugin-00",
        "version": "1.0.0",
        "kind": "editor",
        "entry": "main.py",
        "workbenches": ["workbench-00"],
        "services": [{"name": "service-00", "kind": "speech"}],
        "connectors": ["connector-00"],
    }
    (folder / "plugin.json").write_text(json.dumps(manifest), encoding="utf-8")
    (folder / "main.py").write_text(TOOL_ENTRY, encoding="utf-8")
    registry = PluginRegistry(sandboxed=False)
    assert len(registry.load(str(tmp_path))) == 1

    def work() -> None:
        for index in range(2000):
            result = call_plugin_tool(registry, "double", {"x": index})
            assert result == {"doubled": index * 2}

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_chroma_key_apply_key_160x90_200_calls_budget() -> None:
    from PIL import Image

    from vicp.core.chroma_key import apply_key, plan

    key = plan(color=(0, 255, 0), similarity=0.1, blend=0.1, despill=0.5)
    image = Image.new("RGB", (160, 90), (0, 200, 0))
    for x in range(160):
        for y in range(0, 90, 9):
            image.putpixel((x, y), (200, 40, 30))

    def work() -> None:
        for _ in range(200):
            keyed = apply_key(image, key)
            assert keyed.size == (160, 90)
            assert keyed.mode == "RGBA"

    assert best_of(3, work) < 2.0


@pytest.mark.perf
def test_rig_player_render_frame_200_calls_budget() -> None:
    from vicp.core.action_timeline import Action, ActionTimeline
    from vicp.core.pose_library import Pose, PoseLibrary
    from vicp.core.rig_plan import RigPart, RigPlan
    from vicp.core.rig_player import RigPlayer

    parts = [
        RigPart(name="root", pivot=(0.5, 0.9)),
        RigPart(name="torso", pivot=(0.5, 0.6), parent="root"),
        RigPart(name="head", pivot=(0.5, 0.35), parent="torso"),
        RigPart(name="arm_l", pivot=(0.35, 0.55), parent="torso"),
        RigPart(name="arm_r", pivot=(0.65, 0.55), parent="torso"),
        RigPart(name="leg_l", pivot=(0.4, 0.95), parent="root"),
        RigPart(name="leg_r", pivot=(0.6, 0.95), parent="root"),
    ]
    poses = PoseLibrary(
        character_id="c1",
        poses=[
            Pose(
                name=f"pose-{index}",
                joints={part.name: (part.pivot[0] + 0.01 * index, part.pivot[1] - 0.01 * index) for part in parts},
            )
            for index in range(5)
        ],
    )
    actions = ActionTimeline(
        character_id="c1",
        actions=[Action(f"pose-{index % 5}", index * 10, index * 10 + 10) for index in range(50)],
        fps=30,
    )
    rig = RigPlan(character_id="c1", parts=parts, views=["front"])
    player = RigPlayer(rig, poses, actions, width=1080, height=1920)

    def work() -> None:
        for call in range(200):
            index = (call * 7) % 500
            markup = player.render_frame(index)
            assert markup.startswith("<svg")
            assert f"pose-{index // 10 % 5}" in markup
            assert markup.count("data-part=") == 7

    assert best_of(3, work) < 2.0


@pytest.mark.perf
def test_color_scopes_wheel_to_rgb_offset_5000_calls_budget() -> None:
    from vicp.core.color_scopes import ColorWheel, wheel_to_rgb_offset

    wheels = [
        ColorWheel(hue=float(index % 361), saturation=(index % 101) / 100.0, lift=(index % 21 - 10) / 10.0)
        for index in range(37)
    ]

    def work() -> None:
        for index in range(5000):
            wheel = wheels[index % len(wheels)]
            offset = wheel_to_rgb_offset(wheel)
            assert len(offset) == 3
            # The tint sums to zero, so only the lift moves the total.
            assert abs(sum(offset) - 3 * wheel.lift) < 1e-9

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_interchange_to_edl_12_layers_500_calls_budget() -> None:
    from vicp.core.interchange import to_edl
    from vicp.core.schemas import ImageSource, Layer, TextSource, Timeline, VideoSource

    sources = [
        source
        for index in range(3)
        for source in (
            VideoSource(asset=f"clip-{index}.mp4", start_s=index * 0.5),
            ImageSource(asset=f"still-{index}.png"),
            TextSource(text=f"caption line {index}"),
        )
    ]
    timeline = Timeline(
        fps=30,
        width=320,
        height=180,
        duration_f=360,
        layers=[
            Layer(
                id=f"layer-{index:02d}",
                start_f=index * 10,
                end_f=index * 10 + 60,
                z=index % 3,
                source=sources[index % 3],
            )
            for index in range(12)
        ],
    )

    def work() -> None:
        for _ in range(500):
            edl = to_edl(timeline, title="perf", reel="AX")
            assert edl.startswith("TITLE: perf\nFCM: NON-DROP FRAME\n")
            assert edl.count("* FROM CLIP NAME:") == 12

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_checkpoint_can_complete_5000_calls_budget() -> None:
    from vicp.core.checkpoint import Checkpoint, can_complete

    checkpoints = [Checkpoint(stage=f"stage-{index % 7}", approved=index % 3 == 0) for index in range(12)]

    def work() -> None:
        for index in range(5000):
            cp = checkpoints[index % len(checkpoints)]
            human_gate = index % 2 == 0
            done = can_complete(cp, human_gate=human_gate)
            assert done is (not (human_gate and not cp.approved))

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_job_events_latest_5000_calls_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    from vicp.core.job_events import JobEventLog, event

    # fsync is the OS durability cost of the setup appends, not the read path under test.
    monkeypatch.setattr(os, "fsync", lambda fd: None)
    log = JobEventLog(tmp_path / "events" / "job.jsonl")
    for index in range(24):
        log.append(
            event(
                f"job-{index % 3}",
                "progress",
                progress=(index % 100) / 100.0,
                message=f"step {index}",
                at=float(index),
            )
        )

    def work() -> None:
        for _ in range(5000):
            newest = log.latest("job-1")
            assert newest is not None
            assert newest.job_id == "job-1"
            assert newest.at == 22.0

    assert best_of(3, work) < 2.0
