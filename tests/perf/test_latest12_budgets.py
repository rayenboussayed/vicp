"""Performance budgets for the newest modules, twelfth round.

Budgets are generous upper bounds, not targets: each one leaves a wide margin over what the code
costs on a modest CPU-only machine, so it only fails when a change makes the work pathologically
slower (an accidental O(n^2) loop, a per-call re-parse, a regex compiled inside the loop, a
whole-file read per call). Every measurement is the best of a few runs, so a noisy neighbour on a
shared box cannot fail the suite.

Coverage check before writing (grep over ``tests/perf`` for each name): all eight requested APIs
exist and none was dropped, though two live under a different name than the brief said.
``wheel_to_rgb_offset`` is in ``vicp.core.color_scopes`` (``color`` has no such function) and the
event log class is ``job_events.JobEventLog`` (there is no ``EventLog``). Already budgeted:
``plugin_runtime.call_plugin_tool`` and ``color_scopes.wheel_to_rgb_offset`` in
``test_latest10_budgets.py``, ``text_layout.layout_block`` in ``test_current_budgets.py``,
``interchange.from_fcpxml`` in ``test_current_budgets.py``/``test_final_budgets.py``/
``test_recent_budgets.py`` and ``job_events.JobEventLog.read`` in ``test_latest7_budgets.py``/
``test_latest8_budgets.py``; they are pinned again here as requested. ``agent_skills.skills_from_directory``,
``blend.apply_blend`` and ``rig_player.validate_player`` are budgeted for the first time.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest

TOOL_ENTRY = """\
def double(x):
    return {"doubled": x * 2}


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


def _fcpxml_doc(clips: int) -> str:
    """A valid FCPXML 1.10 document with ``clips`` one-second asset-clips on the sequence spine."""
    assets = "\n".join(
        f'    <asset id="a{index}" name="clip-{index}.mp4" start="0s" duration="3000/3000s" hasVideo="1" format="r1"/>'
        for index in range(clips)
    )
    spine = "\n".join(
        f'            <asset-clip ref="a{index}" offset="{3000 * index}/3000s" start="0s" '
        f'duration="3000/3000s" name="clip-{index}.mp4"/>'
        for index in range(clips)
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<fcpxml version="1.10">\n'
        "  <resources>\n"
        '    <format id="r1" name="FFVideoFormat1080p30" frameDuration="100/3000s" width="1920" height="1080"/>\n'
        f"{assets}\n"
        "  </resources>\n"
        '  <library><event name="demo"><project name="demo">\n'
        f'    <sequence format="r1" duration="{3000 * clips}/3000s" tcStart="0s" tcFormat="NDF">\n'
        "      <spine>\n"
        f"{spine}\n"
        "      </spine>\n"
        "    </sequence>\n"
        "  </project></event></library>\n"
        "</fcpxml>\n"
    )


@pytest.mark.perf
def test_agent_skills_skills_from_directory_50_files_100_calls_budget(tmp_path: Path) -> None:
    from vicp.core.agent_skills import skills_from_directory

    skills_dir = tmp_path / "plugin" / "skills"
    skills_dir.mkdir(parents=True)
    for index in range(50):
        (skills_dir / f"skill-{index:02d}.md").write_text(
            f"# Demo skill {index:02d}\n\n## Instructions\n\nRepeat the demo step {index:02d}.\n\n"
            f"## Tools\n\n- tool-{index:02d}\n\n## Success Criteria\n\n- it works\n",
            encoding="utf-8",
        )

    def work() -> None:
        for _ in range(100):
            skills = skills_from_directory(str(tmp_path / "plugin"))
            assert len(skills) == 50
            assert skills[0].provider == "plugin"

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
def test_blend_apply_blend_160x90_500_calls_budget() -> None:
    from PIL import Image

    from vicp.core.media.blend import BLEND_MODES, apply_blend
    from vicp.core.schemas import BlendMode

    modes = cast("list[BlendMode]", sorted(BLEND_MODES))
    canvas = Image.new("RGBA", (160, 90), (40, 80, 120, 255))
    layer = Image.new("RGBA", (160, 90), (200, 60, 30, 255))
    layer.putalpha(Image.linear_gradient("L").resize((160, 90)))

    def work() -> None:
        for index in range(500):
            blended = apply_blend(canvas, layer, modes[index % len(modes)], (index % 11) / 10.0)
            assert blended.size == (160, 90)
            assert blended.mode == "RGBA"

    assert best_of(3, work) < 2.0


@pytest.mark.perf
def test_rig_player_validate_player_5000_calls_budget() -> None:
    from vicp.core.action_timeline import Action, ActionTimeline
    from vicp.core.pose_library import Pose, PoseLibrary
    from vicp.core.rig_plan import RigPart, RigPlan
    from vicp.core.rig_player import validate_player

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
        poses=[Pose(name=f"pose-{index}", joints={"root": (0.5, 0.9)}) for index in range(5)],
    )
    actions = ActionTimeline(
        character_id="c1",
        actions=[Action(f"pose-{index % 5}", index * 2, index * 2 + 2) for index in range(5)],
        fps=30,
    )
    rig = RigPlan(character_id="c1", parts=parts, views=["front"])

    def work() -> None:
        for _ in range(5000):
            assert validate_player(rig, poses, actions) == []

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_interchange_from_fcpxml_20_clips_100_calls_budget() -> None:
    from vicp.core.interchange import from_fcpxml

    document = _fcpxml_doc(20)

    def work() -> None:
        for _ in range(100):
            timeline = from_fcpxml(document)
            assert len(timeline.layers) == 20
            assert timeline.duration_f == 600

    assert best_of(3, work) < 1.0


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
def test_text_layout_layout_block_1000_calls_budget() -> None:
    from vicp.core.text_layout import FontQuery, TextAlign, layout_block

    font = FontQuery("Sans", 16)
    text = "The quick brown fox jumps over the lazy dog. " * 4

    def work() -> None:
        for _ in range(1000):
            block = layout_block(text, 320, font, align=TextAlign.JUSTIFY)
        assert block.line_count > 1
        assert block.width <= 320

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_job_events_read_20_events_5000_calls_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    from vicp.core.job_events import JobEventLog, event

    # fsync is the OS durability cost of the setup appends, not the read path under test.
    monkeypatch.setattr(os, "fsync", lambda fd: None)
    log = JobEventLog(tmp_path / "events" / "job.jsonl")
    for index in range(20):
        log.append(event("job-1", "progress", progress=(index % 20) / 20.0, message=f"step {index}", at=float(index)))

    def work() -> None:
        for _ in range(5000):
            batch = log.read(limit=100)
            assert len(batch) == 20
            assert batch[0].message == "step 0" and batch[-1].message == "step 19"

    assert best_of(3, work) < 2.0
