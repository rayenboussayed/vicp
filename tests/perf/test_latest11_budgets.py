"""Performance budgets for the newest modules, eleventh round.

Budgets are generous upper bounds, not targets: each one leaves a wide margin over what the code
costs on a modest CPU-only machine, so it only fails when a change makes the work pathologically
slower (an accidental O(n^2) loop, a per-call re-parse, a regex compiled inside the loop, a
whole-file read per call). Every measurement is the best of a few runs, so a noisy neighbour on a
shared box cannot fail the suite.

Coverage check before writing (grep over ``tests/perf`` for each name): seven of the eight
requested APIs exist. ``agent_skills.register_plugin_skills`` is not in the codebase --
``agent_skills`` exposes ``register_skill`` instead -- so it was dropped. Already budgeted:
``text_layout.overflow`` (MARKER mode) in ``test_batch_budgets.py`` and
``checkpoint.CheckpointStore.advance`` in ``test_batch_budgets.py``/``test_newest_budgets.py``,
pinned again here; ``interchange.to_fcpxml`` only as a round trip in ``test_recent_budgets.py``
and ``scene_graph.plan_scenes`` only inside ``render_scenes`` budgets, never on their own.
``blend.blend_images``, ``film_html.parse_css_keyframes`` and ``rig_player.RigPlayer.frames``
(``frame``/``render_frame`` were budgeted, ``frames`` never) are budgeted for the first time.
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
def test_blend_blend_images_320x180_500_calls_budget() -> None:
    from PIL import Image

    from vicp.core.media.blend import BLEND_MODES, blend_images

    base = Image.new("RGBA", (320, 180), (40, 80, 120, 255))
    top = Image.new("RGBA", (320, 180), (200, 60, 30, 255))
    top.putalpha(Image.linear_gradient("L").resize((320, 180)))
    modes = sorted(BLEND_MODES)

    def work() -> None:
        for index in range(500):
            blended = blend_images(base, top, mode=modes[index % len(modes)], opacity=(index % 11) / 10.0)
            assert blended.size == (320, 180)
            assert blended.mode == "RGBA"

    assert best_of(3, work) < 2.0


@pytest.mark.perf
def test_film_html_parse_css_keyframes_2000_calls_budget() -> None:
    from vicp.core.film_html import parse_css_keyframes

    css = """
    @keyframes fade-in { from { opacity: 0; } to { opacity: 1; } }
    @keyframes slide {
      0% { left: 0px; transform: translateX(0px); }
      50% { left: 20px; transform: translateX(20px); }
      100% { left: 40px; }
    }
    @keyframes spin { 0% { width: 10px; } 100% { width: 20px; opacity: 0.5; } }
    """

    def work() -> None:
        for _ in range(2000):
            parsed = parse_css_keyframes(css)
            assert sorted(parsed) == ["fade-in", "slide", "spin"]
            assert parsed["fade-in"] == [(0.0, {"opacity": "0"}), (100.0, {"opacity": "1"})]

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_rig_player_frames_100_calls_budget() -> None:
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
        actions=[Action(f"pose-{index % 5}", index * 2, index * 2 + 2) for index in range(5)],
        fps=30,
    )
    rig = RigPlan(character_id="c1", parts=parts, views=["front"])
    player = RigPlayer(rig, poses, actions, width=1080, height=1920)

    def work() -> None:
        for _ in range(100):
            frames = player.frames()
            assert len(frames) == 10
            assert [frame.index for frame in frames] == list(range(10))
            assert frames[0].poses["root"] == "pose-0"

    assert best_of(3, work) < 1.0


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
def test_interchange_to_fcpxml_12_layers_500_calls_budget() -> None:
    from vicp.core.interchange import to_fcpxml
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
            fcpxml = to_fcpxml(timeline, project_name="perf")
            assert fcpxml.startswith('<?xml version="1.0" encoding="UTF-8"?>')
            assert fcpxml.count("<asset-clip") == 12

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_scene_graph_plan_scenes_5000_calls_budget() -> None:
    from vicp.core.scene_graph import plan_scenes

    lengths = [2.0, 1.5, 3.0, 0.5, 2.5, 1.0, 4.0, 2.0]

    def work() -> None:
        for _ in range(5000):
            plan = plan_scenes(lengths, overlap_s=0.5)
        assert len(plan.scenes) == 8
        assert len(plan.crossfades) == 7
        assert abs(plan.total_s - 13.0) < 1e-9

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_checkpoint_advance_500_calls_budget(tmp_path: Path) -> None:
    from vicp.core.checkpoint import CheckpointPolicy, CheckpointStore

    store = CheckpointStore(tmp_path / "checkpoints.json")

    def work() -> None:
        for index in range(500):
            policy = CheckpointPolicy.AUTO_NONCREATIVE if index % 2 else CheckpointPolicy.GUIDED
            cp = store.advance("script", policy, creative=False, data={"take": index})
            assert cp.stage == "script"
        current = store.load("script")
        assert current is not None and current.data == {"take": 499}

    assert best_of(3, work) < 2.0
