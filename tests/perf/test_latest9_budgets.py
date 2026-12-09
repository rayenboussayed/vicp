"""Performance budgets for the newest modules, ninth round.

Budgets are generous upper bounds, not targets: each one leaves a wide margin over what the code
costs on a modest CPU-only machine, so it only fails when a change makes the work pathologically
slower (an accidental O(n^2) loop, a per-call re-parse, a regex compiled inside the loop, a
whole-file read per call). Every measurement is the best of a few runs, so a noisy neighbour on a
shared box cannot fail the suite.

Coverage check before writing (grep over ``tests/perf`` for each name): ``rig_player.RigPlayer.frame``,
``text_layout.break_lines`` and ``library_view.scan_library`` had no perf test of their own
(``text_layout`` is covered for ``overflow``/``layout_block``/``measure``, never for line breaking).
``interchange.from_edl`` is budgeted in ``test_batch_budgets.py`` (50 events) and
``test_current_budgets.py`` (2 events); ``scene_graph.render_scenes`` in ``test_current_budgets.py``
and ``test_newest_budgets.py``; ``metadata.build_metadata`` in ``test_latest5_budgets.py``,
``test_latest6_budgets.py`` and ``test_deep_budgets.py``; ``checkpoint.stage_policy`` in
``test_recent_budgets.py`` and ``test_newest_budgets.py``. Those four are pinned again here at the
requested volumes.

One API from the candidate list was dropped because it is absent from the codebase:
``chroma_key.apply_key`` -- ``vicp.core.chroma_key`` exposes ``plan``, ``ffmpeg_filter``, ``validate``
and ``to_dict`` instead (``plan`` and ``ffmpeg_filter`` are already budgeted in
``test_phase3_budgets.py``).
"""

from __future__ import annotations

import json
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


def _real_font_path() -> str | None:
    """A real TrueType face from the system font index, or ``None`` when none is installed."""
    from vicp.core.fonts import font_index

    index = font_index()
    for name in ("dejavusans.ttf", "liberationsans-regular.ttf", "notosans-regular.ttf"):
        if name in index:
            return str(index[name])
    return next((str(path) for path in sorted(index.values()) if path.suffix.lower() == ".ttf"), None)


@pytest.mark.perf
def test_rig_player_frame_50_actions_100_calls_budget() -> None:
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
        for call in range(100):
            index = (call * 7) % 500
            frame = player.frame(index)
            assert frame.index == index
            assert frame.poses["head"] == f"pose-{index // 10 % 5}"
            assert frame.poses["leg_r"] == frame.poses["head"]

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_text_layout_break_lines_real_font_1000_calls_budget() -> None:
    from vicp.core.text_layout import FontQuery, break_lines

    path = _real_font_path()
    if path is None:
        pytest.skip("no system font installed")
    font = FontQuery(family="Sans", size=20, path=path)
    text = "A deterministic renderer treats every frame as a pure function of time, so previews and exports agree. " * 3

    def work() -> None:
        for _ in range(1000):
            lines = break_lines(text, 320, font)
            assert len(lines) > 1
            assert all(line.strip() == line and line for line in lines)

    assert best_of(3, work) < 2.0


@pytest.mark.perf
def test_interchange_from_edl_20_events_500_calls_budget() -> None:
    from vicp.core.interchange import from_edl

    edl = _edl(20)

    def work() -> None:
        for _ in range(500):
            timeline = from_edl(edl)
            assert len(timeline.layers) == 20
            assert timeline.duration_f == 20 * 30

    assert best_of(3, work) < 2.0


@pytest.mark.perf
def test_scene_graph_render_scenes_fake_compositor_100_runs_budget() -> None:
    from PIL import Image

    from vicp.core.scene_graph import plan_scenes, render_scenes
    from vicp.core.schemas import Timeline

    class FakeCompositor:
        """Duck-typed compositor: a real timeline and solid-colour 8x8 frames."""

        def __init__(self, tl: Timeline, colors: list[str]) -> None:
            self.tl = tl
            self.colors = colors

        def frame(self, f: int) -> Image.Image:
            return Image.new("RGB", (8, 8), self.colors[f % len(self.colors)])

    tl = Timeline(fps=10, duration_f=20)
    plan = plan_scenes([1.0, 1.0, 1.0], overlap_s=0.5)  # 20 frames, 10 of them cross-faded
    colors = ["#ff0000"] * 10 + ["#0000ff"] * 10

    def work() -> None:
        for _ in range(100):
            frames = render_scenes(FakeCompositor(tl, colors), plan)
        assert len(frames) == 20

    assert best_of(3, work) < 2.0


@pytest.mark.perf
def test_library_view_scan_library_50_projects_100_calls_budget(tmp_path: Path) -> None:
    from vicp.core.library_view import scan_library

    for index in range(50):
        folder = tmp_path / f"production-{index:02d}"
        folder.mkdir()
        marker = {
            "project": f"production-{index:02d}",
            "status": "rendered",
            "updated_at": 1_700_000_000.0 + index,
            "size_bytes": 1024 * index,
        }
        (folder / "project.json").write_text(json.dumps(marker), encoding="utf-8")

    def work() -> None:
        for _ in range(100):
            entries = scan_library(str(tmp_path))
            assert len(entries) == 50
            assert entries[0].project == "production-00"
            assert entries[-1].status == "rendered"

    assert best_of(3, work) < 2.0


@pytest.mark.perf
def test_publisher_metadata_build_metadata_2000_calls_budget() -> None:
    from vicp.core.metadata import build_metadata

    topic = "How a tiny rendering engine keeps every frame deterministic"
    summary = (
        "A deterministic renderer treats each frame as a pure function of time. "
        "It caches fonts, measures text once and reuses the same timeline math for previews and exports."
    )

    def work() -> None:
        for _ in range(2000):
            meta = build_metadata(topic, summary, platform="youtube", max_tags=6)
            assert meta.title.startswith("How a tiny rendering engine")
            assert meta.description.startswith("A deterministic renderer")
            assert meta.hashtags == ["#youtube", "#video"]
            assert 0 < len(meta.tags) <= 6

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_checkpoint_stage_policy_5000_calls_budget() -> None:
    from vicp.core.checkpoint import CheckpointPolicy, stage_policy

    policies = list(CheckpointPolicy)

    def work() -> None:
        for index in range(5000):
            policy = policies[index % len(policies)]
            status = stage_policy(f"stage-{index % 7}", policy, creative=index % 2 == 0)
            assert status in {"awaiting_human", "in_progress"}

    assert best_of(3, work) < 1.0
