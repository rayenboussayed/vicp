"""Unit tests for the SVG rig player (OpenMontage #83) and its compose integration."""

from __future__ import annotations

import math
from pathlib import Path

from vicp.core.action_timeline import Action, ActionTimeline
from vicp.core.pose_library import Pose, PoseLibrary
from vicp.core.rig_plan import RigPart, RigPlan
from vicp.core.rig_player import RigFrame, RigPlayer, validate_player
from vicp.core.svg_scene import SvgNode

_W, _H = 1000, 1000


def _rig() -> RigPlan:
    return RigPlan(
        character_id="c1",
        parts=[
            RigPart(name="root", pivot=(0.5, 0.9)),
            RigPart(name="torso", pivot=(0.5, 0.6), parent="root"),
            RigPart(name="head", pivot=(0.5, 0.35), parent="torso"),
            RigPart(name="arm_r", pivot=(0.65, 0.55), parent="torso"),
        ],
        views=["front"],
    )


def _poses() -> PoseLibrary:
    return PoseLibrary(
        character_id="c1",
        poses=[
            Pose(
                name="idle",
                joints={"root": (0.5, 0.9), "torso": (0.5, 0.6), "head": (0.5, 0.35), "arm_r": (0.65, 0.55)},
            ),
            Pose(
                name="wave",
                joints={"root": (0.5, 0.9), "torso": (0.5, 0.6), "head": (0.5, 0.32), "arm_r": (0.73, 0.5)},
            ),
            Pose(
                name="mix",
                joints={"root": (0.5, 0.9), "torso": (0.55, 0.65), "head": (0.5, 0.35), "arm_r": (0.7, 0.5)},
            ),
        ],
    )


def _timeline() -> ActionTimeline:
    return ActionTimeline(character_id="c1", actions=[Action("idle", 0, 10), Action("wave", 10, 20)], fps=10)


def _player(timeline: ActionTimeline | None = None) -> RigPlayer:
    return RigPlayer(_rig(), _poses(), timeline or _timeline(), width=_W, height=_H)


def _groups(node: SvgNode) -> dict[str, SvgNode]:
    """Transformed part groups of a frame, keyed by their ``data-part``."""
    found: dict[str, SvgNode] = {}
    if "data-part" in node.attrs:
        found[node.attrs["data-part"]] = node
    for child in node.children:
        found.update(_groups(child))
    return found


def test_frame_resolves_the_action_active_at_the_index() -> None:
    player = _player()
    assert player.frame(0).poses["head"] == "idle"
    assert player.frame(9).poses["head"] == "idle"
    assert player.frame(10).poses["head"] == "wave"
    assert player.frame(19).poses["head"] == "wave"
    # Past the timeline: the rig is drawn at rest with no pose.
    rest = player.frame(20)
    assert rest.poses == {}
    assert set(_groups(rest.svg)) == {"root", "torso", "head", "arm_r"}


def test_frame_search_handles_gaps_and_out_of_range_indexes() -> None:
    timeline = ActionTimeline(character_id="c1", actions=[Action("idle", 0, 5), Action("wave", 10, 15)], fps=10)
    player = _player(timeline)
    assert player.frame(4).poses["head"] == "idle"
    assert player.frame(7).poses == {}  # in the gap
    assert player.frame(14).poses["head"] == "wave"
    assert player.frame(-3).poses == {}  # before the first action
    assert player.frame("garbage").index == 0  # type: ignore[arg-type]
    assert player.frame(None).index == 0  # type: ignore[arg-type]
    # Malformed action spans are ignored by playback but keep the valid ones.
    broken = ActionTimeline(
        "c1",
        [
            Action("idle", "x", 5),  # type: ignore[arg-type]
            Action("wave", 0, None),  # type: ignore[arg-type]
            Action("mix", 3, 3),  # non-positive span
            Action("wave", 0, 5),
        ],
        fps=10,
    )
    assert _player(broken).frame(2).poses["head"] == "wave"
    assert [frame.index for frame in _player(broken).frames()] == list(range(5))


def test_pose_lookup_moves_the_joint_from_its_pivot() -> None:
    frame = _player().frame(10)
    groups = _groups(frame.svg)
    # head pivot (0.5, 0.35), wave joint (0.5, 0.32) -> (500, 320) on a 1000x1000 canvas.
    assert groups["head"].attrs["transform"].startswith("translate(500.000 320.000)")
    assert groups["head"].attrs["data-pose"] == "wave"
    assert float(groups["head"].attrs["transform"].rsplit("scale(", 1)[1].rstrip(")")) > 1.0


def test_parent_transform_is_composed_recursively() -> None:
    groups = _groups(_player().frame(10).svg)
    # mix: torso offset (0.05, 0.05), arm_r own offset (0.05, -0.05) on top of its pivot (0.65, 0.55).
    mix_player = RigPlayer(_rig(), _poses(), ActionTimeline("c1", [Action("mix", 0, 5)], fps=10), width=_W, height=_H)
    mix_groups = _groups(mix_player.frame(0).svg)
    assert mix_groups["arm_r"].attrs["transform"].startswith("translate(750.000 550.000)")
    own_scale = 1.0 + math.hypot(0.05, 0.05)
    assert f"scale({own_scale * own_scale:.3f})" in mix_groups["arm_r"].attrs["transform"]
    # In the wave pose only the arm moves, so the parent chain leaves it at its own pivot + offset.
    assert groups["arm_r"].attrs["transform"].startswith("translate(730.000 500.000)")


def test_parent_cycle_is_cut_not_followed_forever() -> None:
    rig = RigPlan(
        character_id="c1",
        parts=[RigPart(name="a", pivot=(0.4, 0.4), parent="b"), RigPart(name="b", pivot=(0.6, 0.6), parent="a")],
        views=["front"],
    )
    poses = PoseLibrary("c1", [Pose(name="idle", joints={"a": (0.5, 0.5), "b": (0.7, 0.7)})])
    player = RigPlayer(rig, poses, ActionTimeline("c1", [Action("idle", 0, 2)], fps=10), width=100, height=100)
    assert set(_groups(player.frame(0).svg)) == {"a", "b"}
    self_parent = RigPlan("c1", [RigPart(name="c", pivot=(0.5, 0.5), parent="c")], ["front"])
    player = RigPlayer(self_parent, poses, ActionTimeline("c1", [Action("idle", 0, 2)], fps=10))
    assert set(_groups(player.frame(0).svg)) == {"c"}
    # A parent that does not exist ends the walk instead of raising.
    dangling = RigPlan("c1", [RigPart(name="arm", pivot=(0.5, 0.5), parent="ghost")], ["front"])
    player = RigPlayer(dangling, poses, ActionTimeline("c1", [Action("idle", 0, 2)], fps=10))
    assert set(_groups(player.frame(0).svg)) == {"arm"}


def test_missing_pose_is_skipped() -> None:
    timeline = ActionTimeline("c1", [Action("ghost", 0, 5)], fps=10)
    frame = _player(timeline).frame(0)
    assert frame.poses == {}
    assert _groups(frame.svg) == {}
    assert "data-part" not in _player(timeline).render_frame(0)


def test_malformed_pose_data_is_skipped_not_raised() -> None:
    malformed = Pose(
        name="wave",
        joints={
            "head": ("x", 0.2),
            "arm_r": (float("nan"), 0.5),
            "torso": (0.5,),
            "root": (None, 0.5),
            "leg": ("0.5", None),
        },
    )
    library = PoseLibrary("c1", [malformed])
    frame = RigPlayer(_rig(), library, ActionTimeline("c1", [Action("wave", 0, 3)], fps=10), width=_W, height=_H).frame(
        0
    )
    groups = _groups(frame.svg)
    assert set(groups) == {"root", "torso", "head", "arm_r"}  # every part still drawn, at rest
    assert groups["head"].attrs["transform"].startswith("translate(500.000 350.000)")
    assert groups["arm_r"].attrs["transform"].startswith("translate(650.000 550.000)")
    # joints that are not a mapping at all are treated as an empty pose, never raised.
    broken = Pose(name="wave", joints=None)  # type: ignore[arg-type]
    broken_player = RigPlayer(_rig(), PoseLibrary("c1", [broken]), ActionTimeline("c1", [Action("wave", 0, 3)]))
    assert set(_groups(broken_player.frame(0).svg)) == {"root", "torso", "head", "arm_r"}


def test_validate_player_reports_missing_pose_unknown_parent_and_empty_actions() -> None:
    rig = RigPlan(
        character_id="c1",
        parts=[RigPart(name="root", pivot=(0.5, 0.5)), RigPart(name="arm", pivot=(0.6, 0.5), parent="ghost")],
        views=["front"],
    )
    poses = PoseLibrary("c1", [Pose(name="idle", joints={"root": (0.5, 0.5)})])
    errors = validate_player(rig, poses, ActionTimeline("c1", [Action("wave", 0, 5)], fps=10))
    assert any("missing pose 'wave'" in error for error in errors)
    assert any("unknown parent 'ghost'" in error for error in errors)
    assert "action timeline has no actions" in validate_player(rig, poses, ActionTimeline("c1", [], fps=10))
    empty_pose = validate_player(rig, poses, ActionTimeline("c1", [Action("", 0, 5)], fps=10))
    assert any("empty pose name" in error for error in empty_pose)
    assert validate_player(_rig(), _poses(), _timeline()) == []
    assert _player().validate() == []


def test_render_frame_contains_every_part() -> None:
    markup = _player().render_frame(10)
    assert markup.startswith("<svg")
    assert 'width="1000"' in markup and 'height="1000"' in markup
    for name in ("root", "torso", "head", "arm_r"):
        assert f'data-part="{name}"' in markup
    assert 'data-pose="wave"' in markup
    assert "<circle" in markup and "<rect" in markup


def test_frames_covers_the_timeline_duration() -> None:
    frames = _player().frames()
    assert [frame.index for frame in frames] == list(range(20))
    assert all(isinstance(frame, RigFrame) for frame in frames)
    assert RigPlayer(_rig(), _poses(), ActionTimeline("c1", [], fps=10)).frames() == []


def test_compose_handler_writes_rig_frames_when_out_dir_is_given(tmp_path: Path) -> None:
    from vicp.core.pipelines.checkpoint import Checkpoint
    from vicp.core.pipelines.handlers import (
        character_animation_assets_handler,
        character_animation_compose_handler,
        character_animation_design_handler,
        character_animation_rig_handler,
        character_animation_scene_handler,
    )

    cp = Checkpoint(stage="compose", data={"fps": 10, "width": 320, "height": 180, "out_dir": str(tmp_path)})
    character_animation_design_handler(cp)
    character_animation_rig_handler(cp)
    character_animation_scene_handler(cp)
    character_animation_assets_handler(cp)
    res = character_animation_compose_handler(cp)
    assert res.ok, res.message
    rig_frames = cp.data["compose"]["rig_frames"]
    assert rig_frames["count"] > 0
    assert rig_frames["count"] == rig_frames["total_frames"]
    assert rig_frames["capped"] is False and rig_frames["errors"] == []
    files = [Path(name) for name in rig_frames["files"]]
    assert all(path.is_file() and path.parent == tmp_path / "rig_frames" for path in files)
    assert "data-part" in files[0].read_text(encoding="utf-8")


def test_compose_handler_dry_run_keeps_no_rig_frames() -> None:
    from vicp.core.pipelines.checkpoint import Checkpoint
    from vicp.core.pipelines.handlers import (
        character_animation_compose_handler,
        character_animation_design_handler,
        character_animation_rig_handler,
        character_animation_scene_handler,
    )

    cp = Checkpoint(stage="compose", data={"fps": 10})
    character_animation_design_handler(cp)
    character_animation_rig_handler(cp)
    character_animation_scene_handler(cp)
    res = character_animation_compose_handler(cp)
    assert res.ok and "no media rendered" in res.message
    assert "rig_frames" not in cp.data["compose"]


def test_rig_frame_export_is_capped_and_reports_unwritable_dirs(tmp_path: Path) -> None:
    from vicp.core.pipelines.checkpoint import Checkpoint
    from vicp.core.pipelines.handlers import _MAX_RIG_FRAME_SVGS, _write_rig_frames
    from vicp.core.pose_library import to_dict as poses_to_dict
    from vicp.core.rig_plan import to_dict as rig_to_dict

    cp = Checkpoint(
        stage="compose",
        data={
            "fps": 10,
            "rig_plan": rig_to_dict(_rig()),
            "poses": poses_to_dict(_poses()),
            "actions": {"character_id": "c1", "fps": 10, "actions": [{"pose": "idle", "start_f": 0, "end_f": 200}]},
        },
    )
    section = _write_rig_frames(cp, tmp_path, 10)
    assert section["total_frames"] == 200 and section["capped"] is True
    assert section["count"] == _MAX_RIG_FRAME_SVGS and section["errors"] == []
    blocker = tmp_path / "blocked"
    blocker.write_text("not a directory", encoding="utf-8")
    failed = _write_rig_frames(cp, blocker, 10)
    assert failed["count"] == 0 and failed["errors"]
    no_rig = _write_rig_frames(Checkpoint(stage="compose"), tmp_path, 10)
    assert no_rig["errors"] == ["no rig artifacts to play"]
    bad_poses = Checkpoint(stage="compose", data={"rig_plan": rig_to_dict(_rig()), "poses": {"poses": ["garbage"]}})
    assert _write_rig_frames(bad_poses, tmp_path, 10)["errors"] == ["no rig artifacts to play"]


def test_rig_frame_export_survives_a_failed_write(tmp_path: Path, monkeypatch) -> None:
    from vicp.core.pipelines.checkpoint import Checkpoint
    from vicp.core.pipelines.handlers import _write_rig_frames
    from vicp.core.pose_library import to_dict as poses_to_dict
    from vicp.core.rig_plan import to_dict as rig_to_dict

    cp = Checkpoint(
        stage="compose",
        data={
            "fps": 10,
            "rig_plan": rig_to_dict(_rig()),
            "poses": poses_to_dict(_poses()),
            "actions": {"character_id": "c1", "fps": 10, "actions": [{"pose": "idle", "start_f": 0, "end_f": 5}]},
        },
    )
    original = Path.write_text

    def failing(self: Path, data: str, encoding: str | None = None) -> int:
        if self.suffix == ".svg":
            raise OSError("disk full")
        return original(self, data, encoding=encoding)

    monkeypatch.setattr(Path, "write_text", failing)
    section = _write_rig_frames(cp, tmp_path, 10)
    assert section["count"] == 0
    assert section["total_frames"] == 5
    assert section["errors"] and "disk full" in section["errors"][0]
