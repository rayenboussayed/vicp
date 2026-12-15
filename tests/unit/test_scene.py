"""Manim-style scene sequencing: ordered plays, waits, sections and pose carry-over."""

from __future__ import annotations

import pytest

from vicp.core.mobject import frame_at
from vicp.core.scene import Scene
from vicp.core.schemas import MobjectAnimation, TextSource, Transform


def _scene() -> Scene:
    return Scene(fps=30, width=320, height=180).add("title", TextSource(text="Hi"))


def test_play_advances_cursor_sequentially() -> None:
    scene = _scene().play(("title", MobjectAnimation(kind="fade_in"), 10))
    scene.play(("title", MobjectAnimation(kind="fade_out"), 15))
    timeline = scene.build()
    assert timeline.duration_f == 25
    first, second = timeline.layers
    assert (first.start_f, first.end_f) == (0, 10)
    assert (second.start_f, second.end_f) == (10, 25)
    assert first.animation is not None and first.animation.end_f == 10


def test_wait_persists_the_last_pose() -> None:
    scene = _scene().play(("title", MobjectAnimation(kind="fade_in"), 10)).wait(5)
    scene.play(("title", MobjectAnimation(kind="fade_out"), 10))
    timeline = scene.build()
    first = timeline.layers[0]
    assert first.end_f == 15  # held through the wait...
    assert timeline.layers[1].start_f == 15
    # ...and after its animation window the pose is the final one.
    assert first.animation is not None
    assert frame_at(first.animation, 1.0).opacity == 1.0


def test_pose_carries_between_plays() -> None:
    scene = _scene().play(("title", MobjectAnimation(kind="shift", path=[(0.0, 0.0), (0.1, 0.0)]), 10))
    scene.play(("title", MobjectAnimation(kind="fade_in"), 10))
    timeline = scene.build()
    assert timeline.layers[0].transform.x == pytest.approx(0.5)
    assert timeline.layers[1].transform.x == pytest.approx(0.6)


def test_parallel_play_and_run_time() -> None:
    scene = _scene().add("sub", TextSource(text="sub"))
    scene.play(
        ("title", MobjectAnimation(kind="fade_in"), 10),
        ("sub", MobjectAnimation(kind="write"), 20),
        run_time=24,
    )
    timeline = scene.build()
    assert timeline.duration_f == 24
    # Both windows start together and persist to the end of the scene.
    assert [(layer.start_f, layer.end_f) for layer in timeline.layers] == [(0, 24), (0, 24)]


def test_sections_record_cursor() -> None:
    scene = _scene()
    scene.next_section("intro")
    scene.play(("title", MobjectAnimation(kind="fade_in"), 10))
    scene.next_section("outro")
    assert scene.sections == [("intro", 0), ("outro", 10)]
    # The markers survive into the compiled timeline.
    assert [(section.name, section.start_f) for section in scene.build().sections] == [("intro", 0), ("outro", 10)]


def test_validation_errors() -> None:
    scene = _scene()
    with pytest.raises(ValueError, match="at least one step"):
        scene.play()
    with pytest.raises(ValueError, match="unknown track"):
        scene.play(("nope", MobjectAnimation(kind="fade_in"), 5))
    with pytest.raises(ValueError, match="positive"):
        scene.play(("title", MobjectAnimation(kind="fade_in"), 0))
    with pytest.raises(ValueError, match="already added"):
        scene.add("title", TextSource(text="again"))
    with pytest.raises(ValueError, match="positive"):
        scene.wait(0)
    with pytest.raises(ValueError, match="empty"):
        Scene().build()


def test_parallel_animations_on_one_track_compose() -> None:
    scene = _scene().play(
        ("title", MobjectAnimation(kind="shift", path=[(0.0, 0.0), (0.1, 0.0)]), 10),
        ("title", MobjectAnimation(kind="fade_in"), 10),
    )
    scene.play(("title", MobjectAnimation(kind="fade_in"), 5))
    timeline = scene.build()
    merged = timeline.layers[0]
    assert len(timeline.layers) == 2  # one layer per track per play
    animation = merged.animation
    assert animation is not None and len(animation.group) == 2
    final = frame_at(animation, 1.0)
    assert final.dx == pytest.approx(0.1) and final.opacity == pytest.approx(1.0)
    # The composed final pose is the base of the next play.
    assert timeline.layers[1].transform.x == pytest.approx(0.6)


def test_remove_and_readd_keeps_segments_apart() -> None:
    scene = _scene().play(("title", MobjectAnimation(kind="fade_in"), 10))
    scene.remove("title")
    scene.wait(5)
    scene.add("title", TextSource(text="Back"))
    scene.play(("title", MobjectAnimation(kind="fade_out"), 10))
    timeline = scene.build()
    first, second = timeline.layers
    assert first.end_f == 10  # ended at removal, never extended through the gap
    assert second.start_f == 15 and second.end_f == 25


def test_removed_track_keeps_its_last_end() -> None:
    scene = _scene().play(("title", MobjectAnimation(kind="fade_in"), 10)).wait(5).remove("title")
    timeline = scene.build()
    assert timeline.layers[0].end_f == 15  # the removal point, not the end of the scene


def test_remove_validates_and_blocks_play() -> None:
    scene = _scene()
    with pytest.raises(ValueError, match="unknown track"):
        scene.remove("nope")
    with pytest.raises(ValueError, match="already added"):
        scene.add("title", TextSource(text="again"))
    # A track removed before any play has no layers, only the removed flag.
    unused = _scene().remove("title")
    with pytest.raises(ValueError, match="was removed"):
        unused.play(("title", MobjectAnimation(kind="fade_in"), 5))
    scene.play(("title", MobjectAnimation(kind="fade_in"), 10)).remove("title")
    with pytest.raises(ValueError, match="already removed"):
        scene.remove("title")
    with pytest.raises(ValueError, match="was removed"):
        scene.play(("title", MobjectAnimation(kind="fade_in"), 5))


def test_readd_can_reset_the_pose() -> None:
    scene = _scene().play(("title", MobjectAnimation(kind="shift", path=[(0.0, 0.0), (0.1, 0.0)]), 10))
    scene.remove("title")
    scene.add("title", TextSource(text="Back"), transform=Transform(x=0.9))
    scene.play(("title", MobjectAnimation(kind="fade_in"), 5))
    timeline = scene.build()
    assert timeline.layers[-1].transform.x == pytest.approx(0.9)


def test_readd_shows_immediately() -> None:
    scene = _scene().play(("title", MobjectAnimation(kind="fade_in"), 10)).remove("title")
    scene.add("title", TextSource(text="Back"))
    scene.wait(5)
    scene.play(("title", MobjectAnimation(kind="fade_out"), 10))
    timeline = scene.build()
    holds = [layer for layer in timeline.layers if layer.animation is None]
    assert holds and holds[0].start_f == 10 and holds[0].end_f == 15  # covers the gap until the play


def test_idle_stamps_every_layer_of_the_track() -> None:
    from vicp.core.schemas import Idle

    idle = Idle(type="float", amount=1.5)
    scene = (
        Scene(fps=30, width=320, height=180)
        .add("title", TextSource(text="Hi"), idle=idle)
        .play(("title", MobjectAnimation(kind="fade_in"), 10))
        .wait(5)
    )
    timeline = scene.build()
    assert timeline.layers[0].idle == idle and timeline.layers[0].end_f == 15  # held through the wait
    scene.remove("title").wait(5)
    scene.add("title", TextSource(text="Back"))  # re-add without idle keeps the stored one
    scene.play(("title", MobjectAnimation(kind="fade_out"), 10))
    timeline = scene.build()
    assert all(layer.idle == idle for layer in timeline.layers)
    scene.remove("title")
    scene.add("title", TextSource(text="Again"), idle=Idle(type="pulse"))  # explicit idle replaces it
    scene.play(("title", MobjectAnimation(kind="fade_in"), 5))
    timeline = scene.build()
    assert timeline.layers[-1].idle == Idle(type="pulse")


def test_updater_bakes_keyframes_and_clear_stops_it() -> None:
    from vicp.core.mobject import MobjectFrame

    scene = _scene()
    scene.add_updater("title", lambda f, _base: MobjectFrame(dy=0.01 * f))
    scene.play(("title", MobjectAnimation(kind="fade_in"), 10)).wait(5)
    scene.clear_updaters("title")
    scene.clear_updaters("title")  # already cleared: intervals stay closed at the first cursor
    scene.play(("title", MobjectAnimation(kind="fade_out"), 10))
    timeline = scene.build()
    first, second = timeline.layers
    assert [k.f for k in first.keyframes] == list(range(15))  # play + persisted wait, then cleared
    assert first.keyframes[0].y == pytest.approx(0.5)
    assert first.keyframes[-1].y == pytest.approx(0.5 + 0.14)
    assert second.keyframes == []
    assert scene.build().model_dump() == timeline.model_dump()  # baking is deterministic


def test_updater_spans_readd_without_bridging_the_gap() -> None:
    from vicp.core.mobject import MobjectFrame

    scene = _scene()
    scene.add_updater("title", lambda f, _base: MobjectFrame(dy=0.01 * f))
    scene.play(("title", MobjectAnimation(kind="fade_in"), 10)).remove("title").wait(5)
    scene.add("title", TextSource(text="Back"))
    scene.play(("title", MobjectAnimation(kind="fade_out"), 10))
    timeline = scene.build()
    first, second = timeline.layers
    assert [k.f for k in first.keyframes] == list(range(10))  # ends at removal; gap has no layer
    assert second.start_f == 15
    assert second.keyframes[0].f == 0 and second.keyframes[0].y == pytest.approx(0.5 + 0.15)  # absolute frame 15


def test_updater_composes_multiple_deltas() -> None:
    from vicp.core.mobject import MobjectFrame

    scene = _scene()
    scene.add_updater("title", lambda _f, _base: MobjectFrame(dy=0.1, scale=2.0))
    scene.add_updater("title", lambda _f, _base: MobjectFrame(dy=0.2, scale=3.0, rotation=15.0))
    scene.play(("title", MobjectAnimation(kind="fade_in"), 3))
    key = scene.build().layers[0].keyframes[0]
    assert key.y == pytest.approx(0.5 + 0.3) and key.scale == pytest.approx(6.0) and key.rotation == pytest.approx(15.0)


def test_updater_validation_and_unbaked_deltas() -> None:
    from vicp.core.mobject import MobjectFrame

    scene = _scene()
    with pytest.raises(ValueError, match="unknown track"):
        scene.add_updater("nope", lambda _f, _b: MobjectFrame())
    with pytest.raises(ValueError, match="unknown track"):
        scene.clear_updaters("nope")
    scene.clear_updaters("title")  # clearing with none attached is a no-op
    scene.remove("title")
    with pytest.raises(ValueError, match="was removed"):
        scene.add_updater("title", lambda _f, _b: MobjectFrame())
    scene.add("title", TextSource(text="Back"))
    scene.add_updater("title", lambda _f, _b: MobjectFrame(reveal=0.5))
    scene.play(("title", MobjectAnimation(kind="fade_in"), 5))
    with pytest.raises(ValueError, match="reveal/flash"):
        scene.build()


def test_value_tracker_is_pure_and_clamped() -> None:
    from vicp.core.scene import ValueTracker

    tracker = ValueTracker(0.0, 100.0, start_f=10, end_f=30)
    assert tracker.value_at(0) == pytest.approx(0.0)  # before the window: clamped to start
    assert tracker.value_at(20) == pytest.approx(50.0)
    assert tracker.value_at(99) == pytest.approx(100.0)  # after the window: clamped to end
    eased = ValueTracker(0.0, 100.0, start_f=0, end_f=10, ease="inQuad")
    assert eased.value_at(5) == pytest.approx(25.0)
    with pytest.raises(ValueError, match="end_f must be greater"):
        ValueTracker(0.0, 1.0, start_f=5, end_f=5)


def test_scene_tracker_shared_across_tracks() -> None:
    from vicp.core.mobject import MobjectFrame

    scene = Scene(fps=30, width=320, height=180)
    scene.add("a", TextSource(text="A")).add("b", TextSource(text="B"))
    tracker = scene.tracker("grow", 0.0, 1.0, start_f=0, end_f=10)
    with pytest.raises(ValueError, match="already exists"):
        scene.tracker("grow", 0.0, 2.0, start_f=0, end_f=10)
    scene.add_updater("a", lambda f, _base: MobjectFrame(dy=tracker.value_at(f)))
    scene.add_updater("b", lambda f, _base: MobjectFrame(dx=tracker.value_at(f)))
    scene.play(
        ("a", MobjectAnimation(kind="fade_in"), 10),
        ("b", MobjectAnimation(kind="fade_in"), 10),
    )
    layers = {layer.id.split("-")[0]: layer for layer in scene.build().layers}
    assert layers["a"].keyframes[-1].y == pytest.approx(0.5 + 0.9)  # frame 9 of the 0..10 window
    assert layers["b"].keyframes[-1].x == pytest.approx(0.5 + 0.9)


def test_value_tracker_stamps_step_and_order() -> None:
    from vicp.core.scene import ValueTracker

    tracker = ValueTracker(0.0, 100.0, start_f=0, end_f=30)
    tracker.set_value(10.0, frame=5)
    tracker.set_value(20.0, frame=15)
    assert tracker.value_at(0) == pytest.approx(0.0)  # before the first stamp: the start value
    assert tracker.value_at(5) == pytest.approx(10.0)
    assert tracker.value_at(14) == pytest.approx(10.0)  # step: holds until the next stamp
    assert tracker.value_at(99) == pytest.approx(20.0)
    with pytest.raises(ValueError, match="frame order"):
        tracker.set_value(30.0, frame=3)


def test_scene_set_tracker_stamps_at_cursor() -> None:
    from vicp.core.mobject import MobjectFrame

    scene = Scene(fps=30, width=320, height=180)
    scene.add("title", TextSource(text="Hi"))
    tracker = scene.tracker("grow", 0.0, 1.0, start_f=0, end_f=20)
    with pytest.raises(ValueError, match="unknown tracker"):
        scene.set_tracker("nope", 1.0)
    scene.add_updater("title", lambda f, _base: MobjectFrame(dy=tracker.value_at(f)))
    scene.play(("title", MobjectAnimation(kind="fade_in"), 10))
    scene.set_tracker("grow", 5.0)  # stamped at frame 10: frames >= 10 hold 5.0 instead of the ramp
    scene.wait(5)
    scene.play(("title", MobjectAnimation(kind="fade_out"), 5))
    layers = scene.build().layers
    keys = {k.f: k for k in layers[0].keyframes}
    assert keys[9].y == pytest.approx(0.5)  # before the first stamp the tracker holds its start value
    assert keys[10].y == pytest.approx(0.5 + 5.0)  # stamped value from frame 10 on
    assert keys[14].y == pytest.approx(0.5 + 5.0)


def test_failed_play_does_not_poison_the_scene() -> None:
    scene = _scene().add("sub", TextSource(text="sub"))
    scene.play(("title", MobjectAnimation(kind="fade_in"), 5))
    bad_child = MobjectAnimation(group=[MobjectAnimation(kind="fade_in")])
    with pytest.raises(ValueError, match="must not be groups"):
        scene.play(
            ("title", MobjectAnimation(kind="fade_out"), 5),
            ("sub", bad_child, 5),
            ("sub", MobjectAnimation(kind="fade_in"), 5),
        )
    # Nothing from the failed play was committed.
    assert [layer.id for layer in scene.build().layers] == ["title-0"]


def test_clear_removes_every_track() -> None:
    scene = _scene().add("sub", TextSource(text="s"))
    scene.play(("title", MobjectAnimation(kind="fade_in"), 10), ("sub", MobjectAnimation(kind="fade_in"), 10))
    scene.clear().clear()  # the second clear skips the already-removed tracks
    scene.wait(5)
    with pytest.raises(ValueError, match="was removed"):
        scene.play(("title", MobjectAnimation(kind="fade_in"), 5))
    # A track can come back after clear, in a new segment.
    scene.add("title", TextSource(text="Back"))
    scene.play(("title", MobjectAnimation(kind="fade_in"), 5))
    timeline = scene.build()
    assert [(layer.start_f, layer.end_f) for layer in timeline.layers] == [(0, 10), (0, 10), (15, 20)]


def test_step_spans_and_run_time_validate() -> None:
    scene = _scene()
    animation = MobjectAnimation(kind="fade_in")
    with pytest.raises(ValueError, match="different spans"):
        scene.play(("title", animation, 5), ("title", animation, 10))
    with pytest.raises(ValueError, match="shorter than"):
        scene.play(("title", animation, 10), run_time=5)


def _script(steps: list[dict[str, object]], tracks: dict[str, object] | None = None) -> dict[str, object]:
    return {
        "fps": 30,
        "width": 320,
        "height": 180,
        "tracks": tracks if tracks is not None else {"title": {"source": {"kind": "text", "text": "Hi"}}},
        "steps": steps,
    }


def test_compile_scene_script() -> None:
    from vicp.core.scene import SceneScript, compile_scene

    script = SceneScript.model_validate(
        _script(
            [
                {
                    "play": [
                        {
                            "track": "title",
                            "animation": {"kind": "shift", "path": [[0.0, 0.0], [0.1, 0.0]]},
                            "frames": 10,
                        }
                    ],
                    "run_time": 12,
                },
                {"wait": 3},
                {"section": "outro"},
            ]
        )
    )
    timeline, sections = compile_scene(script)
    assert timeline.duration_f == 15  # run_time advances the cursor
    assert sections == [("outro", 15)]
    assert timeline.layers[0].end_f == 15  # persisted to the end


def test_script_remove_and_readd() -> None:
    from vicp.core.scene import SceneScript, compile_scene

    script = SceneScript.model_validate(
        {
            "tracks": {"t": {"source": {"kind": "text", "text": "Hi"}}},
            "steps": [
                {"play": [{"track": "t", "animation": {"kind": "fade_in"}, "frames": 10}]},
                {"remove": "t"},
                {"wait": 5},
                {"add": "t"},
                {"play": [{"track": "t", "animation": {"kind": "fade_out"}, "frames": 10}]},
            ],
        }
    )
    timeline, _ = compile_scene(script)
    # Off screen between the removal and the re-add, never bridged.
    assert [(layer.start_f, layer.end_f) for layer in timeline.layers] == [(0, 10), (15, 25)]


def test_script_track_idle_compiles() -> None:
    from vicp.core.scene import SceneScript, compile_scene
    from vicp.core.schemas import Idle

    script = SceneScript.model_validate(
        {
            "tracks": {"t": {"source": {"kind": "text", "text": "Hi"}, "idle": {"type": "float", "amount": 2.0}}},
            "steps": [{"play": [{"track": "t", "animation": {"kind": "fade_in"}, "frames": 10}]}],
        }
    )
    timeline, _ = compile_scene(script)
    assert timeline.layers[0].idle == Idle(type="float", amount=2.0)


def test_script_steps_validate() -> None:
    from pydantic import ValidationError

    from vicp.core.scene import SceneScript, compile_scene

    def script(steps: list[dict[str, object]]) -> dict[str, object]:
        return {"tracks": {"t": {"source": {"kind": "text", "text": "Hi"}}}, "steps": steps}

    with pytest.raises(ValidationError, match="exactly one"):
        SceneScript.model_validate(script([{"remove": "t", "wait": 3}]))
    with pytest.raises(ValidationError, match="unknown tracks"):
        SceneScript.model_validate(script([{"remove": "nope"}]))
    with pytest.raises(ValidationError):
        SceneScript.model_validate(script([{"section": ""}]))
    with pytest.raises(ValidationError, match="at least one animation"):
        SceneScript.model_validate(script([{"play": []}]))
    with pytest.raises(ValidationError, match="even"):
        SceneScript.model_validate({**script([{"wait": 5}]), "width": 321})
    with pytest.raises(ValidationError, match="62 characters"):
        SceneScript.model_validate(
            {"tracks": {"x" * 63: {"source": {"kind": "text", "text": "Hi"}}}, "steps": [{"wait": 5}]}
        )
    with pytest.raises(ValueError, match="already added"):
        compile_scene(SceneScript.model_validate(script([{"add": "t"}])))


def test_scene_script_validates() -> None:
    from pydantic import ValidationError

    from vicp.core.scene import SceneScript

    with pytest.raises(ValidationError, match="exactly one"):
        SceneScript.model_validate(_script([{"wait": 3, "section": "x"}]))
    with pytest.raises(ValidationError, match="run_time"):
        SceneScript.model_validate(_script([{"wait": 3, "run_time": 5}]))
    with pytest.raises(ValidationError):
        SceneScript.model_validate(_script([]))  # steps need at least one entry
    with pytest.raises(ValidationError):
        SceneScript.model_validate(_script([{"wait": 3}], tracks={}))
    with pytest.raises(ValidationError):
        SceneScript.model_validate(
            _script([{"play": [{"track": "title", "animation": {"kind": "fade_in"}, "frames": 0}]}])
        )
