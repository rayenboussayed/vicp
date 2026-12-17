"""Manim-style scene sequencing: ordered plays, waits, sections and pose carry-over."""

from __future__ import annotations

import itertools

import pytest

from vicp.core.mobject import MobjectFrame, frame_at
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


def test_mutate_shows_immediately_and_carries() -> None:
    scene = _scene().play(("title", MobjectAnimation(kind="fade_in"), 10))
    scene.mutate("title", dx=0.1, scale=2.0, opacity=0.5)
    scene.wait(5)
    scene.play(("title", MobjectAnimation(kind="fade_in"), 5))
    timeline = scene.build()
    hold = timeline.layers[1]
    assert hold.animation is None and hold.start_f == 10 and hold.end_f == 15
    assert hold.transform.x == pytest.approx(0.6) and hold.transform.scale == pytest.approx(2.0)
    carried = timeline.layers[2]
    assert carried.transform.x == pytest.approx(0.6)  # the next play starts from the mutated pose
    # A play at the same frame supersedes a pending hold instead of doubling it.
    quick = _scene().play(("title", MobjectAnimation(kind="fade_in"), 5)).mutate("title", dy=0.2)
    quick.play(("title", MobjectAnimation(kind="fade_in"), 5))
    layers = quick.build().layers
    assert [layer.animation is None for layer in layers] == [False, False]  # the play superseded the hold
    assert layers[1].transform.y == pytest.approx(0.7)  # ...and carries its mutation


def test_set_source_swaps_from_the_cursor() -> None:
    scene = _scene().play(("title", MobjectAnimation(kind="fade_in"), 5))
    scene.set_source("title", TextSource(text="Swapped"))
    scene.wait(5)
    timeline = scene.build()
    assert timeline.layers[-1].source == TextSource(text="Swapped")
    assert timeline.layers[-1].start_f == 5 and timeline.layers[-1].end_f == 10


def test_mutation_validation() -> None:
    scene = _scene()
    with pytest.raises(ValueError, match="unknown track"):
        scene.mutate("nope", dx=1)
    with pytest.raises(ValueError, match="unknown track"):
        scene.set_source("nope", TextSource(text="x"))
    with pytest.raises(ValueError, match="scale must be positive"):
        scene.mutate("title", scale=0)
    removed = _scene().remove("title")
    with pytest.raises(ValueError, match="was removed"):
        removed.mutate("title", dx=1)
    with pytest.raises(ValueError, match="was removed"):
        removed.set_source("title", TextSource(text="x"))


def test_always_redraw_coalesces_runs() -> None:
    scene = _scene().play(("title", MobjectAnimation(kind="fade_in"), 5))
    scene.always_redraw("title", lambda frame: TextSource(text=f"v{frame // 3}"))
    scene.wait(9)
    scene.stop_redraw("title")
    scene.wait(3)
    timeline = scene.build()
    redrawn = [layer for layer in timeline.layers if layer.animation is None]
    # frame // 3 changes at 6, 9, 12: runs are coalesced, not one layer per frame
    assert [(layer.start_f, layer.end_f) for layer in redrawn[:3]] == [(5, 6), (6, 9), (9, 12)]
    assert [layer.source.text for layer in redrawn[:3]] == ["v1", "v2", "v3"]
    assert redrawn[-1].source.text == "v4" and redrawn[-1].end_f == 17  # after stop_redraw the last source holds
    assert [layer.id for layer in redrawn[:3]] == ["title-1", "title-1.1", "title-1.2"]


def test_always_redraw_shows_an_unplayed_track() -> None:
    scene = Scene(fps=30, width=320, height=180).add("title", TextSource(text="Hi"))
    scene.always_redraw("title", lambda frame: TextSource(text=f"f{frame}"))
    scene.wait(3)
    timeline = scene.build()
    assert [layer.source.text for layer in timeline.layers] == ["f0", "f1", "f2"]


def test_redraw_validation_and_locks() -> None:
    scene = _scene()
    with pytest.raises(ValueError, match="unknown track"):
        scene.always_redraw("nope", lambda frame: TextSource(text="x"))
    with pytest.raises(ValueError, match="unknown track"):
        scene.stop_redraw("nope")
    with pytest.raises(ValueError, match="not redrawing"):
        scene.stop_redraw("title")
    removed = _scene().remove("title")
    with pytest.raises(ValueError, match="was removed"):
        removed.always_redraw("title", lambda frame: TextSource(text="x"))
    scene = _scene().play(("title", MobjectAnimation(kind="fade_in"), 5))
    scene.always_redraw("title", lambda frame: TextSource(text="x"))
    with pytest.raises(ValueError, match="while it is redrawing"):
        scene.always_redraw("title", lambda frame: TextSource(text="y"))
    for action in (
        lambda: scene.play(("title", MobjectAnimation(kind="fade_in"), 5)),
        lambda: scene.mutate("title", dx=1),
        lambda: scene.set_source("title", TextSource(text="z")),
        lambda: scene.remove("title"),
        lambda: scene.add_updater("title", lambda frame, pose: MobjectFrame()),
        scene.clear,
    ):
        with pytest.raises(ValueError, match="while it is redrawing"):
            action()
    scene.stop_redraw("title")
    scene.mutate("title", dx=0.1)  # unlocked again
    with pytest.raises(ValueError, match="active updaters"):
        _scene().add_updater("title", lambda frame, pose: __import__("vicp").core.mobject.MobjectFrame()).always_redraw(
            "title", lambda frame: TextSource(text="x")
        )


def test_redraw_layer_id_limit() -> None:
    from vicp.core.scene import _RedrawInterval, _Track
    from vicp.core.schemas import Layer

    scene = Scene(fps=30, width=320, height=180)
    state = _Track(source=TextSource(text="a"), transform=Transform(), z=0)
    state.redraws.append(_RedrawInterval(attach_f=0, clear_f=2, factory=lambda frame: TextSource(text=f"v{frame}")))
    layer = Layer(id="x" * 64, start_f=0, end_f=4, source=TextSource(text="a"))
    with pytest.raises(ValueError, match="exceeds 64 characters"):
        scene._redraw_pieces(state, layer)


def test_removal_of_a_lone_hold_leaves_no_overlap() -> None:
    scene = Scene(fps=30, width=320, height=180)
    scene.wait(2)
    scene.add("t", TextSource(text="Hi"))
    scene.remove("t")  # no layers yet: nothing to take off screen
    scene.add("t", TextSource(text="Back"))  # a fresh segment holding [2,3)...
    scene.remove("t")  # ...removed at its own start frame: the hold is dropped
    scene.wait(2)
    assert scene.build().layers == []


def test_script_source_and_mutate_steps() -> None:
    from vicp.core.scene import SceneScript, compile_scene

    script = SceneScript.model_validate(
        _script(
            [
                {"play": [{"track": "title", "animation": {"kind": "fade_in"}, "frames": 5}]},
                {"source": {"track": "title", "source": {"kind": "text", "text": "Swapped"}}},
                {"mutate": {"track": "title", "dx": 0.1, "rotation": 15}},
                {"wait": 5},
            ]
        )
    )
    timeline, _sections = compile_scene(script)
    swapped = [layer for layer in timeline.layers if layer.start_f >= 5]
    assert swapped[0].source == TextSource(text="Swapped")
    assert swapped[-1].transform.x == pytest.approx(0.6) and swapped[-1].transform.rotation == 15
    with pytest.raises(ValueError, match="unknown tracks"):
        SceneScript.model_validate(_script([{"source": {"track": "nope", "source": {"kind": "text", "text": "x"}}}]))
    with pytest.raises(ValueError, match="unknown tracks"):
        SceneScript.model_validate(_script([{"mutate": {"track": "nope", "dx": 1}}]))


def test_mutate_before_any_play_waits_for_the_next_layer() -> None:
    scene = _scene().mutate("title", dx=0.2)
    assert scene.build  # no hold was emitted (nothing was on screen)
    scene.play(("title", MobjectAnimation(kind="fade_in"), 5))
    layers = scene.build().layers
    assert len(layers) == 1 and layers[0].transform.x == pytest.approx(0.7)


def test_redraw_split_keeps_exit_on_the_last_piece() -> None:
    from vicp.core.scene import _RedrawInterval, _Track
    from vicp.core.schemas import Keyframe, Layer, Motion

    scene = Scene(fps=30, width=320, height=180)
    state = _Track(source=TextSource(text="a"), transform=Transform(), z=0)
    state.redraws.append(_RedrawInterval(attach_f=0, clear_f=5, factory=lambda frame: TextSource(text=f"v{frame}")))
    layer = Layer(
        id="t-0",
        start_f=0,
        end_f=10,
        source=TextSource(text="a"),
        exit=Motion(type="slide_left", frames=3),
        keyframes=[Keyframe(f=7, x=0.8)],
    )
    pieces = scene._redraw_pieces(state, layer)
    assert len(pieces) > 1
    assert pieces[-1].exit == layer.exit
    assert all(piece.exit is None for piece in pieces[:-1])
    # Keyframes outside the factory's frames survive, re-based to their piece.
    assert [(k.f, k.x) for k in pieces[-1].keyframes] == [(2, 0.8)]
    assert all(not piece.keyframes for piece in pieces[:-1])


def test_constant_redraw_is_one_piece() -> None:
    scene = _scene().play(("title", MobjectAnimation(kind="fade_in"), 5))
    scene.always_redraw("title", lambda frame: TextSource(text="same"))
    scene.wait(4)
    holds = [layer for layer in scene.build().layers if layer.animation is None]
    assert len(holds) == 1 and (holds[0].start_f, holds[0].end_f) == (5, 9)


def test_empty_redraw_interval_owns_nothing() -> None:
    scene = _scene().play(("title", MobjectAnimation(kind="fade_in"), 5))
    scene.always_redraw("title", lambda frame: TextSource(text=f"v{frame}"))
    scene.stop_redraw("title")  # attaches and clears at the same frame
    scene.wait(5)
    layers = scene.build().layers
    assert all(layer.source == TextSource(text="Hi") for layer in layers)  # no frame was redrawn


def test_second_redraw_interval_and_source_between_them() -> None:
    scene = _scene().play(("title", MobjectAnimation(kind="fade_in"), 5))
    scene.always_redraw("title", lambda frame: TextSource(text=f"a{frame}"))
    scene.wait(3)
    scene.stop_redraw("title")
    scene.wait(3)
    scene.always_redraw("title", lambda frame: TextSource(text=f"b{frame}"))
    scene.wait(3)
    timeline = scene.build()
    texts = [(layer.start_f, layer.end_f, layer.source.text) for layer in timeline.layers if layer.animation is None]
    # [5,8) from the first factory, [8,11) keeps its last source, [11,14) from the second
    assert texts[0][0] == 5 and texts[0][2] == "a5"
    assert any(start == 8 and text == "a7" for start, _end, text in texts)
    assert any(start == 11 and text.startswith("b") for start, _end, text in texts)


def test_play_after_redraw_uses_the_track_source() -> None:
    scene = _scene().play(("title", MobjectAnimation(kind="fade_in"), 5))
    scene.always_redraw("title", lambda frame: TextSource(text=f"v{frame}"))
    scene.wait(3)
    scene.stop_redraw("title")
    scene.play(("title", MobjectAnimation(kind="fade_out"), 5))
    layers = scene.build().layers
    assert layers[-1].animation is not None and layers[-1].source == TextSource(text="Hi")


def test_empty_interval_never_overrides_the_source() -> None:
    from vicp.core.scene import _RedrawInterval, _Track
    from vicp.core.schemas import Layer

    scene = Scene(fps=30, width=320, height=180)
    state = _Track(source=TextSource(text="a"), transform=Transform(), z=0)
    state.redraws.append(_RedrawInterval(attach_f=5, clear_f=5, factory=lambda frame: TextSource(text="x")))
    layer = Layer(id="t-0", start_f=0, end_f=10, source=TextSource(text="a"))
    assert scene._redraw_pieces(state, layer) == [layer]


def test_same_frame_remove_and_readd_never_overlaps() -> None:
    scene = _scene().play(("title", MobjectAnimation(kind="fade_in"), 5))
    scene.mutate("title", dx=0.1)  # a hold at the cursor...
    scene.remove("title")  # ...removed at the same frame
    scene.add("title", TextSource(text="Back"))  # ...and re-added at the same frame
    scene.wait(3)
    spans = sorted((layer.start_f, layer.end_f) for layer in scene.build().layers)
    assert spans
    assert all(end <= next_start for (_start, end), (next_start, _next_end) in itertools.pairwise(spans))


def test_long_track_ids_stay_within_the_schema_limit() -> None:
    name = "t" * 62
    scene = Scene(fps=30, width=320, height=180).add(name, TextSource(text="Hi"))
    for _ in range(12):  # two-digit play indices
        scene.play((name, MobjectAnimation(kind="fade_in"), 2))
    assert all(len(layer.id) <= 64 for layer in scene.build().layers)
