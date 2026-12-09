"""Memory/leak tests for further modules no other ``test_memory*.py`` covers.

Same style as ``test_memory_latest8.py``: a warm-up call so module imports and
shared caches are not counted as growth, then ``tracemalloc`` over a repeated
loop, plus a weakref where retention is the risk. Bounds are deliberately
generous (whole mebibytes, never absolute allocation counts) - these tests
catch leaks and unbounded growth, they do not measure exact allocations.

Every API was grepped across all ``test_memory*.py`` (and the older
``test_phase3_memory.py`` / ``test_server_memory.py``) first. Of the suggested
APIs, ``chroma_key.apply_key`` does not exist (``chroma_key`` only has
``plan`` / ``validate`` / ``ffmpeg_filter`` / ``to_dict``, and
``test_memory_final3.py`` already covers them), ``color_scopes.ColorWheel``
belongs to a module ``test_memory_last.py`` covers (``curve_lut``),
``interchange.to_edl`` to ``test_memory_current.py``, ``scene_graph
.get_scene_info`` to ``test_memory_newest.py``, ``library_view.sort_by_recent``
to ``test_memory_latest4.py``, ``checkpoint.stage_policy`` to
``test_memory_final.py``, and there is no ``publisher`` module at all - all
left out. What remains here is uncovered: ``rig_player``, ``voices``,
``compose_dispatcher``, ``db``, ``media.svg_raster``, ``media.render`` and
``export_bundle``.
"""

from __future__ import annotations

import gc
import tracemalloc
import weakref
from pathlib import Path

import pytest

MIB = 1024 * 1024


def test_rig_player_frames_do_not_grow_memory() -> None:
    from vicp.core.action_timeline import Action, ActionTimeline
    from vicp.core.pose_library import Pose, PoseLibrary
    from vicp.core.rig_plan import RigPart, RigPlan
    from vicp.core.rig_player import RigPlayer

    rig = RigPlan(
        character_id="hero",
        parts=[
            RigPart(name="root", pivot=(0.5, 0.8)),
            RigPart(name="torso", pivot=(0.5, 0.5), parent="root"),
            RigPart(name="head", pivot=(0.5, 0.2), parent="torso"),
            RigPart(name="arm", pivot=(0.8, 0.5), parent="torso"),
        ],
        views=["front"],
    )
    poses = PoseLibrary(
        character_id="hero",
        poses=[
            Pose(name="idle", joints={"arm": (0.8, 0.5)}),
            Pose(name="wave", joints={"arm": (0.9, 0.2)}, expression="happy"),
        ],
    )
    actions = ActionTimeline(
        character_id="hero",
        actions=[Action(pose="idle", start_f=0, end_f=10), Action(pose="wave", start_f=10, end_f=20)],
    )
    player = RigPlayer(rig, poses, actions)
    assert player.frame(0).poses and player.validate() == []  # warm-up

    probe = player.frame(15)
    frame_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(500):
        frame = player.frame(index % 20)
        assert frame.index == index % 20
        assert set(frame.poses) == {"root", "torso", "head", "arm"}
        if index % 5 == 0:
            markup = player.render_frame(index % 20)
            assert "<svg" in markup
    _, peak = tracemalloc.get_traced_memory()
    del frame, markup
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert frame_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_voice_models_do_not_grow_memory() -> None:
    from vicp.core.voices import Voice, check_consent, check_duration, check_extension

    check_consent(True)  # warm-up

    probe = Voice(id="probe", name="Probe", model="clone", sample_path="probe.wav", created_at=0.0)
    voice_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(5000):
        voice = Voice(
            id=f"voice{index % 5}",
            name=f"Voice {index % 5}",
            model="clone",
            sample_path=f"voices/v{index % 5}.wav",
            language="en",
            note="x" * 32,
            created_at=float(index),
        )
        assert voice.consent is True
        assert check_extension(Path(f"sample{index}.wav")) == "wav"
        check_duration(3.0 + index % 100)
        check_consent(True)
        if index % 500 == 0:
            with pytest.raises(ValueError):
                check_consent(False)
            with pytest.raises(ValueError):
                check_extension(Path("sample.ogg"))
            with pytest.raises(ValueError):
                check_duration(0.5)
    _, peak = tracemalloc.get_traced_memory()
    del voice
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert voice_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_compose_dispatcher_does_not_grow_memory() -> None:
    from vicp.core.compose_dispatcher import ComposeDispatcher, RenderRuntime, RuntimeSwapError

    dispatcher = ComposeDispatcher()
    for runtime in RenderRuntime:
        dispatcher.register(runtime, lambda payload, runtime=runtime: {"ok": True, "runtime": runtime.value, **payload})
    assert dispatcher.dispatch(RenderRuntime.FFMPEG, {"n": 0})["ok"] is True  # warm-up

    probe = ComposeDispatcher()
    dispatcher_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(5000):
        result = dispatcher.dispatch(RenderRuntime.REMOTION, {"n": index})
        assert result == {"ok": True, "runtime": "remotion", "n": index}
        if index % 250 == 0:
            assert dispatcher.available() == ["ffmpeg", "hyperframes", "remotion"]
    dispatcher.lock(RenderRuntime.FFMPEG)
    for runtime in (RenderRuntime.HYPERFRAMES, RenderRuntime.REMOTION):
        with pytest.raises(RuntimeSwapError):
            dispatcher.dispatch(runtime, {})
    assert dispatcher.dispatch(RenderRuntime.FFMPEG, {"n": -1})["n"] == -1
    _, peak = tracemalloc.get_traced_memory()
    del result
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert dispatcher_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_store_cache_table_does_not_grow_memory(tmp_path: Path) -> None:
    from vicp.core.db import Store

    store = Store(tmp_path / "store.db")
    store.cache_set("warm", {"n": 0})
    assert store.cache_get("warm") == (True, {"n": 0})  # warm-up
    assert store.cache_clear() == 1

    tracemalloc.start()
    for index in range(1000):
        key = f"key{index % 50}"
        store.cache_set(key, {"n": index, "text": "x" * 32})
        found, value = store.cache_get(key)
        assert found and value == {"n": index, "text": "x" * 32}
        if index % 250 == 249:
            assert store.cache_clear() == 50
            assert store.cache_get(key) == (False, None)
    assert store.cache_invalidate("absent") is False
    store.cache_set("temp", 1)
    assert store.cache_invalidate("temp") is True
    _, peak = tracemalloc.get_traced_memory()
    del value, found
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    store.close()

    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_svg_rasterize_does_not_grow_memory() -> None:
    from vicp.core.media.svg_raster import rasterize_svg

    markup = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
        '<rect x="10" y="10" width="40" height="40" fill="#3366cc"/>'
        '<circle cx="70" cy="70" r="20" fill="#cc3366"/>'
        "</svg>"
    )
    assert rasterize_svg(markup, (48, 32)).size == (48, 32)  # warm-up

    tracemalloc.start()
    for _ in range(500):
        image = rasterize_svg(markup, (48, 32))
        assert image.size == (48, 32) and image.mode == "RGBA"
    image_ref = weakref.ref(image)
    _, peak = tracemalloc.get_traced_memory()
    del image
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert image_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_render_spec_split_does_not_grow_memory() -> None:
    import dataclasses

    from vicp.core.media.render import RenderSpec, effective_spec, split

    plain = RenderSpec(
        timeline_json='{"duration_f": 90}',
        assets={"clip": "clip.mp4"},
        ffmpeg="ffmpeg",
        ffprobe="ffprobe",
        encoder="libx264",
        crf=18,
        preset="medium",
        workers=4,
        work_dir="/tmp/vicp-render",
    )
    draft = dataclasses.replace(plain, draft=True)
    assert effective_spec(plain) is plain  # warm-up
    assert effective_spec(draft).crf == 28

    probe = dataclasses.replace(plain)
    spec_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(2000):
        end = 100 + index % 50
        ranges = split(0, end, 4, 10)
        assert ranges[0][0] == 0 and ranges[-1][1] == end
        assert sum(b - a for a, b in ranges) == end
        chosen = effective_spec(draft if index % 2 else plain)
        assert chosen.crf == (28 if index % 2 else 18)
    _, peak = tracemalloc.get_traced_memory()
    del chosen, ranges
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert spec_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_export_bundle_does_not_grow_memory(tmp_path: Path) -> None:
    from vicp.core.export_bundle import build_bundle

    source = tmp_path / "clip.mp4"
    source.write_bytes(b"x" * 1024)
    poster = tmp_path / "poster.png"
    poster.write_bytes(b"y" * 512)
    assert build_bundle(tmp_path / "warm", [source], {"kind": "warm"}) == tmp_path / "warm"  # warm-up

    out = tmp_path / "bundle"
    tracemalloc.start()
    for index in range(200):
        result = build_bundle(out, [source, poster], {"index": index, "items": list(range(16))})
        assert result == out
        assert (out / "manifest.json").is_file()
    _, peak = tracemalloc.get_traced_memory()
    del result
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert (out / "clip.mp4").read_bytes() == source.read_bytes()
    assert (out / "poster.png").read_bytes() == poster.read_bytes()
    assert peak < 10 * MIB
    assert current < 5 * MIB
