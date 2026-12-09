"""Memory/leak tests for further modules no other ``test_memory*.py`` covers.

Same style as ``test_memory_latest11.py``: a warm-up call so module imports and
shared caches are not counted as growth, then ``tracemalloc`` over a repeated
loop, plus a weakref where retention is the risk. Bounds are deliberately
generous (whole mebibytes, never absolute allocation counts) - these tests
catch leaks and unbounded growth, they do not measure exact allocations.

Every API was grepped across all ``test_memory*.py`` (and the older
``test_phase3_memory.py`` / ``test_server_memory.py``) first. Several suggested
APIs were already covered and are left out: ``media.blend.apply_blend``
(``test_memory_latest11.py``), ``interchange.from_fcpxml``
(``test_memory_current.py``, ``test_memory_final2.py``), ``color.Color``
(``test_memory_latest.py``), ``text_layout.layout_block``
(``test_memory_latest_modules.py``) and ``job_events.EventLog`` - there is no
``EventLog`` in ``job_events``; its ``JobEventLog`` (and ``events.EventLog``)
is covered by ``test_memory_latest7.py``. What remains here is uncovered:
``agent_skills.skills_from_directory``, ``plugin_runtime.call_plugin_tool``,
``rig_player.validate_player``, ``film.models``, ``cache``,
``engines.models`` and ``autosave``.
"""

from __future__ import annotations

import gc
import tracemalloc
import weakref
from pathlib import Path

import pytest

MIB = 1024 * 1024


def test_skills_from_directory_does_not_grow_memory(tmp_path: Path) -> None:
    from vicp.core.agent_skills import AgentSkill, skills_from_directory

    root = tmp_path / "provider-one"
    (root / "skills" / "beta").mkdir(parents=True)
    (root / "SKILL.md").write_text("# Alpha\n\n## Instructions\n\nDo alpha.\n", encoding="utf-8")
    (root / "skills" / "beta.md").write_text("# Beta\n\n## Instructions\n\nDo beta.\n", encoding="utf-8")
    (root / "skills" / "beta" / "SKILL.md").write_text("# Beta\n\n## Instructions\n\nDuplicate.\n", encoding="utf-8")
    (root / "notes.md").write_text("# Notes\n\nNot inside a skills folder.\n", encoding="utf-8")
    assert [s.name for s in skills_from_directory(str(root))] == ["alpha", "beta"]  # warm-up

    probe = AgentSkill(name="probe", provider="p", description="d", path="p/probe.md")
    probe_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for _ in range(100):
        skills = skills_from_directory(str(root))
        assert [s.name for s in skills] == ["alpha", "beta"]
        assert all(s.provider == "provider-one" for s in skills)
        assert skills_from_directory(str(tmp_path / "missing")) == []
    _, peak = tracemalloc.get_traced_memory()
    del skills
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert probe_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_call_plugin_tool_does_not_grow_memory(tmp_path: Path) -> None:
    import json

    from vicp.core.plugin_runtime import PluginRegistry, call_plugin_tool

    folder = tmp_path / "demo"
    folder.mkdir()
    manifest = {"name": "demo", "version": "1.0.0", "kind": "editor", "entry": "main.py", "workbenches": ["edit"]}
    (folder / "plugin.json").write_text(json.dumps(manifest), encoding="utf-8")
    (folder / "main.py").write_text(
        "def double(x):\n    return {'doubled': x * 2}\n\n\ndef tool_ping():\n    return {'pong': True}\n\n\n"
        "TOOLS = {'double': double}\n",
        encoding="utf-8",
    )
    registry = PluginRegistry(sandboxed=False)
    registry.load(str(tmp_path))
    assert call_plugin_tool(registry, "double", {"x": 2}) == {"doubled": 4}  # warm-up
    assert call_plugin_tool(registry, "tool_ping") == {"pong": True}

    tracemalloc.start()
    for index in range(500):
        result = call_plugin_tool(registry, "double", {"x": index})
        assert result == {"doubled": index * 2}
        if index % 100 == 0:
            with pytest.raises(ValueError, match="unknown plugin tool"):
                call_plugin_tool(registry, "nope")
            with pytest.raises(TypeError, match="invalid arguments"):
                call_plugin_tool(registry, "double", {"y": index})
    _, peak = tracemalloc.get_traced_memory()
    del result
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 16 * MIB
    assert current < 8 * MIB


def test_validate_player_does_not_grow_memory() -> None:
    from vicp.core.action_timeline import Action, ActionTimeline
    from vicp.core.pose_library import Pose, PoseLibrary
    from vicp.core.rig_plan import RigPart, RigPlan
    from vicp.core.rig_player import validate_player

    rig = RigPlan(
        character_id="c1",
        parts=[RigPart(name="root", pivot=(0.5, 0.9)), RigPart(name="head", pivot=(0.5, 0.35), parent="root")],
        views=["front"],
    )
    poses = PoseLibrary("c1", [Pose(name="idle", joints={"root": (0.5, 0.9), "head": (0.5, 0.35)})])
    actions = ActionTimeline("c1", [Action("idle", 0, 10)], fps=10)
    assert validate_player(rig, poses, actions) == []  # warm-up

    probe = RigPlan(character_id="probe")
    probe_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(2000):
        timeline = ActionTimeline(
            "c1",
            [Action("idle", 0, 10), Action("idle" if index % 2 else "ghost", 10, 20)],
            fps=10,
        )
        problems = validate_player(rig, poses, timeline)
        assert problems == ([] if index % 2 else ["missing pose 'ghost' for action [10, 20)"])
        if index % 100 == 0:
            assert validate_player(rig, poses, ActionTimeline("c1", [], fps=10)) == ["action timeline has no actions"]
    _, peak = tracemalloc.get_traced_memory()
    del problems, timeline
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert probe_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_film_models_does_not_grow_memory() -> None:
    from vicp.core.film.models import Clip, Film, MediaFragment, Override, Track, WebVTT, WebVTTCue

    film = Film(width=1080, height=1920)
    clip = Clip(tag="video", src="a.mp4", clip_id="c1", at=1.0, fragment=MediaFragment(0.0, 2.0), classes=["x"])
    track = Track(clips=[clip], track_id="t1")
    film.tracks.append(track)
    assert track.total_duration() == 3.0  # warm-up
    assert clip.end_on_film() == 3.0

    probe = Clip(tag="img", src="probe.png", clip_id="probe")
    clip_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(2000):
        local_clip = Clip(
            tag="video",
            src=f"{index}.mp4",
            clip_id=f"c{index}",
            at=index / 10,
            speed=1.0 + index % 4,
            fragment=MediaFragment(0.0, 2.0, track=index % 3),
            overrides=[Override(n=index, scale=1.5, style={"left": f"{index}px"})],
        )
        local_track = Track(clips=[local_clip], track_id=f"t{index}")
        local_film = Film(width=1920, height=1080, tracks=[local_track])
        vtt = WebVTT(cues=[WebVTTCue(0.0, 1.0, "hello", words=[(0.0, 0.5, "hello")])])
        assert local_film.stage_size == (1920, 1080)
        assert local_clip.end_on_film() == pytest.approx(index / 10 + 2.0 / (1.0 + index % 4))
        assert local_track.total_duration() == local_clip.end_on_film()
        assert vtt.cues[0].words[0][2] == "hello"
    _, peak = tracemalloc.get_traced_memory()
    del local_clip, local_track, local_film, vtt
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert clip_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_cache_tier_does_not_grow_memory() -> None:
    from vicp.core import cache

    cache.clear_memory()
    cache.reset_stats()

    @cache.cached(namespace="memory12")
    def lookup(key: int) -> tuple[int, ...]:
        return (key, key * 2)

    class Payload:
        def __init__(self, key: int) -> None:
            self.key = key

    @cache.cached(namespace="memory12")
    def make_payload(key: int) -> Payload:
        return Payload(key)

    assert lookup(0) == (0, 0)  # warm-up
    payload = make_payload(1)
    payload_ref = weakref.ref(payload)
    assert make_payload(1) is payload  # second call is a hit
    del payload
    gc.collect()
    assert payload_ref() is not None  # still held by the memory tier

    tracemalloc.start()
    for index in range(5000):
        value = lookup(index)
        assert value == (index, index * 2)
        key = cache.make_key(lookup, (index,), {}, "memory12")
        assert key.startswith("memory12:") and key.endswith(f'{{"args": [{index}], "kwargs": {{}}}}')
    cache.invalidate(cache.make_key(lookup, (4999,), {}, "memory12"))
    stats = cache.stats()
    _, peak = tracemalloc.get_traced_memory()
    cache.clear_memory()
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert stats["misses"] >= 5000
    assert payload_ref() is None  # nothing outlives clear_memory()
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_engines_models_helpers_do_not_grow_memory() -> None:
    from vicp.core.engines.models import ModelInfo, ct2_device, torch_device

    assert torch_device("cpu") == "cpu"  # warm-up
    assert ct2_device("cpu") == "cpu"
    info = ModelInfo(engine="stt", name="tiny", installed=False, size_bytes=1, license="MIT")
    assert info.engine == "stt" and info.note == ""

    tracemalloc.start()
    for index in range(5000):
        device = torch_device("cuda:0" if index % 2 else "cpu")
        assert device in {"cuda:0", "cpu"}
        assert ct2_device("cuda" if index % 2 else "cpu") in {"cpu", "cuda"}
        model = ModelInfo(
            engine="stt" if index % 2 else "tts",
            name=f"model-{index}",
            installed=bool(index % 2),
            size_bytes=index,
            license="MIT",
            note="" if index % 3 else "note",
        )
        assert model.size_bytes == index
    _, peak = tracemalloc.get_traced_memory()
    del model, device
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 16 * MIB
    assert current < 8 * MIB


def test_autosaver_rotation_does_not_grow_memory(tmp_path: Path) -> None:
    from vicp.core.autosave import Autosaver, Snapshot

    saver = Autosaver(tmp_path / "saves", keep=5, interval_s=0)
    assert saver.save({"n": 0}, label="warm up").size_bytes > 0  # warm-up

    probe = Snapshot(path="x", created_at=0.0, size_bytes=0, label="probe")
    snapshot_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(200):
        snapshot = saver.save({"n": index, "blob": "x" * (index % 32)}, label=f"step {index % 3}")
        assert snapshot.size_bytes > 0
        assert saver.latest() is not None
        if index % 50 == 0:
            assert len(saver.list()) <= 5
    _, peak = tracemalloc.get_traced_memory()
    del snapshot
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert len(saver.list()) == 5
    assert snapshot_ref() is None
    assert peak < 16 * MIB
    assert current < 8 * MIB
