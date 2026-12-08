"""Memory smoke tests for modules with no memory coverage yet: bounded state, no retained payloads.

Same style as ``test_memory_current.py`` and ``test_memory_latest_modules.py``: a warm-up
call so module imports and shared caches are not counted as growth, then ``tracemalloc``
over a repeated loop, plus a weakref where retention is the risk. Bounds are deliberately
generous (whole mebibytes, never absolute allocation counts) - these tests catch leaks and
unbounded growth, they do not measure exact allocations.

Modules dropped from the candidate list because they are already covered:
``text_layout`` overflow modes (all three ``TextOverflow`` values, in
``test_memory_latest_modules.py``), the ``interchange`` ``from_fcpxml`` round-trip
(``test_memory_current.py``), the ``checkpoint`` advance history (``test_memory_newest.py``)
and ``storyboard_diff`` (``test_memory_core_extra.py``). ``plugin_runtime`` is the
``PluginRegistry`` over ``plugin_manifest`` entries - a different module from the
``vicp.core.plugins`` loader covered in ``test_memory_current.py``. ``transition_planner``,
``slideshow_risk``, ``script_check`` and ``keeps_changes_cost`` join because they had no
memory coverage either.
"""

from __future__ import annotations

import gc
import json
import tracemalloc
import weakref
from pathlib import Path

MIB = 1024 * 1024


def test_transform_anim_sampling_does_not_grow_memory() -> None:
    from vicp.core.schemas import Transform
    from vicp.core.transform_anim import from_keyframes, merge, sample, samples, to_dict

    data = {
        "x": [{"t": 0.0, "value": 0.1}, {"t": 1.0, "value": 0.9, "easing": "ease_in"}],
        "opacity": [{"t": 0.0, "value": 1.0}, {"t": 2.0, "value": 0.0}],
        "rotation": [{"t": 0.5, "value": 45.0}, {"t": 1.5, "value": 90.0}],
    }
    track = from_keyframes(data)
    assert len(samples(track, 1.0, fps=10)) == 10  # warm-up: interpolation and Transform validation
    assert to_dict(track)["x"]

    # Nothing at module level may keep a track alive once the caller drops it.
    probe = from_keyframes(data)
    track_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for i in range(2000):
        sampled = sample(track, (i % 50) / 25)
        assert 0.1 <= sampled.x <= 0.9
        merged = merge(sampled, Transform(x=0.5, opacity=0.5), (i % 11) / 10)
        assert 0.0 <= merged.opacity <= 1.0
        grid = samples(track, 0.5, fps=10)
        assert len(grid) == 5
    _, peak = tracemalloc.get_traced_memory()
    del sampled, merged, grid
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert track_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_timeline_waveform_build_does_not_grow_memory() -> None:
    from vicp.core.schemas import AudioTrack, Timeline
    from vicp.core.timeline_waveform import build_timeline_waveforms, merge, to_dict, to_svg_strip

    timeline = Timeline(
        duration_f=90,
        audio=[
            AudioTrack(asset="voice.wav", start_f=0, role="voice"),
            AudioTrack(asset="music.wav", start_f=30, role="music"),
            AudioTrack(asset="missing.wav", start_f=60),
        ],
    )
    samples_by_asset = {"voice.wav": [0.5, -0.25, 0.75, -0.5], "music.wav": [0.2, -0.1]}
    waveforms = build_timeline_waveforms(timeline, samples_by_asset, buckets=4)  # warm-up
    assert [w.track_id for w in waveforms] == ["audio-0", "audio-1"]
    assert to_svg_strip(waveforms).startswith("<svg")

    probe = build_timeline_waveforms(timeline, samples_by_asset, buckets=4)[0]
    waveform_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for i in range(2000):
        built = build_timeline_waveforms(timeline, samples_by_asset, buckets=2 + i % 7)
        assert len(built) == 2
        assert merge(built)
        assert to_dict(built[0])["track_id"] == "audio-0"
        strip = to_svg_strip(built, width=200 + i % 5, height=40)
        assert strip.endswith("</svg>")
    _, peak = tracemalloc.get_traced_memory()
    del built, strip
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert waveform_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_plugin_registry_reloads_do_not_retain_entries(tmp_path: Path) -> None:
    from vicp.core.plugin_runtime import PluginRegistry

    root = tmp_path / "plugins"
    for i in range(4):
        folder = root / f"plugin-{i}"
        folder.mkdir(parents=True)
        (folder / "plugin.json").write_text(
            json.dumps(
                {
                    "name": f"plugin-{i}",
                    "version": "1.0.0",
                    "kind": "editor",
                    "entry": "main.py",
                    "workbenches": [f"bench-{i}"],
                    "services": [{"name": f"svc-{i}", "kind": "speech"}],
                    "connectors": [f"conn-{i}"],
                }
            ),
            encoding="utf-8",
        )
        (folder / "main.py").write_text("def run(params):\n    return {'ok': True}\n", encoding="utf-8")

    registry = PluginRegistry(sandboxed=False)
    loaded = registry.load(str(root))  # warm-up: manifest parsing and direct imports
    assert len(loaded) == 4
    assert registry.summary() == {"workbench": 4, "service": 4, "connector": 4}
    del loaded

    # Every load replaces the previous registration; nothing may accumulate per load.
    refs: list[weakref.ReferenceType[object]] = []
    tracemalloc.start()
    for _ in range(200):
        reloaded = registry.load(str(root))
        assert len(reloaded) == 4
        refs.append(weakref.ref(reloaded[0]))
        del reloaded
    _, peak = tracemalloc.get_traced_memory()
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert registry.summary() == {"workbench": 4, "service": 4, "connector": 4}
    # 200 loads, one live registration per plugin: only the latest plugin-0 survives.
    assert sum(1 for ref in refs if ref() is not None) == 1
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_transition_planning_does_not_grow_memory() -> None:
    from vicp.core.transition_planner import by_name, plan_transitions, validate_choices

    shots = [
        {"id": "s1", "tags": ["intro"]},
        {"id": "s2", "tags": ["intro"]},
        {"id": "s3", "tags": ["chart"], "transition": "blur_dissolve"},
        {"id": "s4", "tags": ["outro"]},
    ]
    choices = plan_transitions(shots)  # warm-up: tag sorting and duration lookup
    assert validate_choices(choices) == []
    assert by_name("whip_pan") == "whip_pan"
    assert by_name("not-a-transition") == "crossfade"

    probe = plan_transitions(shots)
    choice_ref = weakref.ref(probe[0])
    del probe
    gc.collect()

    tracemalloc.start()
    for _ in range(2000):
        planned = plan_transitions(shots)
        assert len(planned) == 3
        assert validate_choices(planned) == []
    _, peak = tracemalloc.get_traced_memory()
    del planned
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert choice_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_slideshow_risk_scoring_does_not_grow_memory() -> None:
    from vicp.core.slideshow_risk import DIMS, score, to_dict, verdict_for

    dims = dict.fromkeys(DIMS, 0.2)
    assert verdict_for(0.2) == "strong"  # warm-up

    probe = score(dims)
    risk_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for i in range(2000):
        scored = score(dict.fromkeys(DIMS, (i % 10) / 10))
        assert 0.0 <= scored.total <= 1.0
        assert verdict_for(scored.total) == scored.verdict
        snapshot = to_dict(scored)
        assert set(snapshot) == {"dims", "total", "verdict"}
    _, peak = tracemalloc.get_traced_memory()
    del scored, snapshot
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert risk_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_script_check_does_not_grow_memory() -> None:
    from vicp.core.script_check import check_script, hook_score, reading_time

    lines = ["Why does your video leak memory?", "Here is the one line fix.", "Subscribe for more."]
    report = check_script(lines)  # warm-up: keyword sets and report construction
    assert report.has_hook

    probe = check_script(lines)
    report_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for i in range(2000):
        checked = check_script(lines, wpm=120.0 + i % 60)
        assert checked.word_count == 15
        assert 0.0 <= hook_score(lines[0]) <= 1.0
        assert reading_time(lines) > 0.0
    _, peak = tracemalloc.get_traced_memory()
    del checked
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert report_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_keeps_changes_cost_roundtrip_does_not_grow_memory() -> None:
    from vicp.core.keeps_changes_cost import build, from_dict, to_dict, validate

    keeps = ["story beat 1", "voice-over style", "colour palette"]
    changes = ["tighter pacing", "new b-roll"]
    summary = build(keeps, changes, 12.5, 45.0, look="warm documentary")
    assert validate(summary) == []  # warm-up

    probe = build(keeps, changes, 12.5, 45.0)
    cost_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for i in range(2000):
        built = build(keeps, changes, 5.0 + i % 7, 30.0 + i % 20, look=f"look-{i}")
        assert validate(built) == []
        payload = to_dict(built)
        restored = from_dict(payload)
        assert restored.keeps == built.keeps
    _, peak = tracemalloc.get_traced_memory()
    del payload, restored
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert cost_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB
