"""Memory/leak tests for further modules no other ``test_memory*.py`` covers.

Same style as ``test_memory_latest4.py``: a warm-up call so module imports and
shared caches are not counted as growth, then ``tracemalloc`` over a repeated
loop, plus a weakref where retention is the risk. Bounds are deliberately
generous (whole mebibytes, never absolute allocation counts) - these tests
catch leaks and unbounded growth, they do not measure exact allocations.

Each API was grepped across every ``test_memory*.py`` (and the older
``test_phase3_memory.py`` / ``test_server_memory.py``) first. Of the suggested
APIs, ``metadata.build_metadata``, ``chapters.build_chapters``,
``thumbnails.plan_thumbnail``, ``film.parser.parse_film``,
``editor_state.from_dict`` (``test_memory_final3.py``), ``plugin_runtime.load``
and ``publish_log`` (``test_phase3_memory.py``) are already covered by another
memory test, so they are left out. What remains here is uncovered: the
``mcp_client`` descriptor mapping, ``caption_edit`` operations beyond
``merge``/``split``/``to_srt``, ``text_layout`` breaking and fitting,
``keyframes`` easing helpers, ``sound_design`` cue planning, ``templates``
instantiation, ``duration`` arithmetic, ``analysis_tools`` statistics and
``media.text.is_rtl``.
"""

from __future__ import annotations

import gc
import tracemalloc
import weakref

MIB = 1024 * 1024


def test_mcp_client_descriptor_mapping_does_not_grow_memory() -> None:
    from vicp.server.mcp_client import DEFAULT_TIMEOUT_S, ConnectorConfig, config_from_descriptor

    assert config_from_descriptor({"name": "warm", "target": "npx"}).transport == "stdio"  # warm-up

    probe = config_from_descriptor({"name": "probe", "target": "https://example.com/mcp"})
    config_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(5000):
        remote = config_from_descriptor(
            {"name": f"remote-{index}", "target": f"https://example.com/{index}/mcp", "timeout_s": 5}
        )
        local = config_from_descriptor(
            {"name": f"local-{index}", "target": "npx", "args": ["-y", f"server-{index}", "one"]}
        )
        explicit = config_from_descriptor({"name": "explicit", "target": "", "command": "node"})
        assert remote.transport == "http" and remote.url == f"https://example.com/{index}/mcp"
        assert remote.command is None and remote.args == [] and remote.timeout_s == DEFAULT_TIMEOUT_S
        assert local.transport == "stdio" and local.command == "npx" and local.url is None
        assert local.args == ["-y", f"server-{index}", "one"]
        assert explicit.transport == "stdio" and explicit.command == "node"
        assert ConnectorConfig("direct", "http", url="https://x").timeout_s == DEFAULT_TIMEOUT_S
    _, peak = tracemalloc.get_traced_memory()
    del remote, local, explicit
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert config_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_caption_edit_operations_do_not_grow_memory() -> None:
    from vicp.core.caption_edit import fix_overlaps, retime, search_replace, shift
    from vicp.core.subtitle_sync import Cue

    cues = [Cue(0.0, 1.0, "hello world"), Cue(0.8, 2.0, "second line")]
    assert len(shift(cues, 0.5)) == 2  # warm-up

    probe = Cue(0.0, 1.0, "probe")
    cue_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(2000):
        batch = [
            Cue(index * 1.0 + step, index * 1.0 + step + 0.9, f"line {step} of {index}") for step in range(index % 6)
        ]
        shifted = shift(batch, 0.25 - index % 3)
        sped = retime(batch, 0.5 + index % 4)
        fixed = fix_overlaps(batch)
        edited = search_replace(batch, "line", "cue")
        assert len(shifted) == len(batch) == len(sped) == len(fixed) == len(edited)
        assert all(cue.start_s >= 0.0 for cue in shifted)
        assert all("line" not in cue.text for cue in edited)
        assert all(cue.end_s > cue.start_s for cue in fixed)
    _, peak = tracemalloc.get_traced_memory()
    del batch, shifted, sped, fixed, edited
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert cue_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_text_layout_breaking_and_fitting_do_not_grow_memory() -> None:
    from vicp.core.text_layout import FontQuery, break_lines, ellipsis, fit

    text = "the quick brown fox jumps over the lazy dog"
    assert break_lines(text, 120.0, FontQuery("sans", 24))  # warm-up

    probe = FontQuery("probe", 12)
    font_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(2000):
        query = FontQuery("sans", 16 + index % 24)
        lines = break_lines(text * (1 + index % 3), 80.0 + index % 200, query)
        shrunk = fit(text, 90.0 + index % 60, 40.0 + index % 60, query)
        cut = ellipsis(text * (1 + index % 2), 40.0 + index % 100, query)
        assert lines and all(isinstance(line, str) for line in lines)
        assert shrunk.size >= 8
        assert len(cut) <= len(text) * 2 + 1
    _, peak = tracemalloc.get_traced_memory()
    del query, lines, shrunk, cut
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert font_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_keyframes_easing_helpers_do_not_grow_memory() -> None:
    from vicp.core.keyframes import cubic_bezier, settle_time, spring

    ease = cubic_bezier(0.25, 0.1, 0.25, 1.0)
    assert ease(0.0) == 0.0 and ease(1.0) == 1.0  # warm-up

    probe = spring(1.0, 170.0, 26.0)
    spring_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(5000):
        curve = cubic_bezier(0.1 + (index % 5) / 10.0, float(index % 2), 0.2 + (index % 4) / 10.0, 1.0)
        settle = settle_time(1.0 + index % 3, 120.0 + index % 80, 10.0 + index % 30)
        bounce = spring(1.0 + index % 3, 120.0 + index % 80, 10.0 + index % 30)
        assert curve(0.0) == 0.0 and curve(1.0) == 1.0
        assert settle > 0.0
        assert bounce(0.0) == 0.0 and bounce(1.0) == 1.0
    _, peak = tracemalloc.get_traced_memory()
    del curve, settle, bounce, ease
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert spring_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_sound_design_cue_plan_does_not_grow_memory() -> None:
    from vicp.core.sound_design import cue_plan, list_packs

    assert "minimal" in list_packs()  # warm-up

    tracemalloc.start()
    for index in range(2000):
        events = [
            {"t": step * 0.4, "kind": ("whoosh", "impact", "click", "riser")[step % 4]} for step in range(index % 9)
        ]
        plan = cue_plan("minimal", events)
        assert len(plan) <= len(events)
        assert all({"t", "name", "gain_db"} == set(cue) for cue in plan)
        assert cue_plan("missing-pack", events) == []
        packs = list_packs()
        assert packs == sorted(packs) and "commercial" in packs
    _, peak = tracemalloc.get_traced_memory()
    del events, plan, packs
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_template_instantiation_does_not_grow_memory() -> None:
    from vicp.core.templates import instantiate, list_templates, required_roles

    fills = {"title": "T", "subtitle": "S", "logo": "L"}
    assert instantiate("intro_10s", fills)["filled"] == fills  # warm-up

    tracemalloc.start()
    for index in range(2000):
        names = list_templates()
        name = names[index % len(names)]
        roles = required_roles(name)
        values = {role: f"{role}-{index}" for role in roles}
        filled = instantiate(name, values)
        assert filled["name"] == name
        assert filled["filled"] == values
        assert list(dict.fromkeys(slot["role"] for slot in filled["slots"])) == roles
        assert all(slot["content"] == values[slot["role"]] for slot in filled["slots"])
    _, peak = tracemalloc.get_traced_memory()
    del names, name, roles, values, filled
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_duration_arithmetic_does_not_grow_memory() -> None:
    from vicp.core.duration import Duration, add, clamp_duration, sub, to_frames

    left = Duration("seconds", 10.0)
    assert add(left, left).value == 20.0  # warm-up

    probe = Duration("seconds", 1.0)
    duration_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(5000):
        a = Duration("seconds", float(index % 90))
        b = Duration(("seconds", "from_video", "auto")[index % 3], float(index % 40))
        total = add(a, b)
        delta = sub(a, b)
        frames = to_frames(a, 24.0 + index % 36)
        clamped = clamp_duration(float(index % 20), None if index % 2 else float(index % 20 + 10), 30.0)
        assert total.value == a.value + b.value
        assert delta.value == a.value - b.value
        assert frames >= 0
        assert 0.0 <= clamped <= 30.0
    _, peak = tracemalloc.get_traced_memory()
    del a, b, total, delta, frames, clamped, left
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert duration_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_analysis_tool_statistics_do_not_grow_memory() -> None:
    from vicp.core.analysis_tools import frame_sampler_plan, scene_summary, transcript_stats

    assert transcript_stats("Hello world. This is a test.")["word_count"] == 6  # warm-up

    tracemalloc.start()
    for index in range(2000):
        sample = "word " * (index % 20) + "end. " * (index % 3)
        stats = transcript_stats(sample)
        scenes = scene_summary([float(index % 7), (0.0, float(index % 5)), {"duration": float(index % 3)}])
        plan = frame_sampler_plan(1.0 + index % 30, 1 + index % 8)
        assert stats["word_count"] == len(sample.split())
        assert scenes["count"] == 3
        assert len(plan) == 1 + index % 8
        assert frame_sampler_plan(0.0, 5) == []
    _, peak = tracemalloc.get_traced_memory()
    del sample, stats, scenes, plan
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_text_direction_detection_does_not_grow_memory() -> None:
    from vicp.core.media.text import is_rtl

    assert is_rtl("مرحبا") and not is_rtl("hello")  # warm-up

    tracemalloc.start()
    for index in range(5000):
        sample = "hello " * (index % 4) + "مرحبا " * (index % 3)
        assert is_rtl(sample) is (index % 4 == 0 and index % 3 > 0)
        assert is_rtl("") is False
    _, peak = tracemalloc.get_traced_memory()
    del sample
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 5 * MIB
