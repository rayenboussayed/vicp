"""Memory smoke tests for modules no other ``test_memory*.py`` covers yet.

Same style as ``test_memory_recent.py``: a warm-up call so module imports and shared
caches are not counted as growth, then ``tracemalloc`` over a repeated loop, plus a
weakref where retention is the risk. Bounds are deliberately generous (whole
mebibytes, never absolute allocation counts) - these tests catch leaks and
unbounded growth, they do not measure exact allocations.

The originally suggested ``film.parser``, ``video_spec``, ``interchange`` and
``subtitle_sync`` APIs are left out because those modules are already covered by
another ``test_memory*.py``. This file covers ``film.fragments``
(``parse_fragment``), ``css_transform`` (``apply_to_clip_html``), ``compound``
(``map_time`` + ``validate``), ``duration`` (``AudioTimestamp`` +
``resolve_ts``), ``frame_protocol`` (``host_clock_prelude``), ``approval_gate``
(``enforce_approval``) and ``scene_components`` (``text_card``).
"""

from __future__ import annotations

import gc
import tracemalloc
import weakref

MIB = 1024 * 1024


def test_film_fragment_parse_does_not_grow_memory() -> None:
    from vicp.core.film.fragments import parse_fragment

    base, fragment = parse_fragment("clip.mp4#t=1.5,3.25&track=2")  # warm-up: urlparse tables
    assert base == "clip.mp4" and fragment.start == 1.5 and fragment.end == 3.25 and fragment.track == 2

    # Nothing at module level may keep a parsed fragment alive once the caller drops it.
    _, probe = parse_fragment("clip.mp4#t=0,1")
    fragment_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for _ in range(2000):
        base, fragment = parse_fragment("clip.mp4#t=1.5,3.25&track=2")
        assert base == "clip.mp4" and fragment.duration() == 1.75
    _, peak = tracemalloc.get_traced_memory()
    del base, fragment
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert fragment_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_css_transform_apply_does_not_grow_memory() -> None:
    from vicp.core.css_transform import CssPlacement, apply_to_clip_html, validate

    placement = CssPlacement(
        left="10px",
        top="20px",
        width="300px",
        height="200px",
        rotate="5deg",
        z=10.0,
        rx=2.0,
        ry=3.0,
        opacity=0.9,
    )
    assert "<video" in apply_to_clip_html('<video src="a.mp4"></video>', placement)  # warm-up: regex compile
    assert validate(placement) == []

    tracemalloc.start()
    for index in range(2000):
        styled = apply_to_clip_html(f'<video src="clip-{index}.mp4"></video>', placement)
        assert styled.startswith("<video") and 'style="' in styled
        assert validate(placement) == []
    _, peak = tracemalloc.get_traced_memory()
    del styled
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_compound_map_time_does_not_grow_memory() -> None:
    from vicp.core.compound import NestedLayer, map_time, validate
    from vicp.core.schemas import Timeline

    outer = Timeline(duration_f=120)
    inner = Timeline(duration_f=60)
    nested = NestedLayer(outer_id="nest", inner_timeline=inner, at_f=10, duration_f=40, speed=2.0)
    assert map_time(nested, 12) == 4  # warm-up: math and dataclass fields
    assert validate([nested], outer) == []

    # Nothing at module level may keep a nest alive once the caller drops it.
    probe = NestedLayer(outer_id="probe", inner_timeline=inner, at_f=0, duration_f=None)
    nested_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(5000):
        mapped = map_time(nested, 10 + index % 40)
        assert mapped is None or 0 <= mapped < 60
        assert validate([nested], outer) == []
    _, peak = tracemalloc.get_traced_memory()
    del mapped
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert nested_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_audio_timestamp_resolve_does_not_grow_memory() -> None:
    from vicp.core.duration import AudioTimestamp, resolve_ts

    stamp = AudioTimestamp(kind="frame", value=90.0)
    assert resolve_ts(stamp, fps=30.0) == 3.0  # warm-up: float division paths
    assert resolve_ts(AudioTimestamp(kind="eof", value=0.0), fps=30.0, audio_duration_s=12.5) == 12.5

    # Nothing at module level may keep a timestamp alive once the caller drops it.
    probe = AudioTimestamp(kind="time", value=1.0)
    stamp_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(5000):
        stamp = AudioTimestamp(kind="frame", value=float(index))
        assert resolve_ts(stamp, fps=25.0) == index / 25
        assert resolve_ts(AudioTimestamp(kind="second", value=1.5), fps=25.0) == 1.5
    _, peak = tracemalloc.get_traced_memory()
    del stamp
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert stamp_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_frame_protocol_prelude_does_not_grow_memory() -> None:
    from vicp.core.frame_protocol import host_clock_prelude

    prelude = host_clock_prelude()  # warm-up: string constants
    assert "FILM_CLOCK" in prelude and "clock.set" in prelude

    tracemalloc.start()
    for _ in range(5000):
        prelude = host_clock_prelude()
        assert "FILM_CLOCK" in prelude
    _, peak = tracemalloc.get_traced_memory()
    del prelude
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_approval_gate_enforce_does_not_grow_memory() -> None:
    from vicp.core.approval_gate import enforce_approval

    stage = {"status": "completed", "approved": False}
    assert enforce_approval(stage, human_gate=False).allowed  # warm-up: dataclass defaults
    assert not enforce_approval(stage, human_gate=True).allowed

    # Nothing at module level may keep a decision alive once the caller drops it.
    probe = enforce_approval(stage, human_gate=True)
    decision_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for _ in range(5000):
        decision = enforce_approval(stage, human_gate=True)
        assert not decision.allowed and decision.reason
        assert enforce_approval({"status": "completed", "approved": True}, human_gate=True).allowed
    _, peak = tracemalloc.get_traced_memory()
    del decision
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert decision_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_scene_components_text_card_does_not_grow_memory() -> None:
    from vicp.core.scene_components import text_card

    node = text_card("Title", "Subtitle")  # warm-up: layout helpers
    assert node.tag == "svg" and node.children

    # Nothing at module level may keep a built scene node alive once the caller drops it.
    probe = text_card("probe")
    node_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for _ in range(2000):
        node = text_card("Memory check", "bounded", width=1080, height=1920)
        assert node.tag == "svg" and len(node.children) > 1
    _, peak = tracemalloc.get_traced_memory()
    del node
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert node_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB
