"""Memory smoke tests for the latest uncovered modules: bounded state, no retained payloads.

Same style as ``test_memory_latest.py`` and ``test_memory_server_latest.py``: a
warm-up call so module imports and shared caches are not counted as growth, then
``tracemalloc`` over a repeated loop, plus a weakref where retention is the risk.
Bounds are deliberately generous (whole mebibytes, never absolute allocation
counts) - these tests catch leaks and unbounded growth, they do not measure
exact allocations.

Modules dropped from the candidate list because they are already covered:
``svg_scene.SubtreeCache`` (``test_phase3_memory.py`` renders a static tree
repeatedly, so every pass after the first is a cache hit) and ``keyframes``
track lookup (also ``test_phase3_memory.py``; the ``TimelineBuilder`` covered
here is a different API). ``volume`` joins the set because it had no memory
coverage either. ``interchange`` is export-only (``to_edl`` / ``to_fcpxml``),
so its round-trip is export followed by ``validate_export``.
"""

from __future__ import annotations

import gc
import tracemalloc
import weakref
from typing import Any

from PIL import Image

MIB = 1024 * 1024


def test_interchange_export_roundtrip_does_not_grow_memory() -> None:
    from vicp.core.interchange import to_edl, to_fcpxml, validate_export
    from vicp.core.schemas import ImageSource, Layer, TextSource, Timeline, VideoSource

    timeline = Timeline(
        fps=30,
        width=320,
        height=180,
        duration_f=120,
        layers=[
            Layer(id="vid", start_f=0, end_f=60, source=VideoSource(asset="v.mp4", start_s=1.0)),
            Layer(id="img", start_f=30, end_f=90, source=ImageSource(asset="i.png")),
            Layer(id="txt", start_f=60, end_f=120, source=TextSource(text="Hello & <world>")),
        ],
    )
    assert validate_export(to_edl(timeline)) == []  # warm-up: ElementTree and the format helpers
    assert validate_export(to_fcpxml(timeline)) == []

    tracemalloc.start()
    for _ in range(1000):
        edl = to_edl(timeline)
        fcpxml = to_fcpxml(timeline)
        assert validate_export(edl) == []
        assert validate_export(fcpxml) == []
    _, peak = tracemalloc.get_traced_memory()
    del edl, fcpxml
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_text_layout_layout_block_does_not_grow_memory() -> None:
    from vicp.core.text_layout import FontQuery, TextAlign, TextOverflow, layout_block

    # No font path: the deterministic fallback metrics are used, no Pillow font is loaded.
    font = FontQuery(family="Sans", size=20)
    text = "the quick brown fox jumps over the lazy dog\nsecond paragraph with a few more words in it"
    aligns = (TextAlign.LEFT, TextAlign.CENTER, TextAlign.RIGHT, TextAlign.JUSTIFY)
    overflows = (TextOverflow.ELLIPSIS, TextOverflow.CLIP, TextOverflow.MARKER)
    layout_block(text, 240.0, font, align=TextAlign.JUSTIFY)  # warm-up

    tracemalloc.start()
    for i in range(2000):
        metrics = layout_block(
            text,
            120.0 + (i % 20) * 10,
            font,
            align=aligns[i % 4],
            overflow_mode=overflows[i % 3],
        )
        assert metrics.line_count >= 1
        assert metrics.width <= 120.0 + (i % 20) * 10
    _, peak = tracemalloc.get_traced_memory()
    del metrics
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_keyframes_timeline_builder_does_not_grow_memory() -> None:
    from vicp.core.keyframes import TimelineBuilder

    def build(i: int) -> dict[str, Any]:
        return (
            TimelineBuilder()
            .at(0.0, duration=1.0)
            .animate("x", 0.0, float(i % 10), easing="ease_in_out")
            .animate("opacity", 1.0, 0.0)
            .at(1.0, duration=0.5)
            .animate("x", float(i % 10), 0.0)
            .at(1.5)
            .loop("pulse", [0.0, 1.0, 0.5], period=1.5)
            .build()
        )

    # Nothing at module level may keep a built track alive once the caller drops it.
    probe = build(0)
    track_ref = weakref.ref(probe["x"])
    del probe
    gc.collect()

    tracemalloc.start()
    for i in range(2000):
        tracks = build(i)
        assert set(tracks) == {"x", "opacity", "pulse"}
    _, peak = tracemalloc.get_traced_memory()
    del tracks
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert track_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


class _FakeCompositor:
    """Duck-typed compositor: a real timeline and solid-colour frames."""

    def __init__(self, tl: Any, colors: list[tuple[int, int, int]]) -> None:
        self.tl = tl
        self.colors = colors
        self.calls = 0

    def frame(self, f: int) -> Image.Image:
        self.calls += 1
        return Image.new("RGB", (8, 8), self.colors[f % len(self.colors)])


def test_scene_graph_render_scenes_does_not_grow_memory() -> None:
    from vicp.core.scene_graph import plan_scenes, render_scenes
    from vicp.core.schemas import Timeline

    timeline = Timeline(fps=10, duration_f=50)
    plan = plan_scenes([2.0, 2.0, 1.0], overlap_s=0.5)  # 4 s with overlaps -> 40 frames
    colors = [(255, 0, 0), (0, 0, 255)]
    assert len(render_scenes(_FakeCompositor(timeline, colors), plan)) == 40  # warm-up

    tracemalloc.start()
    for _ in range(200):
        frames = render_scenes(_FakeCompositor(timeline, colors), plan)
        assert len(frames) == 40
        assert frames[0].size == (8, 8)
    _, peak = tracemalloc.get_traced_memory()
    del frames
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_media_dir_embed_markup_does_not_grow_memory() -> None:
    from vicp.core.media_dir import MediaEntry, embed_markup

    entries = [
        MediaEntry("fonts/Inter-Bold.ttf", "/m/fonts/Inter-Bold.ttf", "font", 1),
        MediaEntry("fonts/Inter-Italic.woff2", "/m/fonts/Inter-Italic.woff2", "font", 2),
        MediaEntry("images/a&b.png", "/m/images/a&b.png", "image", 3),
        MediaEntry("audio/voice.mp3", "/m/audio/voice.mp3", "audio", 4),
    ]
    assert "@font-face" in embed_markup(entries)  # warm-up

    tracemalloc.start()
    for _ in range(2000):
        markup = embed_markup(entries)
        assert "a&amp;b.png" in markup
    _, peak = tracemalloc.get_traced_memory()
    del markup
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_volume_gain_curve_does_not_grow_memory() -> None:
    from vicp.core.volume import VolumePoint, gain_at, gain_curve, validate_points

    points = [VolumePoint(i * 10, 0.2 + (i % 5) * 0.2) for i in range(8)]
    validate_points(points)
    gain_curve(points, 4800, fps=30, sample_rate=48000)  # warm-up: numpy interp setup

    tracemalloc.start()
    for i in range(2000):
        gain = gain_at(points, i % 90)
        curve = gain_curve(points, 4800, fps=30, sample_rate=48000)
        assert 0.0 <= gain <= 1.0
        assert curve.shape == (4800,)
    _, peak = tracemalloc.get_traced_memory()
    del curve
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 5 * MIB
