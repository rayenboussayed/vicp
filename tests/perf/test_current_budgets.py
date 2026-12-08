"""Performance budgets for the newest modules not covered by the other perf suites.

Budgets are generous upper bounds, not targets: each one leaves a wide margin over what the code
costs on a modest CPU-only machine, so it only fails when a change makes the work pathologically
slower (an accidental O(n^2) loop, a per-call re-parse, a whole-file read, ...). Every measurement
is the best of a few runs, so a noisy neighbour on a shared box cannot fail the suite.

Every API from the candidate list exists in this codebase, so nothing was dropped:
``interchange.from_edl``/``from_fcpxml``, ``text_layout.layout_block``,
``keyframes.TimelineBuilder``, ``scene_graph.render_scenes``, ``media_dir.embed_markup``,
``volume.gain_curve``, ``color.Color.lerp``/``to_hex`` and ``spectrum.to_svg``.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import pytest
from PIL import Image

from vicp.core.schemas import Timeline

EDL_TWO_EVENTS = """TITLE: demo
FCM: NON-DROP FRAME
001  AX       V     C        00:00:02:00 00:00:04:00 00:00:00:00 00:00:02:00
* FROM CLIP NAME: intro.mp4
002  AX       V     C        00:00:01:00 00:00:02:00 00:00:02:00 00:00:03:00
* FROM CLIP NAME: outro.mp4
"""

FCPXML_TWO_CLIPS = """<?xml version="1.0" encoding="UTF-8"?>
<fcpxml version="1.10">
  <resources>
    <format id="r1" name="FFVideoFormat1080p30" frameDuration="100/3000s" width="1920" height="1080"/>
    <asset id="r2" name="intro.mp4" start="0s" duration="6000/3000s" hasVideo="1" format="r1"/>
    <asset id="r3" name="outro.mp4" start="0s" duration="3000/3000s" hasVideo="1" format="r1">
      <media-rep kind="original-media" src="file:///media/outro.mp4"/>
    </asset>
  </resources>
  <library>
    <event name="demo">
      <project name="demo">
        <sequence format="r1" duration="9000/3000s" tcStart="0s" tcFormat="NDF">
          <spine>
            <asset-clip ref="r2" offset="0s" start="0s" duration="3000/3000s" name="intro.mp4"/>
            <asset-clip ref="r3" offset="3000/3000s" start="1500/3000s" duration="3000/3000s" name="outro.mp4"/>
          </spine>
        </sequence>
      </project>
    </event>
  </library>
</fcpxml>
"""


def best_of(n: int, fn: Callable[[], Any]) -> float:
    """Return the fastest of ``n`` runs of ``fn``, in seconds (same helper as tests/perf/test_budgets.py)."""
    times: list[float] = []
    for _ in range(n):
        began = time.perf_counter()
        fn()
        times.append(time.perf_counter() - began)
    return min(times)


@pytest.mark.perf
def test_interchange_from_edl_and_from_fcpxml_100_calls_budget() -> None:
    from vicp.core.interchange import from_edl, from_fcpxml

    def work() -> None:
        for _ in range(50):
            edl = from_edl(EDL_TWO_EVENTS)
            fcpxml = from_fcpxml(FCPXML_TWO_CLIPS)
        assert [layer.id for layer in edl.layers] == ["intro.mp4", "outro.mp4"]
        assert len(fcpxml.layers) == 2
        assert edl.duration_f == 90 and fcpxml.duration_f == 90

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_text_layout_layout_block_1000_calls_budget() -> None:
    from vicp.core.text_layout import FontQuery, TextAlign, layout_block

    font = FontQuery("Sans", 16)
    text = "The quick brown fox jumps over the lazy dog. " * 4

    def work() -> None:
        for _ in range(1000):
            block = layout_block(text, 320, font, align=TextAlign.JUSTIFY)
        assert block.line_count > 1
        assert block.width <= 320

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_keyframes_timeline_builder_1000_builds_budget() -> None:
    from vicp.core.keyframes import TimelineBuilder

    def work() -> None:
        for _ in range(1000):
            tracks = (
                TimelineBuilder()
                .at(0.0, duration=1.0)
                .animate("x", 0.0, 100.0, easing="ease_out")
                .animate("opacity", 0.0, 1.0)
                .at(1.0)
                .loop("y", [0.0, 10.0, 0.0, 10.0], period=1.0)
                .build()
            )
        assert sorted(tracks) == ["opacity", "x", "y"]
        assert [keyframe.value for keyframe in tracks["x"].keyframes] == [0.0, 100.0]

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_scene_graph_render_scenes_with_fake_compositor_50_runs_budget() -> None:
    from vicp.core.scene_graph import plan_scenes, render_scenes

    class FakeCompositor:
        """Duck-typed compositor: a real timeline and solid-colour 8x8 frames."""

        def __init__(self, tl: Timeline, colors: list[str]) -> None:
            self.tl = tl
            self.colors = colors
            self.calls = 0

        def frame(self, f: int) -> Image.Image:
            self.calls += 1
            return Image.new("RGB", (8, 8), self.colors[f % len(self.colors)])

    tl = Timeline(fps=10, duration_f=30)
    plan = plan_scenes([2.0, 2.0], overlap_s=1.0)  # 30 frames, 10 of them cross-faded
    colors = ["#ff0000"] * 20 + ["#0000ff"] * 20

    def work() -> None:
        for _ in range(50):
            frames = render_scenes(FakeCompositor(tl, colors), plan)
        assert len(frames) == 30

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_media_dir_embed_markup_1000_calls_budget() -> None:
    from vicp.core.media_dir import MediaEntry, embed_markup

    entries = [
        MediaEntry("fonts/Inter.ttf", "/media/fonts/Inter.ttf", "font", 1),
        MediaEntry("fonts/Inter-Bold.woff2", "/media/fonts/Inter-Bold.woff2", "font", 2),
        MediaEntry("fonts/Space Grotesk-Medium.otf", "/media/fonts/Space Grotesk-Medium.otf", "font", 3),
        MediaEntry("audio/voice.mp3", "/media/audio/voice.mp3", "audio", 4),
        MediaEntry("images/logo.PNG", "/media/images/logo.PNG", "image", 5),
    ]

    def work() -> None:
        for _ in range(1000):
            markup = embed_markup(entries)
        assert markup.count("@font-face") == 3
        assert 'data-kind="audio"' in markup

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_volume_gain_curve_1000_calls_on_10s_audio_budget() -> None:
    from vicp.core.volume import VolumePoint, gain_curve

    points = [
        VolumePoint(at_f=0, gain=0.0),
        VolumePoint(at_f=150, gain=1.0),
        VolumePoint(at_f=300, gain=0.5),
    ]
    sample_rate = 48000
    samples = 10 * sample_rate  # ten seconds of audio

    def work() -> None:
        for _ in range(1000):
            curve = gain_curve(points, samples, 30, sample_rate)
        assert curve.shape == (samples,)
        assert curve.dtype.name == "float32"

    assert best_of(3, work) < 2.0


@pytest.mark.perf
def test_color_lerp_and_to_hex_5000_calls_budget() -> None:
    from vicp.core.color import Color

    start = Color.from_hex("#ff0000")
    end = Color.from_hex("#0000ff")

    def work() -> None:
        for i in range(5000):
            hexed = start.lerp(end, (i % 100) / 99).to_hex()
        assert hexed == "#0000ff"

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_spectrum_to_svg_1000_frames_budget() -> None:
    from vicp.core.spectrum import SpectrumFrame, to_svg

    frame = SpectrumFrame(
        bars=[i / 32 for i in range(32)],
        freqs=[100.0 * (i + 1) for i in range(32)],
        rms=0.5,
        timestamp_s=0.0,
    )

    def work() -> None:
        for _ in range(1000):
            svg = to_svg(frame)
        assert svg.startswith("<svg") and svg.count("<rect") == 32

    assert best_of(3, work) < 1.0
