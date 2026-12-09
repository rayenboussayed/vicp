"""Performance budgets for the newest parity modules.

Budgets are generous upper bounds, not targets: each one leaves a wide margin over what the code
costs on a modest CPU-only machine, so it only fails when a change makes the work pathologically
slower (an accidental O(n^2) loop, a per-call re-parse, a whole-file read, a cache that never
hits). Every measurement is the best of a few runs, so a noisy neighbour on a shared box cannot
fail the suite.

Every API from the candidate list is present in this codebase, so nothing was dropped:
``frame_protocol.parse_page_protocol``/``frame_requests``, ``compound.flatten``,
``css_transform.placement``/``to_style``, ``svg_scene.SubtreeCache.render``,
``duration.resolve``, ``waveform.from_samples``, ``film_html.apply_overrides`` and
``subtitle_sync.parse_vtt``.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import pytest

FILM_HTML = """<!doctype html>
<html>
  <head>
    <script>
      window.film = { width: 1920, height: 1080, duration: 2.5, ready: true };
    </script>
  </head>
  <body></body>
</html>
"""


def best_of(n: int, fn: Callable[[], Any]) -> float:
    """Return the fastest of ``n`` runs of ``fn``, in seconds (same helper as tests/perf/test_budgets.py)."""
    times: list[float] = []
    for _ in range(n):
        began = time.perf_counter()
        fn()
        times.append(time.perf_counter() - began)
    return min(times)


def _inner_timeline(layer_count: int) -> Any:
    """A Timeline of ``layer_count`` colour layers with keyframes and enter motions."""
    from vicp.schemas import Timeline

    layers: list[dict[str, object]] = []
    for index in range(layer_count):
        layers.append(
            {
                "id": f"inner-{index:02d}",
                "start_f": 10 * index,
                "end_f": 10 * index + 50,
                "z": index,
                "source": {"kind": "color", "color": f"#10{index % 100:02d}18"},
                "keyframes": [{"f": 5, "x": 0.4}, {"f": 20, "x": 0.6, "opacity": 0.5}],
                "enter": {"type": "fade", "frames": 12},
            }
        )
    return Timeline.model_validate({"fps": 30, "width": 1920, "height": 1080, "duration_f": 600, "layers": layers})


@pytest.mark.perf
def test_frame_protocol_parse_and_requests_1000_calls_budget() -> None:
    from vicp.core.frame_protocol import frame_requests, parse_page_protocol

    def work() -> None:
        for _ in range(1000):
            page = parse_page_protocol(FILM_HTML)
            assert page.width == 1920 and page.height == 1080 and page.ready
            requests = frame_requests(page.duration_s, 30.0)
            assert len(requests) == 75
            assert requests[0].t == 0.0 and requests[-1].index == 74

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_compound_flatten_50_layer_inner_timeline_100_calls_budget() -> None:
    from vicp.core.compound import NestedLayer, flatten
    from vicp.schemas import Timeline

    outer = Timeline.model_validate(
        {
            "fps": 30,
            "width": 1920,
            "height": 1080,
            "duration_f": 1200,
            "layers": [
                {"id": "base", "start_f": 0, "end_f": 1200, "source": {"kind": "color", "color": "#000000"}},
                {"id": "top", "start_f": 30, "end_f": 90, "source": {"kind": "color", "color": "#ffffff"}},
            ],
        }
    )
    nested = [NestedLayer(outer_id="nest", inner_timeline=_inner_timeline(50), at_f=60, duration_f=None, speed=1.0)]

    def work() -> None:
        for _ in range(100):
            flat = flatten(outer, nested)
            assert len(flat.layers) == 52
            assert flat.layers[2].id == "nest/inner-00"
            assert flat.layers[2].start_f == 60

    assert best_of(3, work) < 2.0


@pytest.mark.perf
def test_css_transform_placement_and_style_1000_calls_budget() -> None:
    from vicp.core.css_transform import placement, to_style

    def work() -> None:
        for _ in range(1000):
            css = placement(
                0.125, 0.25, 0.5, 0.25, frame_w=1920, frame_h=1080, rotate=15.0, z=10.0, rx=5.0, ry=-5.0, opacity=0.9
            )
            style = to_style(css)
            assert "left: 240px" in style and "top: 270px" in style
            assert "rotate(15deg)" in style and "perspective: 1000px" in style

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_svg_scene_subtree_cache_mixed_tree_1000_calls_budget() -> None:
    from vicp.core.svg_scene import SubtreeCache, group, rect, svg, text

    # The dynamic text (and so every ancestor) is never cached; the static groups are.
    tree = svg(
        1920,
        1080,
        [
            group([rect(index, index, 10, 10) for index in range(10)] + [text(10, 20, "frame {frame}")]),
            group([rect(20, 20, 30, 30), text(5, 5, "static label")]),
        ],
    )
    cache = SubtreeCache()

    def work() -> None:
        for _ in range(1000):
            markup = cache.render(tree)
            assert "{frame}" in markup and "static label" in markup

    assert best_of(3, work) < 1.0
    stats = cache.stats()
    assert stats.cache_misses >= 1 and stats.cache_hits >= 1000


@pytest.mark.perf
def test_duration_resolve_every_kind_1000_calls_budget() -> None:
    from vicp.core.duration import auto, frames, from_audio, from_video, resolve, seconds

    durations = [seconds(2.5), frames(90, 30), from_audio(12.0), from_video(8.0), auto()]
    seen: set[str] = set()

    def work() -> None:
        for index in range(1000):
            duration = durations[index % len(durations)]
            seen.add(duration.kind)
            value = resolve(duration, fps=30, audio_s=12.0, video_s=8.0, scene_total_s=30.0)
            assert value > 0.0

    assert best_of(3, work) < 1.0
    assert seen == {"seconds", "frames", "from_audio", "from_video", "auto"}


@pytest.mark.perf
def test_waveform_from_samples_10k_samples_1000_calls_budget() -> None:
    from vicp.core.waveform import from_samples

    samples = [((index * 37) % 2001) - 1000 for index in range(10_000)]

    def work() -> None:
        for _ in range(1000):
            peaks = from_samples(samples, buckets=100)
            assert peaks.buckets == 100
            assert len(peaks.min_values) == 100 and len(peaks.max_values) == 100

    assert best_of(3, work) < 2.0


@pytest.mark.perf
def test_film_html_apply_overrides_1000_calls_budget() -> None:
    from vicp.core.film_html import apply_overrides

    document = "<!doctype html>\n<html>\n<head>\n<title>film</title>\n</head>\n<body><p>stage</p></body>\n</html>\n"

    def work() -> None:
        current = document
        for index in range(1000):
            current = apply_overrides(current, {"edits": {f"clip-{index % 5}": {"x": index, "scale": 1.5}}})
        assert current.count("clip-4") == 1
        assert '"x": 999' in current

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_subtitle_sync_parse_vtt_100_cues_1000_calls_budget() -> None:
    from vicp.core.subtitle_sync import Cue, parse_vtt, to_vtt

    vtt = to_vtt([Cue(2.0 * index, 2.0 * index + 1.5, f"line {index} spoken here") for index in range(100)])

    def work() -> None:
        for _ in range(1000):
            cues = parse_vtt(vtt)
            assert len(cues) == 100
            assert cues[0].start_s == 0.0 and cues[-1].end_s == 199.5

    assert best_of(3, work) < 2.0
