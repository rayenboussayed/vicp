"""Performance budgets for the newest modules, sixth round.

Budgets are generous upper bounds, not targets: each one leaves a wide margin over what the code
costs on a modest CPU-only machine, so it only fails when a change makes the work pathologically
slower (an accidental O(n^2) loop, a per-call re-parse, a regex compiled inside the loop, a
whole-file read per call). Every measurement is the best of a few runs, so a noisy neighbour on a
shared box cannot fail the suite.

Coverage check before writing (grep over ``tests/perf`` for each name):
``film_html.parse_css_rules`` is budgeted at 500 calls (``test_latest5_budgets.py``);
``film_html.film_to_timeline`` with a caption track at 100 calls (``test_latest4_budgets.py``,
where every call reads and parses the VTT file); ``metadata.build_metadata`` (the publish
metadata payload) at 2000 calls (``test_latest5_budgets.py``, also inside
``test_deep_budgets.py``); ``mcp_client.config_from_descriptor`` (the validating constructor of
``ConnectorConfig``) at 5000 calls (``test_latest5_budgets.py``). Each is pinned again here at the
requested volume. ``previewer.Previewer.prepare_under_pointer``, ``subtitle_sync.subtitle_phrase``,
``svg_scene.static_hash`` and ``editor_commands.validate_registry`` had no perf test of their own
(``previewer`` is covered for prefetch, cache hits and prepared scenes via ``seek``). Every API
from the candidate list exists, so nothing was dropped.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

FILM_CSS = """\
/* film stylesheet: a mix of supported and unsupported rules */
.clip { left: 0; top: 0; width: 640px; height: 360px; }
#hero, video.clip {
  left: 12.5px;
  transform: translate(4px, 8px) rotate(5deg) scale(1.5);
  opacity: 0.8 !important;
  color: red;
}
.text { display: none; }
section .clip { left: 99px; }
@media (max-width: 600px) { .clip { left: 1px; } }
.empty { color: red; }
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
def test_film_html_parse_css_rules_500_calls_budget() -> None:
    from vicp.core.film_html import parse_css_rules

    def work() -> None:
        for _ in range(500):
            rules = parse_css_rules(FILM_CSS)
            assert len(rules) == 4
            assert [rule.selector for rule in rules] == [".clip", "#hero", "video.clip", ".text"]
            assert rules[0].properties == {"left": "0", "top": "0", "width": "640px", "height": "360px"}
            assert rules[1].specificity == (1, 0, 0)
            assert rules[2].specificity == (0, 1, 1)
            assert rules[2].properties["opacity"] == "0.8"
            assert rules[3].properties == {"display": "none"}

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_film_html_caption_import_100_calls_budget(tmp_path: Path) -> None:
    from vicp.core.film_html import film_to_timeline

    vtt = tmp_path / "captions.vtt"
    cues = "\n\n".join(
        f"00:00:{index + 1:02d}.000 --> 00:00:{index + 1:02d}.500\ncaption line {index}" for index in range(12)
    )
    vtt.write_text(f"WEBVTT\n\n{cues}\n", encoding="utf-8")
    document = (
        '<!doctype html><html><head><meta name="viewport" content="width=320,height=180"></head><body>\n'
        '<div class="stage" data-duration="30" data-fps="30">\n'
        '<section data-track="visual">\n'
        f'<video src="clip.mp4" data-at="0" data-end="10"><track kind="captions" src="{vtt}"></video>\n'
        "</section>\n</div></body></html>\n"
    )

    def work() -> None:
        for _ in range(100):
            timeline = film_to_timeline(document)
            assert len(timeline.layers) == 13  # one video clip plus one layer per VTT cue
            assert timeline.layers[1].source.kind == "text"

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_publish_metadata_build_metadata_2000_calls_budget() -> None:
    from vicp.core.metadata import build_metadata

    topic = "How a tiny rendering engine keeps every frame deterministic"
    summary = (
        "A deterministic renderer treats each frame as a pure function of time. "
        "It caches fonts, measures text once and reuses the same timeline math for previews and exports."
    )

    def work() -> None:
        for _ in range(2000):
            meta = build_metadata(topic, summary, platform="youtube", max_tags=6)
            assert meta.title.startswith("How a tiny rendering engine")
            assert meta.description.startswith("A deterministic renderer")
            assert meta.hashtags == ["#youtube", "#video"]
            assert 0 < len(meta.tags) <= 6
            assert all(tag == tag.lower() for tag in meta.tags)

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_previewer_prepare_under_pointer_100_calls_budget() -> None:
    import numpy as np

    from vicp.core.previewer import Previewer, PreviewOptions
    from vicp.core.schemas import Timeline, TimelineScene

    class FakeCompositor:
        """Minimal compositor stand-in: solid frames tagged with the frame number."""

        def __init__(self, timeline: Timeline) -> None:
            self.tl = timeline

        def frame(self, f: int) -> Any:
            return np.full((6, 8, 3), f % 256, np.uint8)

    timeline = Timeline(
        fps=10,
        duration_f=60,
        scenes=[TimelineScene(0, 20, "a"), TimelineScene(20, 40, "b"), TimelineScene(40, 60, "c")],
    )
    previewer = Previewer(FakeCompositor(timeline), PreviewOptions(prefetch=8, cache_frames=16, prepared_scenes=1))

    def work() -> None:
        for index in range(100):
            previewer.prepare_under_pointer((index * 7) % 60)

    assert best_of(3, work) < 2.0
    assert previewer.stats()["prepared_scenes"] > 0


@pytest.mark.perf
def test_mcp_client_connector_config_validation_5000_calls_budget() -> None:
    from types import SimpleNamespace

    from vicp.server.mcp_client import DEFAULT_TIMEOUT_S, config_from_descriptor

    http_descriptor = {"name": "github", "target": "https://api.github.com/mcp", "args": ["-y", "server", ""]}
    stdio_descriptor = {"name": "local", "target": "npx", "command": "node", "args": ["-y", "server"]}
    object_descriptor = SimpleNamespace(name="remote", target="https://example.com/mcp", args=["--verbose"])

    def work() -> None:
        for _ in range(5000):
            config = config_from_descriptor(http_descriptor)
            assert config.transport == "http"
            assert config.url == "https://api.github.com/mcp" and config.command is None
            assert config.args == ["-y", "server"]
            assert config.timeout_s == DEFAULT_TIMEOUT_S
            local = config_from_descriptor(stdio_descriptor)
            assert local.transport == "stdio" and local.command == "node" and local.url is None
            remote = config_from_descriptor(object_descriptor)
            assert remote.transport == "http" and remote.url == "https://example.com/mcp"
            assert remote.args == ["--verbose"]
        with pytest.raises(ValueError, match="non-empty name"):
            config_from_descriptor({"name": "   "})

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_subtitle_sync_subtitle_phrase_5000_calls_budget() -> None:
    from vicp.core.subtitle_sync import Cue, subtitle_phrase

    cues = [Cue(2.0 * index, 2.0 * index + 1.8, f"line {index}") for index in range(100)]

    def work() -> None:
        for index in range(5000):
            anchor = index % 80
            phrase = subtitle_phrase(cues, 2.0 * anchor + 0.2, lookahead_s=2.5)
            assert phrase == f"line {anchor} line {anchor + 1}"

    assert best_of(3, work) < 1.0
    assert subtitle_phrase(cues, 1000.0) == ""


@pytest.mark.perf
def test_svg_scene_static_hash_5000_calls_budget() -> None:
    from vicp.core.svg_scene import circle, group, path, rect, static_hash, svg, text

    def build() -> Any:
        return svg(
            320,
            180,
            [
                group(
                    [
                        rect(0, 0, 320, 180, fill="#0b1020"),
                        circle(160, 90, 42, fill="#ffcc00"),
                        text(160, 100, "static frame", size=24, anchor="middle"),
                        path("M0 180 L160 40 L320 180", stroke="#ffffff", stroke_width=2),
                    ],
                    opacity=0.9,
                )
            ],
        )

    tree, twin = build(), build()
    changed = svg(320, 180, [rect(0, 0, 320, 180, fill="#0b1020")])

    def work() -> None:
        for _ in range(5000):
            digest = static_hash(tree)
            assert 0 <= digest < 2**64
            assert digest == static_hash(twin)

    assert best_of(3, work) < 1.0
    assert static_hash(tree) != static_hash(changed)
    with pytest.raises(ValueError, match="static"):
        static_hash(text(0, 0, "dynamic {t}"))


@pytest.mark.perf
def test_editor_commands_validate_registry_5000_calls_budget() -> None:
    from vicp.core.editor_commands import COMMANDS, validate_registry

    def work() -> None:
        for _ in range(5000):
            assert validate_registry() == []

    assert best_of(3, work) < 1.0
    assert len(COMMANDS) >= 12
