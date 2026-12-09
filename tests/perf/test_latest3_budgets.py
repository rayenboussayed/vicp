"""Performance budgets for the newest modules, third round.

Budgets are generous upper bounds, not targets: each one leaves a wide margin over what the code
costs on a modest CPU-only machine, so it only fails when a change makes the work pathologically
slower (an accidental O(n^2) loop, a per-call re-parse, a regex compiled inside the loop). Every
measurement is the best of a few runs, so a noisy neighbour on a shared box cannot fail the suite.

Coverage check before writing (grep over ``tests/perf`` for each name): ``film_html.film_to_timeline``,
``previewer`` prepared-scene seeks, ``checkpoint.CheckpointStore.list`` and
``editor_commands.by_category`` had no perf test of their own (``film_html`` is covered for
``apply_overrides``/``timeline_to_film_html``, ``previewer`` for prefetch and cache hits,
``checkpoint`` for ``advance``/``stage_policy``, ``editor_commands`` for ``search``).
``media.audio.mix`` is budgeted once in ``test_budgets.py``; here it pins the requested 20 calls on a
5 s clip (a 2 s budget: every call decodes the source again through ffmpeg). ``stock_fetch.search_all``
with the live gate off was already budgeted twice (``test_final_budgets.py``,
``test_newest2_budgets.py``) and is pinned again at the requested 1000 calls.
``scene_components.text_card`` and ``transcript.parse_transcript`` already had budgets inside mixed
tests; the ones here pin the exact volumes requested (1000 text-card calls, 1000 parses of a
20-cue document). Every API from the candidate list exists, so nothing was dropped.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from tests.conftest import FF, FP


def best_of(n: int, fn: Callable[[], Any]) -> float:
    """Return the fastest of ``n`` runs of ``fn``, in seconds (same helper as tests/perf/test_budgets.py)."""
    times: list[float] = []
    for _ in range(n):
        began = time.perf_counter()
        fn()
        times.append(time.perf_counter() - began)
    return min(times)


@pytest.mark.perf
def test_film_html_film_to_timeline_100_calls_budget() -> None:
    from vicp.core.film_html import film_to_timeline, timeline_to_film_html
    from vicp.core.schemas import AudioTrack, Layer, PageSource, TextSource, Timeline, VideoSource

    timeline = Timeline(
        fps=30,
        width=320,
        height=180,
        duration_f=150,
        layers=[
            Layer(id="intro", start_f=0, end_f=60, source=TextSource(text="welcome to the film")),
            Layer(id="shot", start_f=30, end_f=120, source=VideoSource(asset="clip.mp4", speed=1.5)),
            Layer(id="still", start_f=60, end_f=150, source=TextSource(text="a still frame")),
            Layer(id="page", start_f=90, end_f=150, source=PageSource(url="https://example.test/page")),
            Layer(id="outro", start_f=120, end_f=150, source=TextSource(text="that's all")),
        ],
        audio=[AudioTrack(asset="tone.wav", role="music", start_f=0, volume_db=-6)],
    )
    document = timeline_to_film_html(timeline, title="perf")

    def work() -> None:
        for _ in range(100):
            imported = film_to_timeline(document)
            assert len(imported.layers) == 6
            assert imported.duration_f == 150
            assert (imported.width, imported.height) == (320, 180)

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_media_audio_mix_5s_clip_20_calls_budget(media: dict[str, Path]) -> None:
    from vicp.media import audio
    from vicp.schemas import Timeline

    timeline = Timeline.model_validate(
        {
            "fps": 30,
            "width": 64,
            "height": 36,
            "duration_f": 150,
            "audio": [{"asset": "tone", "role": "music", "start_f": 0, "loop": True, "volume_db": -6}],
        }
    )
    tone = media["tone"]

    def resolve(ref: str) -> Path:
        assert ref == "tone"
        return tone

    def work() -> None:
        for _ in range(20):
            mixed = audio.mix(timeline, resolve, FF, FP)
            assert mixed.shape == (5 * 48_000, 2)
            assert mixed.any()

    assert best_of(3, work) < 2.0


@pytest.mark.perf
def test_previewer_prepared_scenes_100_seeks_budget() -> None:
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
            image = previewer.seek((index * 7) % 60)
            assert image.size == (8, 6)

    assert best_of(3, work) < 1.0
    assert previewer.stats()["prepared_scenes"] > 0


@pytest.mark.perf
def test_scene_components_text_card_1000_calls_budget() -> None:
    from vicp.core.scene_components import text_card

    def work() -> None:
        for index in range(1000):
            card = text_card(f"Frame {index}", "every frame is a pure function of time")
            assert card.tag == "svg"
            assert card.attrs["width"] == "1080" and card.attrs["height"] == "1920"
            assert len(card.children) == 4

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_stock_fetch_search_all_offline_1000_calls_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    from vicp.core.stock_fetch import live_enabled, search_all

    monkeypatch.delenv("VICP_STOCK_LIVE", raising=False)

    def work() -> None:
        for _ in range(1000):
            assert live_enabled() is False
            assert search_all("nebula") == []

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_transcript_parse_1000_calls_budget() -> None:
    from vicp.core.transcript import parse_transcript

    srt = "\n\n".join(
        f"{i + 1}\n00:00:{i % 60:02d},000 --> 00:00:{i % 60:02d},800\ncue {i} with a few words in it" for i in range(20)
    )

    def work() -> None:
        for _ in range(1000):
            cues = parse_transcript(srt)
            assert len(cues) == 20
            assert cues[0].start_s == 0.0 and cues[-1].end_s == pytest.approx(19.8)

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_checkpoint_list_5000_calls_budget(tmp_path: Path) -> None:
    from vicp.core.checkpoint import Checkpoint, CheckpointStore

    store = CheckpointStore(tmp_path / "checkpoints.json")
    for stage in ("script", "render", "review"):
        store.save(Checkpoint(stage=stage, data={"stage": stage}))

    def work() -> None:
        for _ in range(5000):
            items = store.list()
            assert [item.stage for item in items] == ["script", "render", "review"]

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_editor_commands_by_category_5000_calls_budget() -> None:
    from vicp.core.editor_commands import CATEGORIES, by_category

    def work() -> None:
        for index in range(5000):
            category = CATEGORIES[index % len(CATEGORIES)]
            commands = by_category(category)
            assert commands
            assert all(command.category == category for command in commands)

    assert best_of(3, work) < 1.0
