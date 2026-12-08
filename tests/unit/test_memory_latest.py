"""Memory smoke tests for the latest uncovered modules: bounded state, no retained payloads.

Same style as ``test_memory_newest.py`` and ``test_memory_extra_modules.py``: a
warm-up call so module imports and shared caches are not counted as growth, then
``tracemalloc`` over a repeated loop, plus a weakref where retention is the risk.
Bounds are deliberately generous (whole mebibytes, never absolute allocation
counts) - these tests catch leaks and unbounded growth, they do not measure
exact allocations.

Modules already exercised by the other memory files are skipped on purpose:
``storyboard_diff`` (``test_memory_core_extra.py``) and ``duration`` /
``frame_protocol`` (``test_phase3_memory.py``). ``corpus``, ``color``,
``film_html``, ``determinism``, ``caption_edit`` and ``source_media`` have no
memory coverage yet.
"""

from __future__ import annotations

import gc
import tracemalloc
import weakref
from pathlib import Path

from PIL import Image

MIB = 1024 * 1024


class _FakeEmbedder:
    """Deterministic stand-in for the CLIP embedder: a small fixed vector per text."""

    def embed_text(self, text: str) -> list[float]:
        from vicp.core.corpus.embedder import normalize

        return normalize([float(len(text) % 7 + 1), 1.0, 0.5])

    def embed_image(self, path: str) -> list[float]:
        return self.embed_text(path)


def test_corpus_build_and_search_does_not_grow_memory() -> None:
    from vicp.core.corpus import CorpusClip
    from vicp.core.corpus.search import CorpusIndex

    embedder = _FakeEmbedder()
    clips = [CorpusClip(source="pexels", url=f"clip-{i}", tags=[f"tag-{i % 10}"]) for i in range(20)]
    index = CorpusIndex()
    index.build(clips, embedder=embedder)
    assert index.search("tag-1", k=5, embedder=embedder)  # warm-up

    # Nothing at module level may keep an index alive once the caller drops it.
    probe = CorpusIndex()
    probe.build(clips, embedder=embedder)
    index_ref = weakref.ref(probe)
    del probe

    tracemalloc.start()
    for i in range(1000):
        built = CorpusIndex()
        built.build(clips, embedder=embedder)
        hits = built.search(f"tag-{i % 10}", k=5, embedder=embedder)
        assert len(hits) == 5
    _, peak = tracemalloc.get_traced_memory()
    del built, hits
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert index_ref() is None
    assert peak < 20 * MIB
    assert current < 20 * MIB


def test_color_lerp_and_hex_do_not_grow_memory() -> None:
    from vicp.core.color import Color

    start = Color.from_hex("#ff8000")
    end = Color.from_hex("#00a0ff")
    start.lerp(end, 0.5)  # warm-up

    tracemalloc.start()
    for i in range(5000):
        blended = start.lerp(end, (i % 100) / 100)
        text = blended.to_hex(include_alpha=bool(i % 2))
        assert len(text) in (7, 9)
    _, peak = tracemalloc.get_traced_memory()
    del blended, text
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 5 * MIB
    assert current < 5 * MIB


def _small_timeline() -> object:
    """A Timeline with a video, a placed image and a text layer."""
    from vicp.core.schemas import ImageSource, Layer, TextSource, Timeline, Transform, VideoSource

    return Timeline(
        fps=30,
        width=320,
        height=180,
        duration_f=90,
        layers=[
            Layer(id="vid", start_f=0, end_f=45, source=VideoSource(asset="v.mp4", speed=2.0)),
            Layer(
                id="img",
                start_f=15,
                end_f=60,
                source=ImageSource(asset="i.png"),
                transform=Transform(x=0.1, y=0.2, width=0.5, height=0.4),
            ),
            Layer(id="txt", start_f=30, end_f=90, source=TextSource(text="Hello & <world>")),
        ],
    )


def test_film_html_roundtrip_does_not_grow_memory() -> None:
    from vicp.core.film_html import film_to_timeline, timeline_to_film_html

    timeline = _small_timeline()
    film_to_timeline(timeline_to_film_html(timeline))  # warm-up

    tracemalloc.start()
    for _ in range(1000):
        imported = film_to_timeline(timeline_to_film_html(timeline))
        assert len(imported.layers) == 3
    _, peak = tracemalloc.get_traced_memory()
    del imported
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 20 * MIB
    assert current < 20 * MIB


def test_compare_runs_does_not_grow_memory(tmp_path: Path) -> None:
    from vicp.core.determinism import compare_runs, to_dict

    first: list[str] = []
    second: list[str] = []
    for i in range(4):
        for run, bucket in ((0, first), (1, second)):
            path = tmp_path / f"run{run}" / f"frame_{i:04d}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (4, 3), (i * 10, 20, 30)).save(path)
            bucket.append(str(path))
    compare_runs(first, second)  # warm-up

    tracemalloc.start()
    for _ in range(200):
        report = compare_runs(first, second)
        assert report.ok
        data = to_dict(report)
        assert data["checked"] == 4
    _, peak = tracemalloc.get_traced_memory()
    del report, data
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 20 * MIB
    assert current < 20 * MIB


def test_caption_edit_split_merge_does_not_grow_memory() -> None:
    from vicp.core.caption_edit import merge, split, to_srt
    from vicp.core.subtitle_sync import Cue

    cue = Cue(0.0, 4.0, "one two three four five six")
    split(cue, 2.0)  # warm-up

    tracemalloc.start()
    for i in range(2000):
        pieces = split(cue, 0.5 + (i % 30) / 10)
        joined = merge(pieces, max_gap_s=0.5)
        text = to_srt(joined)
        assert text
    _, peak = tracemalloc.get_traced_memory()
    del pieces, joined, text
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 5 * MIB
    assert current < 5 * MIB


def test_source_media_planning_does_not_grow_memory() -> None:
    from vicp.core.source_media import planning_implications

    facts: dict[str, object] = {
        "path": "clip.mp4",
        "ok": True,
        "duration_s": 120.0,
        "size_bytes": 1024,
        "format": "mov,mp4",
        "video": {"width": 3840, "height": 2160, "codec": "h264", "fps": "30/1"},
        "audio": {"codec": "aac", "channels": 2, "sample_rate": "48000"},
    }
    planning_implications(facts)  # warm-up

    tracemalloc.start()
    for i in range(2000):
        notes = planning_implications({**facts, "duration_s": float(i % 400)})
        assert isinstance(notes, list)
    _, peak = tracemalloc.get_traced_memory()
    del notes
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 5 * MIB
    assert current < 5 * MIB
