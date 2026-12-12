"""CLIP corpus search with a deterministic fake embedder (no network, no weights)."""

from __future__ import annotations

import hashlib
import importlib.util
import math
from pathlib import Path

import pytest

from vicp.core.corpus import Corpus, CorpusClip
from vicp.core.corpus import search as search_module
from vicp.core.corpus.search import (
    CorpusIndex,
    Embedder,
    OpenClipEmbedder,
    _clip_available,
    cosine_similarity,
    default_embedder,
    normalize,
)

_DIM = 64


class FakeEmbedder:
    """Hash-based bag-of-tokens vectors; image bytes are decoded as text (the file's 'tags')."""

    def embed_text(self, text: str) -> list[float]:
        vector = [0.0] * _DIM
        for token in text.lower().split():
            bucket = int.from_bytes(hashlib.sha256(token.encode()).digest()[:8], "big") % _DIM
            vector[bucket] += 1.0
        return vector

    def embed_image(self, image: bytes | Path) -> list[float]:
        data = image.read_bytes() if isinstance(image, Path) else image
        return self.embed_text(data.decode("utf-8", errors="ignore"))


class CountingEmbedder(FakeEmbedder):
    def __init__(self) -> None:
        self.calls = 0

    def embed_text(self, text: str) -> list[float]:
        self.calls += 1
        return super().embed_text(text)


class FailingImageEmbedder(FakeEmbedder):
    def embed_image(self, image: bytes | Path) -> list[float]:
        raise RuntimeError("not an image")


class FailingBoomEmbedder(FakeEmbedder):
    def embed_text(self, text: str) -> list[float]:
        if "boom" in text.lower():
            raise RuntimeError("boom")
        return super().embed_text(text)


class ExplodingEmbedder(FakeEmbedder):
    def embed_text(self, text: str) -> list[float]:
        raise RuntimeError("embedder down")


class EmptyEmbedder(FakeEmbedder):
    def embed_text(self, text: str) -> list[float]:
        return []


def _urls(clips: list[CorpusClip]) -> list[str]:
    return [clip.url for clip in clips]


def _embedded_clip(url: str, tags: list[str]) -> CorpusClip:
    clip = CorpusClip(source="pexels", url=url, tags=list(tags))
    clip.embedding = normalize(FakeEmbedder().embed_text(" ".join(tags)))
    return clip


def test_normalize_scales_to_unit_vector() -> None:
    assert normalize([3.0, 4.0]) == pytest.approx([0.6, 0.8])
    assert normalize([1.0, 0.0]) == pytest.approx([1.0, 0.0])


def test_normalize_zero_and_empty_vectors() -> None:
    assert normalize([0.0, 0.0]) == [0.0, 0.0]
    assert normalize([]) == []


def test_cosine_similarity_known_values() -> None:
    assert cosine_similarity([1.0, 2.0], [2.0, 4.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(-1.0)


def test_cosine_similarity_zero_vectors_score_zero() -> None:
    assert cosine_similarity([0.0, 0.0], [1.0, 1.0]) == 0.0
    assert cosine_similarity([1.0, 1.0], [0.0, 0.0]) == 0.0
    assert cosine_similarity([], []) == 0.0


def test_cosine_similarity_mismatched_dimensions_raise() -> None:
    with pytest.raises(ValueError, match="dimensions differ"):
        cosine_similarity([1.0], [1.0, 2.0])


def test_clip_available_matches_find_spec() -> None:
    assert _clip_available() == (importlib.util.find_spec("open_clip") is not None)


def test_default_embedder_none_when_clip_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(search_module, "_clip_available", lambda: False)
    assert default_embedder() is None


def test_default_embedder_is_lazy_when_clip_available(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(search_module, "_clip_available", lambda: True)
    embedder = default_embedder()
    assert isinstance(embedder, OpenClipEmbedder)
    assert embedder._model is None


def test_build_populates_normalized_embeddings_via_constructor() -> None:
    embedder: Embedder = FakeEmbedder()
    clips = [
        CorpusClip(source="pexels", url="beach", tags=["sunny", "beach"]),
        CorpusClip(source="pexels", url="rain", tags=["rain", "city"]),
    ]
    idx = CorpusIndex(embedder=embedder)
    assert idx.build(clips) == 2
    assert idx.embedder is embedder
    assert idx._model is None
    for clip in clips:
        assert clip.embedding is not None
        assert math.sqrt(sum(value * value for value in clip.embedding)) == pytest.approx(1.0)
    assert clips[0].embedding != clips[1].embedding


def test_build_embedder_argument_is_stored() -> None:
    fake = FakeEmbedder()
    idx = CorpusIndex()
    assert idx.build([CorpusClip(source="pexels", url="rain", tags=["rain"])], embedder=fake) == 1
    assert idx.embedder is fake
    assert idx.corpus.clips[0].embedding is not None


def test_build_uses_default_embedder_when_available(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(search_module, "_clip_available", lambda: True)
    monkeypatch.setattr(search_module, "OpenClipEmbedder", FakeEmbedder)
    idx = CorpusIndex()
    idx.build([CorpusClip(source="pexels", url="rain", tags=["rain", "city"])])
    assert isinstance(idx.embedder, FakeEmbedder)
    assert idx.corpus.clips[0].embedding is not None


def test_build_text_embedding_uses_title_tags_then_url() -> None:
    fake = FakeEmbedder()
    titled = CorpusClip(source="pexels", url="remote", title="titleword", tags=["tagword"])
    untitled = CorpusClip(source="pexels", url="river")
    CorpusIndex(embedder=fake).build([titled, untitled])
    assert titled.embedding == normalize(fake.embed_text("titleword tagword"))
    assert untitled.embedding == normalize(fake.embed_text("river"))


def test_build_reuses_embeddings_for_unchanged_clips() -> None:
    embedder = CountingEmbedder()
    clips = [
        CorpusClip(source="pexels", url="rain", tags=["rain"]),
        CorpusClip(source="pexels", url="beach", tags=["beach"]),
    ]
    idx = CorpusIndex(embedder=embedder)
    idx.build(clips)
    assert embedder.calls == 2
    first = [clip.embedding for clip in clips]
    # Same content: no embedder call, vectors are reused.
    idx.build(clips)
    assert embedder.calls == 2
    assert [clip.embedding for clip in clips] == first
    # Changed tags invalidate only that clip.
    clips[0].tags = ["rain", "storm"]
    idx.build(clips)
    assert embedder.calls == 3
    assert clips[0].embedding != first[0]


def test_build_reembeds_when_a_local_file_changes(tmp_path: Path) -> None:
    frame = tmp_path / "frame.jpg"
    frame.write_bytes(b"rain")
    embedder = CountingEmbedder()
    clip = CorpusClip(source="local", url=str(frame), tags=["ignored"])
    idx = CorpusIndex(embedder=embedder)
    idx.build([clip])
    assert embedder.calls == 1
    idx.build([clip])
    assert embedder.calls == 1  # same file identity
    frame.write_bytes(b"rain city")  # size changes
    idx.build([clip])
    assert embedder.calls == 2


def test_embedding_key_round_trips() -> None:
    clip = CorpusClip(source="pexels", url="rain", tags=["rain"], embedding=[0.6, 0.8], embedding_key="text:rain")
    restored = CorpusClip.from_dict(clip.to_dict())
    assert restored.embedding_key == "text:rain" and restored.embedding == [0.6, 0.8]
    assert CorpusClip.from_dict({"source": "x", "url": "y"}).embedding_key is None  # old JSON


def test_search_ranks_rain_city_first() -> None:
    clips = [
        CorpusClip(source="pexels", url="beach", tags=["sunny", "beach"]),
        CorpusClip(source="pexels", url="storm", tags=["rain", "city"]),
        CorpusClip(source="pexels", url="snow", tags=["snow", "ocean"]),
    ]
    idx = CorpusIndex(embedder=FakeEmbedder())
    idx.build(clips)
    assert _urls(idx.search("rain city")) == ["storm", "beach", "snow"]


def test_search_k_truncation_and_zero_k() -> None:
    clips = [
        CorpusClip(source="pexels", url="beach", tags=["sunny", "beach"]),
        CorpusClip(source="pexels", url="storm", tags=["rain", "city"]),
        CorpusClip(source="pexels", url="snow", tags=["snow", "ocean"]),
    ]
    idx = CorpusIndex(embedder=FakeEmbedder())
    idx.build(clips)
    assert _urls(idx.search("rain city", k=2)) == ["storm", "beach"]
    assert idx.search("rain city", k=0) == []


def test_search_local_file_uses_image_embedding(tmp_path: Path) -> None:
    frame = tmp_path / "frame.jpg"
    frame.write_bytes(b"rain city")
    clips = [
        CorpusClip(source="pexels", url="beach", tags=["sunny", "beach"]),
        CorpusClip(source="local", url=str(frame), tags=["unrelated"]),
    ]
    idx = CorpusIndex(embedder=FakeEmbedder())
    idx.build(clips)
    assert _urls(idx.search("rain city")) == [str(frame), "beach"]


def test_build_image_failure_falls_back_to_text(tmp_path: Path) -> None:
    frame = tmp_path / "clip.mp4"
    frame.write_bytes(b"not an image")
    clip = CorpusClip(source="local", url=str(frame), tags=["rain", "city"])
    CorpusIndex(embedder=FailingImageEmbedder()).build([clip])
    assert clip.embedding == normalize(FakeEmbedder().embed_text("rain city"))


def test_build_text_failure_leaves_embedding_none() -> None:
    clips = [
        CorpusClip(source="pexels", url="boom", tags=["boom"]),
        CorpusClip(source="pexels", url="rain", tags=["rain"]),
    ]
    idx = CorpusIndex(embedder=FailingBoomEmbedder())
    assert idx.build(clips) == 2
    assert clips[0].embedding is None
    assert clips[1].embedding is not None


def test_search_mixed_embedded_first_then_keyword_hits() -> None:
    clips = [
        CorpusClip(source="pexels", url="keyword", tags=["rain city", "sunset"]),
        CorpusClip(source="pexels", url="beach", tags=["sunny", "beach"]),
        CorpusClip(source="pexels", url="storm", tags=["rain", "city"]),
    ]
    idx = CorpusIndex(embedder=FailingBoomEmbedder())
    idx.build(clips)
    clips[0].embedding = None
    clips[1].embedding = None
    assert _urls(idx.search("rain city")) == ["storm", "keyword"]


def test_search_mismatched_embedding_falls_to_keyword_pool() -> None:
    clips = [
        CorpusClip(source="pexels", url="odd", tags=["rain city"]),
        CorpusClip(source="pexels", url="storm", tags=["rain", "city"]),
    ]
    idx = CorpusIndex(embedder=FakeEmbedder())
    idx.build(clips)
    clips[0].embedding = [1.0, 2.0]
    assert _urls(idx.search("rain city")) == ["storm", "odd"]


def test_keyword_fallback_when_no_embedder_available(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(search_module, "_clip_available", lambda: False)
    clips = [
        CorpusClip(source="pexels", url="beach", tags=["sunny", "beach"]),
        CorpusClip(source="pexels", url="rain-a", tags=["rain"]),
        CorpusClip(source="pexels", url="rain-b", tags=["rain", "city"]),
    ]
    idx = CorpusIndex()
    idx.build(clips)
    assert all(clip.embedding is None for clip in clips)
    assert idx.embedder is None
    assert _urls(idx.search("rain")) == ["rain-a", "rain-b"]
    assert _urls(idx.search("rain", k=1)) == ["rain-a"]


def test_search_query_embed_failure_falls_back_to_keyword() -> None:
    clips = [
        _embedded_clip("beach", ["sunny", "beach"]),
        _embedded_clip("rain-a", ["rain", "city"]),
    ]
    idx = CorpusIndex(corpus=Corpus(clips=clips), embedder=ExplodingEmbedder())
    assert _urls(idx.search("rain")) == ["rain-a"]


def test_search_empty_query_embedding_falls_back_to_keyword() -> None:
    clips = [
        _embedded_clip("beach", ["sunny", "beach"]),
        _embedded_clip("rain-a", ["rain", "city"]),
    ]
    idx = CorpusIndex(corpus=Corpus(clips=clips), embedder=EmptyEmbedder())
    assert _urls(idx.search("")) == ["beach", "rain-a"]


def test_search_resolves_default_embedder_for_stored_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(search_module, "_clip_available", lambda: True)
    monkeypatch.setattr(search_module, "OpenClipEmbedder", FakeEmbedder)
    clips = [
        _embedded_clip("beach", ["sunny", "beach"]),
        _embedded_clip("storm", ["rain", "city"]),
    ]
    idx = CorpusIndex(corpus=Corpus(clips=clips))
    assert _urls(idx.search("rain city")) == ["storm", "beach"]
    assert isinstance(idx.embedder, FakeEmbedder)


def test_search_stored_embeddings_without_embedder_use_keyword(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(search_module, "_clip_available", lambda: False)
    clips = [
        _embedded_clip("beach", ["sunny", "beach"]),
        _embedded_clip("rain-a", ["rain", "city"]),
    ]
    idx = CorpusIndex(corpus=Corpus(clips=clips))
    assert _urls(idx.search("rain")) == ["rain-a"]


def test_to_json_from_json_round_trip_preserves_fields() -> None:
    clips = [
        CorpusClip(source="pexels", url="storm", duration=1.5, tags=["rain", "city"], title="stormfront"),
        CorpusClip(source="pexels", url="boom", duration=2.25, tags=["boom"]),
    ]
    idx = CorpusIndex(embedder=FailingBoomEmbedder())
    idx.build(clips)
    restored = CorpusIndex.from_json(idx.to_json())
    assert restored.embedder is None
    assert len(restored.corpus.clips) == 2
    first, second = restored.corpus.clips
    assert (first.source, first.url, first.duration, first.tags, first.title) == (
        "pexels",
        "storm",
        1.5,
        ["rain", "city"],
        "stormfront",
    )
    assert first.embedding == clips[0].embedding
    assert (second.duration, second.tags, second.embedding) == (2.25, ["boom"], None)


def test_from_json_with_embedder_reembeds_and_searches() -> None:
    clips = [
        CorpusClip(source="pexels", url="beach", tags=["sunny", "beach"]),
        CorpusClip(source="pexels", url="storm", tags=["rain", "city"]),
    ]
    idx = CorpusIndex(embedder=FakeEmbedder())
    idx.build(clips)
    restored = CorpusIndex.from_json(idx.to_json(), embedder=FakeEmbedder())
    assert _urls(restored.search("rain city")) == ["storm", "beach"]
    assert restored.corpus.clips[1].embedding == clips[1].embedding


def test_from_json_tolerates_malformed_fields_and_entries() -> None:
    text = (
        '[{"source": "pexels", "url": "storm", "duration": 2, "tags": ["rain", 3],'
        ' "embedding": [1, "x", true, 0.5], "title": 123}, 42,'
        ' {"source": 7, "url": null, "duration": true, "tags": "rain", "embedding": "nope"}]'
    )
    restored = CorpusIndex.from_json(text)
    assert len(restored.corpus.clips) == 2
    first, second = restored.corpus.clips
    assert (first.source, first.url, first.duration, first.tags, first.embedding, first.title) == (
        "pexels",
        "storm",
        2.0,
        ["rain"],
        [1.0, 0.5],
        "",
    )
    assert (second.source, second.url, second.duration, second.tags, second.embedding, second.title) == (
        "",
        "",
        0.0,
        [],
        None,
        "",
    )


def test_from_json_invalid_non_list_and_empty() -> None:
    assert CorpusIndex.from_json("not json").corpus.clips == []
    assert CorpusIndex.from_json('{"a": 1}').corpus.clips == []
    assert CorpusIndex.from_json("[]").corpus.clips == []
