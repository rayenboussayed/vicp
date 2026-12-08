"""Corpus index: keyword search plus injectable CLIP-style embeddings."""

from __future__ import annotations

import contextlib
import json
import sys
import types
from pathlib import Path
from typing import ClassVar

import pytest
from PIL import Image

from vicp.core.corpus import CorpusClip
from vicp.core.corpus.embedder import ClipEmbedder, cosine, normalize
from vicp.core.corpus.search import CorpusIndex
from vicp.core.local_ai import LocalAI


class FakeEmbedder:
    """Deterministic embedder: a fixed 3-D vector per known word, summed."""

    WORDS: ClassVar[dict[str, tuple[float, float, float]]] = {
        "cat": (1.0, 0.0, 0.0),
        "kitten": (1.0, 0.0, 0.0),
        "dog": (0.0, 0.0, 1.0),
        "rain": (0.0, 1.0, 0.0),
        "ocean": (0.0, 0.0, 1.0),
    }

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def embed_text(self, text: str) -> list[float]:
        self.calls.append(("text", text))
        vec = [0.0, 0.0, 0.0]
        for word in text.lower().replace(".", " ").split():
            part = self.WORDS.get(word)
            if part is not None:
                vec = [a + b for a, b in zip(vec, part, strict=True)]
        return vec if any(vec) else [0.0, 0.0, 1.0]

    def embed_image(self, path: str) -> list[float]:
        self.calls.append(("image", path))
        name = path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        return self.embed_text(name)


class WideEmbedder(FakeEmbedder):
    """Same semantics, one dimension wider."""

    def embed_text(self, text: str) -> list[float]:
        return [*super().embed_text(text), 0.5]


def test_semantic_ranking_beats_keyword() -> None:
    fake = FakeEmbedder()
    cat = CorpusClip(source="pexels", url="cat", tags=["cat"])
    kitten = CorpusClip(source="pexels", url="kitten", tags=["kitten"], description="dog")
    index = CorpusIndex()
    assert index.build([cat, kitten], embedder=fake) == 2

    # Keyword search finds the clip whose tag contains the query...
    assert [c.url for c in index.search("kitten")] == ["kitten"]
    # ...while embeddings rank the semantically close cat clip first.
    assert [c.url for c in index.search("kitten", embedder=fake)] == ["cat", "kitten"]


def test_keyword_fallback_without_embedder() -> None:
    index = CorpusIndex()
    index.build([CorpusClip(source="pexels", url="rain", tags=["rain"])], embedder=FakeEmbedder())

    assert [c.url for c in index.search("rain")] == ["rain"]
    assert index.search("ocean") == []


def test_mixed_index_semantic_then_keyword() -> None:
    fake = FakeEmbedder()
    cat = CorpusClip(source="pexels", url="cat", tags=["cat"])
    kitten = CorpusClip(source="pexels", url="kitten", tags=["kitten"], description="dog")
    index = CorpusIndex()
    index.build([cat, kitten], embedder=fake)
    kitten.embedding = None  # only some clips carry an embedding

    assert [c.url for c in index.search("kitten", embedder=fake)] == ["cat", "kitten"]
    assert [c.url for c in index.search("kitten")] == ["kitten"]


def test_index_roundtrip_persists_embeddings() -> None:
    fake = FakeEmbedder()
    index = CorpusIndex()
    index.build([CorpusClip(source="nasa", url="a", description="cat")], embedder=fake)

    restored = CorpusIndex.from_json(index.to_json())
    assert restored.corpus.clips[0].embedding is not None
    assert [c.url for c in restored.search("kitten", embedder=fake)] == ["a"]


def test_index_roundtrip_keeps_image_path() -> None:
    index = CorpusIndex()
    index.build([CorpusClip(source="pexels", url="a", image_path="cat.png")], embedder=FakeEmbedder())

    restored = CorpusIndex.from_json(index.to_json())
    assert restored.corpus.clips[0].image_path == "cat.png"


def test_old_index_files_stay_readable() -> None:
    old = json.dumps([{"source": "pexels", "url": "u", "tags": ["rain"]}])
    index = CorpusIndex.from_json(old)

    assert index.corpus.size() == 1
    assert index.corpus.clips[0].embedding is None
    assert [c.url for c in index.search("rain")] == ["u"]
    # Nothing new was added, so the serialized shape matches the old format.
    assert json.loads(index.to_json()) == [{"source": "pexels", "url": "u", "tags": ["rain"]}]


def test_from_json_ignores_bad_input() -> None:
    assert CorpusIndex.from_json("not json").corpus.size() == 0
    assert CorpusIndex.from_json("{}").corpus.size() == 0
    index = CorpusIndex.from_json(json.dumps([{"source": "s", "url": "u", "tags": [], "embedding": ["x"]}]))
    assert index.corpus.clips[0].embedding is None


def test_mismatched_dimensions_raise() -> None:
    fake = FakeEmbedder()
    index = CorpusIndex()
    index.build([CorpusClip(source="pexels", url="a", tags=["cat"])], embedder=fake)

    with pytest.raises(ValueError, match="dimension"):
        index.search("cat", embedder=WideEmbedder())
    with pytest.raises(ValueError, match="dimension"):
        CorpusIndex().build([CorpusClip(source="pexels", url="b", embedding=[1.0, 0.0])], embedder=fake)


def test_embed_clip_routes_image_and_text() -> None:
    fake = FakeEmbedder()
    index = CorpusIndex()
    index.build(
        [
            CorpusClip(source="pexels", url="a", image_path="cat.png"),
            CorpusClip(source="pexels", url="b", description="rain"),
            CorpusClip(source="", url=""),  # nothing to embed
        ],
        embedder=fake,
    )

    assert ("image", "cat.png") in fake.calls
    assert ("text", "rain") in fake.calls
    assert index.corpus.clips[2].embedding is None


def test_normalize_and_cosine() -> None:
    vec = normalize([3.0, 4.0])

    assert vec == pytest.approx([0.6, 0.8])
    assert cosine(vec, vec) == pytest.approx(1.0)
    assert cosine(vec, [1.0, 0.0]) == pytest.approx(0.6)
    with pytest.raises(ValueError, match="zero"):
        normalize([0.0, 0.0])
    with pytest.raises(ValueError, match="zero"):
        cosine([0.0, 0.0], [1.0, 0.0])
    with pytest.raises(ValueError, match="dimension"):
        cosine([1.0], [1.0, 0.0])


def test_clip_embedder_without_dependencies(monkeypatch: pytest.MonkeyPatch) -> None:
    from vicp.core.corpus import embedder as embedder_mod

    monkeypatch.setattr(embedder_mod, "_module_available", lambda name: False)
    monkeypatch.setattr(embedder_mod, "transformers_available", lambda: False)
    monkeypatch.setattr(LocalAI, "available", lambda self: False)

    assert ClipEmbedder.available() is False
    with pytest.raises(RuntimeError, match="pip install"):
        ClipEmbedder(local_ai=LocalAI(tier="weak")).embed_text("cat")
    with pytest.raises(RuntimeError, match="pip install"):
        ClipEmbedder(local_ai=LocalAI(tier="weak")).embed_image("cat.png")


class FakeTensor:
    def __init__(self, values: list[float]) -> None:
        self.values = values

    def tolist(self) -> list[float]:
        return self.values

    def unsqueeze(self, dim: int) -> FakeTensor:
        return self


def _fake_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    torch_mod = types.ModuleType("torch")
    torch_mod.no_grad = contextlib.nullcontext  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", torch_mod)


def test_clip_embedder_open_clip_backend(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from vicp.core.corpus import embedder as embedder_mod

    class Model:
        eval_called = False

        def eval(self) -> None:
            self.eval_called = True

        def encode_text(self, tokens: object) -> list[FakeTensor]:
            return [FakeTensor([3.0, 4.0])]

        def encode_image(self, tensor: object) -> list[FakeTensor]:
            return [FakeTensor([0.0, 2.0])]

    model = Model()
    open_clip = types.ModuleType("open_clip")
    open_clip.create_model_and_transforms = lambda *a, **k: (model, None, lambda image: FakeTensor([0.5]))  # type: ignore[attr-defined]
    open_clip.get_tokenizer = lambda name: lambda texts: texts  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "open_clip", open_clip)
    _fake_torch(monkeypatch)
    monkeypatch.setattr(embedder_mod, "_module_available", lambda name: True)

    embedder = ClipEmbedder(local_ai=LocalAI(tier="weak"))
    assert embedder.embed_text("cat") == pytest.approx([0.6, 0.8])
    assert embedder.embed_text("again") == pytest.approx([0.6, 0.8])  # model reused, not reloaded
    image = tmp_path / "cat.png"
    Image.new("RGB", (4, 4), "red").save(image)
    assert embedder.embed_image(str(image)) == pytest.approx([0.0, 1.0])
    assert model.eval_called


class FakeHFClipModel:
    def __init__(self) -> None:
        self.eval_called = False

    @classmethod
    def from_pretrained(cls, name: str) -> FakeHFClipModel:
        return cls()

    def eval(self) -> None:
        self.eval_called = True

    def get_text_features(self, **inputs: object) -> list[FakeTensor]:
        return [FakeTensor([1.0, 0.0])]

    def get_image_features(self, **inputs: object) -> list[FakeTensor]:
        return [FakeTensor([0.0, 3.0])]


class FakeHFProcessor:
    @classmethod
    def from_pretrained(cls, name: str) -> FakeHFProcessor:
        return cls()

    def __call__(self, **kwargs: object) -> dict[str, object]:
        return dict(kwargs)


def test_clip_embedder_transformers_backend(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from vicp.core.corpus import embedder as embedder_mod

    transformers = types.ModuleType("transformers")
    transformers.CLIPModel = FakeHFClipModel  # type: ignore[attr-defined]
    transformers.CLIPProcessor = FakeHFProcessor  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    _fake_torch(monkeypatch)
    monkeypatch.setattr(embedder_mod, "_module_available", lambda name: name == "torch")
    monkeypatch.setattr(LocalAI, "available", lambda self: True)

    embedder = ClipEmbedder(local_ai=LocalAI(tier="weak"))
    assert embedder.embed_text("cat") == pytest.approx([1.0, 0.0])
    image = tmp_path / "cat.png"
    Image.new("RGB", (4, 4), "red").save(image)
    assert embedder.embed_image(str(image)) == pytest.approx([0.0, 1.0])
