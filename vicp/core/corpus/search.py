"""CLIP-searchable corpus over free stock sources.

Optional deps: ``open-clip-torch`` (torch + open_clip) for embedding search.
Without them, search falls back to tag/keyword matching so the pipeline still
works.

Ranking when embeddings are available is deterministic: clips with a stored
embedding are cosine-ranked (ties keep corpus order), then any non-embedded
clip matched by the keyword fallback is appended in corpus-search order.
Embedding a clip prefers a local image file at ``clip.url`` (visual content
over metadata); otherwise its title+tags text is embedded, falling back to
the URL when both are empty.
"""

from __future__ import annotations

import importlib
import importlib.util
import io
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

from vicp.core.corpus.models import Corpus, CorpusClip

__all__ = ["CorpusIndex", "Embedder", "OpenClipEmbedder", "cosine_similarity", "default_embedder", "normalize"]


def _clip_available() -> bool:
    return importlib.util.find_spec("open_clip") is not None


class Embedder(Protocol):
    """Vector source for corpus clips and search queries."""

    def embed_text(self, text: str) -> list[float]: ...

    def embed_image(self, image: bytes | Path) -> list[float]: ...


class OpenClipEmbedder:  # pragma: no cover - requires open_clip/torch and the ViT-B-32 weights (~605 MB)
    """Lazy OpenCLIP embedder: no imports or downloads happen on construction.

    The ViT-B-32 model and preprocess load on first use; a load failure is
    cached so later calls fail fast instead of retrying the download per clip.
    Returned vectors are raw model features - callers L2-normalize them.
    """

    def __init__(self) -> None:
        self._model: Any = None
        self._preprocess: Any = None
        self._tokenize: Any = None
        self._load_error: Exception | None = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        load_error = self._load_error
        if load_error is not None:
            raise load_error
        try:
            open_clip: Any = importlib.import_module("open_clip")
            model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
            model.eval()
            self._model = model
            self._preprocess = preprocess
            self._tokenize = open_clip.tokenize
        except Exception as exc:
            self._load_error = exc
            raise

    def embed_text(self, text: str) -> list[float]:
        self._ensure_loaded()
        torch: Any = importlib.import_module("torch")
        with torch.no_grad():
            features = self._model.encode_text(self._tokenize([text]))
        return [float(value) for value in features[0].tolist()]

    def embed_image(self, image: bytes | Path) -> list[float]:
        self._ensure_loaded()
        torch: Any = importlib.import_module("torch")
        image_module: Any = importlib.import_module("PIL.Image")
        pil_image = image_module.open(io.BytesIO(image)) if isinstance(image, bytes) else image_module.open(image)
        with pil_image:
            processed = self._preprocess(pil_image.convert("RGB")).unsqueeze(0)
        with torch.no_grad():
            features = self._model.encode_image(processed)
        return [float(value) for value in features[0].tolist()]


def default_embedder() -> Embedder | None:
    """Return a lazy OpenCLIP embedder, or None when open_clip is not installed.

    Constructing the embedder loads nothing; the model is created on first use.
    """
    if not _clip_available():
        return None
    return OpenClipEmbedder()


def normalize(vec: Sequence[float]) -> list[float]:
    """Return vec L2-normalized as a list; zero/empty vectors come back unchanged (as floats)."""
    values = [float(value) for value in vec]
    norm = math.sqrt(sum(value * value for value in values))
    if norm == 0.0:
        return values
    return [value / norm for value in values]


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity in [-1, 1]; a zero-norm vector scores 0.0 against anything.

    Mismatched dimensions are a caller error and raise ValueError rather than
    silently truncating to the shorter vector.
    """
    if len(a) != len(b):
        raise ValueError(f"embedding dimensions differ: {len(a)} != {len(b)}")
    dot = sum(float(x) * float(y) for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(float(x) * float(x) for x in a))
    norm_b = math.sqrt(sum(float(y) * float(y) for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


def _clip_text(clip: CorpusClip) -> str:
    text = " ".join([clip.title, *clip.tags]).strip()
    return text or clip.url


def _embed_clip_text(clip: CorpusClip, embedder: Embedder) -> list[float] | None:
    try:
        return normalize(embedder.embed_text(_clip_text(clip)))
    except Exception:
        return None


def _embedding_key(clip: CorpusClip) -> str:
    """Identity of the content an embedding is computed from.

    A local file is keyed by path/size/mtime (replacing it re-embeds); a
    metadata-only clip is keyed by the exact text the embedder sees.
    """
    path = Path(clip.url)
    if path.is_file():
        stat = path.stat()
        return f"file:{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"
    return f"text:{_clip_text(clip)}"


def _embed_clip(clip: CorpusClip, embedder: Embedder) -> list[float] | None:
    # A local file wins over metadata, but a non-image file there (e.g. video)
    # falls back to the title+tags text instead of losing the clip entirely.
    if Path(clip.url).is_file():
        try:
            return normalize(embedder.embed_image(Path(clip.url)))
        except Exception:
            return _embed_clip_text(clip, embedder)
    return _embed_clip_text(clip, embedder)


class CorpusIndex:
    """In-memory CLIP index: build() embeds clips (best-effort), search() ranks them."""

    def __init__(self, corpus: Corpus | None = None, embedder: Embedder | None = None) -> None:
        self.corpus = corpus if corpus is not None else Corpus()
        self.embedder = embedder
        self._model: Any = None
        self._preprocess: Any = None
        self._sync_model_attrs()

    def build(self, clips: list[CorpusClip], embedder: Embedder | None = None) -> int:
        """Store clips and embed each one when an embedder is available.

        An explicit embedder argument overrides the constructor one and is
        stored for later searches; with neither, the default OpenCLIP
        embedder is used when open_clip is installed. Embeddings are
        L2-normalized; a clip whose embedding fails keeps ``embedding=None``
        (and is retried on the next build). Clips whose content identity is
        unchanged since their last embedding are skipped, so rebuilding an
        index over the same corpus costs no embedder calls.
        """
        if embedder is not None:
            self.embedder = embedder
        self.corpus.clips = list(clips)
        resolved = self.embedder if self.embedder is not None else default_embedder()
        if resolved is not None:
            self.embedder = resolved
            for clip in self.corpus.clips:
                key = _embedding_key(clip)
                if clip.embedding and clip.embedding_key == key:
                    continue  # unchanged content: reuse the stored vector
                clip.embedding = _embed_clip(clip, resolved)
                clip.embedding_key = key
            self._sync_model_attrs()
        return len(self.corpus.clips)

    def search(self, query: str, k: int = 10) -> list[CorpusClip]:
        """Cosine-rank embedded clips first, then append keyword hits; keyword-only without embeddings.

        Embedded clips are ranked even at cosine 0.0 (nearest neighbours, not
        a threshold), and a stored embedding whose dimension differs from the
        query vector is skipped to the keyword pool. Ties keep corpus order.
        """
        if k <= 0:
            return []
        embedded: list[tuple[CorpusClip, list[float]]] = []
        for clip in self.corpus.clips:
            embedding = clip.embedding
            if embedding:
                embedded.append((clip, embedding))
        query_vector = self._query_embedding(query) if embedded else None
        if not query_vector:
            return self.corpus.search(query, k=k)
        ranked: list[tuple[float, CorpusClip]] = []
        for clip, embedding in embedded:
            if len(embedding) != len(query_vector):
                continue
            ranked.append((cosine_similarity(query_vector, embedding), clip))
        ranked.sort(key=lambda scored: scored[0], reverse=True)
        ranked_clips = [clip for _, clip in ranked]
        ranked_ids = {id(clip) for clip in ranked_clips}
        keyword_hits = self.corpus.search(query, k=len(self.corpus.clips))
        extra_clips = [clip for clip in keyword_hits if id(clip) not in ranked_ids]
        return (ranked_clips + extra_clips)[:k]

    def _query_embedding(self, query: str) -> list[float] | None:
        embedder = self.embedder
        if embedder is None:
            embedder = default_embedder()
            self.embedder = embedder
        if embedder is None:
            return None
        try:
            vector = normalize(embedder.embed_text(query))
        except Exception:
            return None
        self._sync_model_attrs()
        return vector or None

    def _sync_model_attrs(self) -> None:
        # corpus_editor reports clip availability through _model (legacy attribute).
        self._model = getattr(self.embedder, "_model", None)
        self._preprocess = getattr(self.embedder, "_preprocess", None)

    def to_json(self) -> str:
        return json.dumps([clip.to_dict() for clip in self.corpus.clips])

    @classmethod
    def from_json(cls, text: str, embedder: Embedder | None = None) -> CorpusIndex:
        """Restore clips from to_json() output.

        Stored embeddings are preserved exactly when no embedder is given, so
        restoring never triggers a model download; search then resolves an
        embedder lazily only if embeddings are present. An explicit embedder
        re-embeds via build() instead, keeping every vector in one space.
        """
        idx = cls(embedder=embedder)
        try:
            data = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            return idx
        if not isinstance(data, list):
            return idx
        clips = [CorpusClip.from_dict(item) for item in data if isinstance(item, dict)]
        if embedder is not None:
            idx.build(clips, embedder=embedder)
        else:
            idx.corpus.clips = clips
        return idx
