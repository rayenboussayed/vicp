"""CLIP-searchable corpus over free stock sources.

Embeddings come from an injected :class:`~vicp.core.corpus.embedder.Embedder`.
Without one, or for clips that carry no embedding, search falls back to
tag/keyword matching so the pipeline still works.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, cast

from vicp.core.corpus import Corpus, CorpusClip
from vicp.core.corpus.embedder import Embedder, cosine, normalize


def _embedding(value: Any) -> list[float] | None:
    if not isinstance(value, list) or not value:
        return None
    try:
        return [float(v) for v in value]
    except (TypeError, ValueError):
        return None


def _clip_data(clip: CorpusClip) -> dict[str, Any]:
    data: dict[str, Any] = {"source": clip.source, "url": clip.url, "tags": clip.tags}
    if clip.image_path:
        data["image_path"] = clip.image_path
    if clip.description:
        data["description"] = clip.description
    if clip.embedding is not None:
        data["embedding"] = clip.embedding
    return data


@dataclass
class CorpusIndex:
    corpus: Corpus = field(default_factory=Corpus)

    def build(self, clips: list[CorpusClip], embedder: Embedder | None = None) -> int:
        """Index ``clips``, embedding each one first when an ``embedder`` is supplied."""
        self.corpus.clips = list(clips)
        if embedder is not None:
            self._embed_clips(embedder)
        return len(self.corpus.clips)

    def _embed_clips(self, embedder: Embedder) -> None:
        vectors = [self._embed_clip(clip, embedder) for clip in self.corpus.clips]
        dims = {len(v) for v in vectors if v is not None}
        for clip in self.corpus.clips:
            if clip.embedding is not None:
                dims.add(len(clip.embedding))
        if len(dims) > 1:
            raise ValueError(f"embedding dimension mismatch in corpus: {sorted(dims)}")
        for clip, vector in zip(self.corpus.clips, vectors, strict=True):
            if vector is not None:
                clip.embedding = vector

    @staticmethod
    def _embed_clip(clip: CorpusClip, embedder: Embedder) -> list[float] | None:
        if clip.image_path:
            return normalize(embedder.embed_image(clip.image_path))
        text = clip.description or " ".join(clip.tags) or clip.url
        return normalize(embedder.embed_text(text)) if text else None

    def search(self, query: str, k: int = 10, embedder: Embedder | None = None) -> list[CorpusClip]:
        """Rank embedded clips by cosine similarity, then append keyword-only hits."""
        embedded = [c for c in self.corpus.clips if c.embedding is not None]
        if embedder is None or not embedded:
            return self.corpus.search(query, k=k)
        query_vec = normalize(embedder.embed_text(query))
        self._check_dimensions(query_vec, embedded)
        scored = sorted(
            ((cosine(query_vec, cast("list[float]", c.embedding)), i, c) for i, c in enumerate(embedded)),
            key=lambda item: (-item[0], item[1]),
        )
        hits = [clip for score, _, clip in scored if score > 0.0]
        seen = {id(clip) for clip in hits}
        for clip in self.corpus.clips:
            if id(clip) not in seen and self.corpus.matches(clip, query):
                hits.append(clip)
                seen.add(id(clip))
        return hits[:k]

    @staticmethod
    def _check_dimensions(query: list[float], embedded: list[CorpusClip]) -> None:
        dims = {len(cast("list[float]", clip.embedding)) for clip in embedded}
        if len(dims) > 1 or len(query) not in dims:
            raise ValueError(f"embedding dimension mismatch: query has {len(query)}, index has {sorted(dims)}")

    def to_json(self) -> str:
        return json.dumps([_clip_data(c) for c in self.corpus.clips])

    @classmethod
    def from_json(cls, text: str) -> CorpusIndex:
        idx = cls()
        try:
            data = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            return idx
        if not isinstance(data, list):
            return idx
        clips = [
            CorpusClip(
                source=str(d.get("source", "")),
                url=str(d.get("url", "")),
                tags=[str(t) for t in d["tags"]] if isinstance(d.get("tags"), list) else [],
                image_path=str(d.get("image_path", "")),
                description=str(d.get("description", "")),
                embedding=_embedding(d.get("embedding")),
            )
            for d in data
            if isinstance(d, dict)
        ]
        idx.build(clips)
        return idx
