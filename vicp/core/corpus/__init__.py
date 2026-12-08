"""Real-footage corpus: CLIP-searchable index over free stock sources.

Optional deps: ``clip`` (torch + open_clip) for embeddings. Without them the
index still works with tag/keyword search.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .embedder import ClipEmbedder, Embedder

__all__ = ["ClipEmbedder", "Corpus", "CorpusClip", "Embedder"]


@dataclass
class CorpusClip:
    source: str  # pexels | archive_org | nasa | wikimedia | unsplash
    url: str
    duration: float = 0.0
    tags: list[str] = field(default_factory=list)
    image_path: str = ""  # local still to embed with the vision tower
    description: str = ""  # text to embed instead of the tags
    embedding: list[float] | None = None


@dataclass
class Corpus:
    clips: list[CorpusClip] = field(default_factory=list)

    def matches(self, clip: CorpusClip, query: str) -> bool:
        q = query.lower()
        return q in " ".join(clip.tags).lower() or q in clip.url.lower()

    def search(self, query: str, k: int = 10) -> list[CorpusClip]:
        return [c for c in self.clips if self.matches(c, query)][:k]

    def size(self) -> int:
        return len(self.clips)
