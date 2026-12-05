"""Real-footage corpus: CLIP-searchable index over free stock sources.

Optional deps: ``clip`` (torch + open_clip) and ``corpus`` (requests). Without
them, build/search return empty results with a clear reason.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CorpusClip:
    source: str  # pexels | archive_org | nasa | wikimedia | unsplash
    url: str
    duration: float = 0.0
    tags: list[str] = field(default_factory=list)
    embedding: list[float] | None = None


@dataclass
class Corpus:
    clips: list[CorpusClip] = field(default_factory=list)

    def search(self, query: str, k: int = 10) -> list[CorpusClip]:
        q = query.lower()
        hits = [c for c in self.clips if q in " ".join(c.tags).lower() or q in c.url.lower()]
        return hits[:k]

    def size(self) -> int:
        return len(self.clips)
