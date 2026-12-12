"""Real-footage corpus data model.

``CorpusClip`` is plain serializable metadata; embedding vectors are optional
and are produced by ``vicp.core.corpus.search`` when an embedder is available.
Without one, ``Corpus.search`` is keyword matching over tags and URL.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


def _text_field(data: dict[str, Any], key: str) -> str:
    value = data.get(key)
    return value if isinstance(value, str) else ""


def _duration_field(data: dict[str, Any]) -> float:
    value = data.get("duration", 0.0)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    return float(value)


@dataclass
class CorpusClip:
    source: str  # pexels | archive_org | nasa | wikimedia | unsplash
    url: str
    duration: float = 0.0
    tags: list[str] = field(default_factory=list)
    embedding: list[float] | None = None
    # Last so existing positional construction keeps working.
    title: str = ""
    embedding_key: str | None = None  # content identity the embedding was computed from

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "url": self.url,
            "duration": self.duration,
            "tags": list(self.tags),
            "embedding": list(self.embedding) if self.embedding is not None else None,
            "title": self.title,
            "embedding_key": self.embedding_key,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CorpusClip:
        raw_tags = data.get("tags")
        raw_embedding = data.get("embedding")
        return cls(
            source=_text_field(data, "source"),
            url=_text_field(data, "url"),
            duration=_duration_field(data),
            tags=[tag for tag in raw_tags if isinstance(tag, str)] if isinstance(raw_tags, list) else [],
            embedding=(
                [
                    float(value)
                    for value in raw_embedding
                    if isinstance(value, (int, float)) and not isinstance(value, bool)
                ]
                if isinstance(raw_embedding, list)
                else None
            ),
            title=_text_field(data, "title"),
            embedding_key=_text_field(data, "embedding_key") or None,
        )


@dataclass
class Corpus:
    clips: list[CorpusClip] = field(default_factory=list)

    def search(self, query: str, k: int = 10) -> list[CorpusClip]:
        q = query.lower()
        hits = [c for c in self.clips if q in " ".join(c.tags).lower() or q in c.url.lower()]
        return hits[:k]

    def size(self) -> int:
        return len(self.clips)
