"""Clip retrieval and ranking (OpenMontage)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__ = ["ClipCandidate", "RetrievalResult", "rank_clips", "top_k"]


def _normalize_tags(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [t.strip().lower() for t in value.replace(",", " ").split() if t.strip()]
    if isinstance(value, (list, tuple, set, frozenset)):
        out: list[str] = []
        for item in value:
            out.extend(_normalize_tags(item))
        return out
    return [str(value).strip().lower()]


def _as_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


@dataclass
class ClipCandidate:
    """A candidate clip for retrieval/ranking."""

    clip_id: str
    source: str = ""
    url: str = ""
    tags: list[str] = field(default_factory=list)
    score: float = 0.0
    relevance: float = 0.0

    def __post_init__(self) -> None:
        self.tags = _normalize_tags(self.tags)
        self.score = _as_float(self.score)
        self.relevance = _as_float(self.relevance)


@dataclass
class RetrievalResult:
    """Result of a clip retrieval/ranking pass."""

    ranked: list[ClipCandidate] = field(default_factory=list)
    query: str = ""
    total: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def results(self) -> list[ClipCandidate]:
        return self.ranked

    @property
    def clips(self) -> list[ClipCandidate]:
        return self.ranked

    @property
    def candidates(self) -> list[ClipCandidate]:
        return self.ranked

    def __len__(self) -> int:
        return len(self.ranked)

    def __iter__(self) -> Any:
        return iter(self.ranked)

    def __getitem__(self, index: Any) -> Any:
        return self.ranked[index]


def _query_tags(query: Any) -> list[str]:
    return _normalize_tags(query)


def _overlap(candidate: ClipCandidate, qtags: list[str]) -> int:
    if not qtags:
        return 0
    cset = set(candidate.tags)
    return sum(1 for t in qtags if t in cset)


def rank_clips(candidates: Any, query: Any) -> RetrievalResult:
    """Rank candidates by tag overlap with ``query`` plus their score."""
    if isinstance(candidates, RetrievalResult):
        candidates = candidates.ranked
    if candidates is None:
        candidates = []
    cand_list = list(candidates) if not isinstance(candidates, list) else candidates
    qtags = _query_tags(query)
    ranked = sorted(
        cand_list,
        key=lambda c: (
            -(_overlap(c, qtags) + c.score),
            -c.score,
            -c.relevance,
            getattr(c, "clip_id", ""),
        ),
    )
    metadata: dict[str, Any] = {
        "query": query if not isinstance(query, (list, tuple, set, frozenset)) else " ".join(qtags),
        "query_tags": qtags,
        "total": len(cand_list),
        "returned": len(ranked),
    }
    if ranked:
        metadata["top_score"] = ranked[0].score
        metadata["top_overlap"] = _overlap(ranked[0], qtags)
    return RetrievalResult(
        ranked=ranked,
        query=query if isinstance(query, str) else str(query),
        total=len(cand_list),
        metadata=metadata,
    )


def top_k(candidates: Any, k: int | None) -> list[ClipCandidate]:
    """Return the first ``k`` items from ``candidates``."""
    if k is None:
        return []
    try:
        k_int = int(k)
    except (TypeError, ValueError):
        return []
    if k_int <= 0:
        return []
    if isinstance(candidates, RetrievalResult):
        seq = list(candidates.ranked)
    elif candidates is None:
        seq = []
    else:
        seq = list(candidates)
    n = min(k_int, len(seq))
    return list(seq[:n])
