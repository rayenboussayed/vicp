"""Corpus editor: build and search a CLIP-searchable corpus of free stock."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel

from ...core.corpus import CorpusClip
from ...core.corpus.embedder import ClipEmbedder
from ...core.corpus.search import CorpusIndex

router = APIRouter(prefix="/api/corpus", tags=["corpus"])


class BuildBody(BaseModel):
    clips: list[dict[str, Any]] = []


@router.post("/build")
def build_corpus(body: BuildBody) -> dict[str, Any]:
    clips = [
        CorpusClip(source=d.get("source", ""), url=d.get("url", ""), tags=d.get("tags", []))
        for d in body.clips
        if isinstance(d, dict)
    ]
    idx = CorpusIndex()
    n = idx.build(clips)
    return {"count": n, "clip_available": ClipEmbedder.available()}


class SearchBody(BaseModel):
    query: str
    k: int = 10
    index_json: str = "[]"


@router.post("/search")
def search_corpus(body: SearchBody) -> dict[str, Any]:
    idx = CorpusIndex.from_json(body.index_json)
    hits = idx.search(body.query, k=body.k)
    return {"hits": [{"source": c.source, "url": c.url, "tags": c.tags} for c in hits]}
