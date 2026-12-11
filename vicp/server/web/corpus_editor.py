"""Corpus editor: build and search a CLIP-searchable corpus of free stock.

Stateless endpoints build/search an index passed as JSON. When a Service is
available, the built index is persisted per session as a document so later
searches reuse it without resending the whole index.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastapi import APIRouter
from pydantic import BaseModel

from ...core.corpus import CorpusClip
from ...core.corpus.search import CorpusIndex
from ...core.db import NotFoundError

if TYPE_CHECKING:
    from ...core.service import Service

CORPUS_DOC = "corpus.index"


class BuildBody(BaseModel):
    clips: list[dict[str, Any]] = []


def _clips(body: BuildBody) -> list[CorpusClip]:
    return [
        CorpusClip(source=d.get("source", ""), url=d.get("url", ""), tags=d.get("tags", []))
        for d in body.clips
        if isinstance(d, dict)
    ]


def _hits(index: CorpusIndex, query: str, k: int) -> list[dict[str, Any]]:
    return [{"source": c.source, "url": c.url, "tags": c.tags} for c in index.search(query, k=k)]


def build_corpus(body: BuildBody) -> dict[str, Any]:
    index = CorpusIndex()
    count = index.build(_clips(body))
    return {"count": count, "clip_available": index._model is not None}


class SearchBody(BaseModel):
    query: str
    k: int = 10
    index_json: str = "[]"


def search_corpus(body: SearchBody) -> dict[str, Any]:
    index = CorpusIndex.from_json(body.index_json)
    return {"hits": _hits(index, body.query, body.k)}


def make_router(svc: Service | None) -> APIRouter:
    """Build the corpus router; ``svc`` enables the session-scoped persisting endpoints."""
    router = APIRouter(prefix="/api/corpus", tags=["corpus"])
    router.post("/build")(build_corpus)
    router.post("/search")(search_corpus)

    if svc is not None:
        service = svc

        @router.put("/{session_id}/index")
        def save_index(session_id: str, body: BuildBody) -> dict[str, Any]:
            index = CorpusIndex()
            count = index.build(_clips(body))
            service.save_document(session_id, CORPUS_DOC, {"index": index.to_json(), "count": count})
            return {"saved": True, "count": count, "clip_available": index._model is not None}

        @router.get("/{session_id}/search")
        def search_saved(session_id: str, query: str, k: int = 10) -> dict[str, Any]:
            try:
                stored = service.get_document(session_id, CORPUS_DOC)
            except NotFoundError:
                return {"saved": False, "hits": []}
            index = CorpusIndex.from_json(str(stored.get("index", "[]")))
            return {"saved": True, "hits": _hits(index, query, k)}

    return router


# Built without a Service for backward compat: stateless endpoints work,
# session-scoped ones are only mounted when a Service is provided.
router = make_router(None)
