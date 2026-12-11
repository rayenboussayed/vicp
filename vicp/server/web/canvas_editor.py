"""Canvas editor: planning board (notes/images/clips/voices) + generation.

Stateless endpoints validate a board or inspect a film spec. When a Service
is available, the board and the film source are persisted per session as
JSON documents so the planning canvas survives reloads.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastapi import APIRouter
from pydantic import BaseModel

from ...core.db import NotFoundError
from ...core.film.parser import parse_film

if TYPE_CHECKING:
    from ...core.service import Service

BOARD_DOC = "canvas.board"
FILM_DOC = "canvas.film"


class BoardBody(BaseModel):
    items: list[dict[str, Any]] = []


def validate_board(body: BoardBody) -> dict[str, Any]:
    kinds = {str(i.get("kind", "note")) for i in body.items}
    return {"item_count": len(body.items), "kinds": sorted(kinds)}


class FilmBody(BaseModel):
    html: str


def inspect_film(body: FilmBody) -> dict[str, Any]:
    film = parse_film(body.html)
    clips = sum(len(t.clips) for t in film.tracks)
    return {"width": film.width, "height": film.height, "duration": film.duration(), "clips": clips}


def make_router(svc: Service | None) -> APIRouter:
    """Build the canvas router; ``svc`` enables the session-scoped persisting endpoints."""
    router = APIRouter(prefix="/api/canvas", tags=["canvas"])
    router.post("/board/validate")(validate_board)
    router.post("/film/inspect")(inspect_film)

    if svc is not None:
        service = svc

        @router.put("/{session_id}/board")
        def save_board(session_id: str, body: BoardBody) -> dict[str, Any]:
            service.save_document(session_id, BOARD_DOC, body.model_dump())
            return {"saved": True, **validate_board(body)}

        @router.get("/{session_id}/board")
        def load_board(session_id: str) -> dict[str, Any]:
            try:
                stored = service.get_document(session_id, BOARD_DOC)
            except NotFoundError:
                return {"saved": False, "items": []}
            items = stored.get("items", [])
            return {"saved": True, "items": items, "item_count": len(items)}

        @router.delete("/{session_id}/board")
        def clear_board(session_id: str) -> dict[str, Any]:
            return service.delete_document(session_id, BOARD_DOC)

        @router.put("/{session_id}/film")
        def save_film(session_id: str, body: FilmBody) -> dict[str, Any]:
            inspected = inspect_film(body)
            service.save_document(session_id, FILM_DOC, {"html": body.html})
            return {"saved": True, **inspected}

        @router.get("/{session_id}/film")
        def load_film(session_id: str) -> dict[str, Any]:
            try:
                stored = service.get_document(session_id, FILM_DOC)
            except NotFoundError:
                return {"saved": False, "html": ""}
            html = str(stored.get("html", ""))
            return {"saved": True, "html": html, **inspect_film(FilmBody(html=html))}

    return router


# Built without a Service for backward compat: stateless endpoints work,
# session-scoped ones are only mounted when a Service is provided.
router = make_router(None)
