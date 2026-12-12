"""Shot editor endpoints: browse the recipe catalogue and stage shots.

Stateless reads expose the video-shotcraft-inspired catalogue; when a Service
is available, the apply/sequence endpoints persist the resulting timeline in
the session so the dashboard can drive shots without touching the MCP surface.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ...core.db import NotFoundError

if TYPE_CHECKING:
    from ...core.service import Service


class ApplyBody(BaseModel):
    session_id: str
    name: str = Field(min_length=1, max_length=128)
    recipe_id: str = Field(min_length=1, max_length=128)


class SequenceBody(BaseModel):
    session_id: str
    name: str = Field(min_length=1, max_length=128)
    recipe_ids: list[str] | None = None
    total_frames: int = Field(900, ge=1, le=100_000)


def _error(exc: Exception) -> HTTPException:
    if isinstance(exc, NotFoundError):
        return HTTPException(status_code=404, detail=str(exc))
    return HTTPException(status_code=400, detail=str(exc))


def make_router(svc: Service | None) -> APIRouter:
    """Build the shot router; ``svc`` enables the staging endpoints."""
    router = APIRouter(prefix="/api/shot", tags=["shot"])
    if svc is None:  # pragma: no cover - the dashboard always passes a Service
        return router
    service = svc

    @router.get("/recipes")
    def list_recipes(category: str | None = None, query: str | None = None) -> list[dict[str, Any]]:
        return service.shot_recipe_list(category, query)

    @router.get("/recipes/{recipe_id}")
    def get_recipe(recipe_id: str) -> dict[str, Any]:
        recipe = service.shot_recipe_get(recipe_id)
        if recipe is None:
            raise HTTPException(status_code=404, detail=f"shot recipe not found: {recipe_id}")
        return recipe

    @router.post("/apply")
    def apply_recipe(body: ApplyBody) -> dict[str, Any]:
        try:
            return service.shot_recipe_apply(body.session_id, body.recipe_id, body.name)
        except (NotFoundError, ValueError) as exc:
            raise _error(exc) from exc

    @router.post("/sequence")
    def apply_sequence(body: SequenceBody) -> dict[str, Any]:
        try:
            return service.shot_sequence_apply(body.session_id, body.name, body.recipe_ids, body.total_frames)
        except (NotFoundError, ValueError) as exc:
            raise _error(exc) from exc

    return router
