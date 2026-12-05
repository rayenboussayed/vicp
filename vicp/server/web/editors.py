"""Editor + Backlot routes (Screening/Edit/Canvas/Color + living storyboard).

Minimal, dependency-light: expose JSON endpoints over the core modules so any
host (browser, agent, desktop) can drive the editors. Heavy rendering stays in
core/media and is invoked via the job queue.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ...core.film.parser import parse_film
from ...core.profiles import PROFILES, get_profile
from ...core.qc import inspect_media, slideshow_risk_score
from ...core.reference import analyze_reference, propose_concepts

router = APIRouter(prefix="/api/editors", tags=["editors"])


class FilmBody(BaseModel):
    html: str


@router.post("/film/parse")
def parse_film_endpoint(body: FilmBody) -> dict[str, Any]:
    film = parse_film(body.html)
    return {
        "width": film.width,
        "height": film.height,
        "tracks": len(film.tracks),
        "duration": film.duration(),
        "clips": sum(len(t.clips) for t in film.tracks),
    }


@router.get("/profiles")
def list_profiles() -> list[dict[str, Any]]:
    return [{"name": p.name, "width": p.width, "height": p.height, "aspect": p.aspect} for p in PROFILES.values()]


@router.get("/profiles/{name}")
def get_profile_endpoint(name: str) -> dict[str, Any]:
    p = get_profile(name)
    if p is None:
        raise HTTPException(status_code=404, detail="unknown profile")
    return {"name": p.name, "width": p.width, "height": p.height, "fps": p.fps, "aspect": p.aspect, "codec": p.codec}


class MediaBody(BaseModel):
    path: str


@router.post("/media/inspect")
def inspect_media_endpoint(body: MediaBody) -> dict[str, Any]:
    return inspect_media(body.path)


class RiskBody(BaseModel):
    repetition: float = 0.0
    decorative_visuals: float = 0.0
    weak_motion: float = 0.0
    shot_intent: float = 0.0
    typography_overreliance: float = 0.0
    unsupported_cinematic_claims: float = 0.0


@router.post("/qc/slideshow-risk")
def slideshow_risk_endpoint(body: RiskBody) -> dict[str, Any]:
    r = slideshow_risk_score(**body.model_dump())
    return {"score": r.score, "level": r.level, "dimensions": r.dimensions}


class ReferenceBody(BaseModel):
    path: str
    topic: str = ""


@router.post("/reference/analyze")
def reference_analyze_endpoint(body: ReferenceBody) -> dict[str, Any]:
    analysis = analyze_reference(body.path)
    concepts = propose_concepts(analysis, body.topic) if body.topic else []
    return {"facts": analysis.facts, "concepts": concepts}
