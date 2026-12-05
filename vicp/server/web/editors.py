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
from ...core.film.vtt import parse_vtt
from ...core.media.lut import load_cube
from ...core.profiles import PROFILES, get_profile
from ...core.qc import inspect_media, slideshow_risk_score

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


class VTTBody(BaseModel):
    text: str


@router.post("/vtt/parse")
def parse_vtt_endpoint(body: VTTBody) -> dict[str, Any]:
    vtt = parse_vtt(body.text)
    return {"cues": [{"start": c.start, "end": c.end, "text": c.text, "words": c.words} for c in vtt.cues]}


class LUTBody(BaseModel):
    path: str


@router.post("/lut/load")
def lut_load_endpoint(body: LUTBody) -> dict[str, Any]:
    lut = load_cube(body.path)
    if lut is None:
        raise HTTPException(status_code=404, detail="invalid or missing .cube")
    return {"size": lut["size"]}
