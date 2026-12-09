"""Pipeline editor: list and run OpenMontage-style pipelines end-to-end."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ValidationError

from ...core.budget import Budget, BudgetMode
from ...core.pipelines import (
    ANALYSIS_HANDLERS,
    ANIMATION_HANDLERS,
    AVATAR_ARTIFACT_HANDLERS,
    AVATAR_HANDLERS,
    CHARACTER_ANIMATION_HANDLERS,
    CHARACTER_HANDLERS,
    CINEMATIC_HANDLERS,
    CLIP_FACTORY_HANDLERS,
    DOCUMENTARY_MONTAGE_HANDLERS,
    HANDLERS,
    HYBRID_HANDLERS,
    LOCALIZATION_HANDLERS,
    MUSIC_HANDLERS,
    PODCAST_HANDLERS,
    POLISH_HANDLERS,
    SCREEN_DEMO_HANDLERS,
    SMOKE_HANDLERS,
    TALKING_HEAD_HANDLERS,
    VLOG_HANDLERS,
    CheckpointStore,
    PipelineRunner,
    load_manifest,
)
from ...core.pipelines import handlers as pipeline_handlers
from ...core.providers import ProviderSpec
from ..mcp_client import publish_connector_factory

# The publish stage dispatches through plugin connectors. Core owns the seam but must not
# import the server package, so the server (which owns the MCP client) fills it in.
pipeline_handlers._CONNECTOR_SESSION_FACTORY = publish_connector_factory

router = APIRouter(prefix="/api/pipeline", tags=["pipeline"])

# Registry of pipeline name -> handler table. Keeps the editor generic while
# each pipeline keeps its own stage names.
PIPELINE_HANDLERS: dict[str, dict[str, Any]] = {
    "analysis": ANALYSIS_HANDLERS,
    "animated_explainer": HANDLERS,
    "animation": ANIMATION_HANDLERS,
    "avatar": AVATAR_ARTIFACT_HANDLERS,
    "avatar_spokesperson": AVATAR_HANDLERS,
    "character": CHARACTER_HANDLERS,
    "character_animation": CHARACTER_ANIMATION_HANDLERS,
    "cinematic": CINEMATIC_HANDLERS,
    "clip_factory": CLIP_FACTORY_HANDLERS,
    "documentary_montage": DOCUMENTARY_MONTAGE_HANDLERS,
    "framework_smoke": SMOKE_HANDLERS,
    "hybrid": HYBRID_HANDLERS,
    "localization": LOCALIZATION_HANDLERS,
    "music": MUSIC_HANDLERS,
    "podcast": PODCAST_HANDLERS,
    "polish": POLISH_HANDLERS,
    "screen_demo": SCREEN_DEMO_HANDLERS,
    "talking_head": TALKING_HEAD_HANDLERS,
    "vlog": VLOG_HANDLERS,
}


def _defs_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "pipeline_defs"


@router.get("/list")
def list_pipelines() -> dict[str, Any]:
    root = _defs_dir()
    items = sorted(p.stem for p in root.glob("*.yaml")) if root.is_dir() else []
    return {"pipelines": items, "handlers": sorted(PIPELINE_HANDLERS)}


class RunBody(BaseModel):
    manifest_path: str
    project_dir: str
    topic: str = "topic"
    approve_gates: bool = True
    pipeline: str | None = None


@router.post("/run")
def run_pipeline(body: RunBody) -> dict[str, Any]:
    path = Path(body.manifest_path)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="manifest not found")
    try:
        manifest = load_manifest(path)
    except (ValueError, KeyError, yaml.YAMLError, ValidationError) as exc:
        # A malformed YAML manifest is a client error, not a server crash.
        raise HTTPException(status_code=422, detail=f"invalid manifest: {exc}") from exc
    handlers = PIPELINE_HANDLERS.get(body.pipeline or manifest.name, HANDLERS)
    store = CheckpointStore(Path(body.project_dir))
    budget = Budget(cap_usd=10.0, mode=BudgetMode.CAP)
    providers = {
        s.name: [ProviderSpec(name=f"{s.name}-provider", capabilities={s.name}, cost_per_unit=0.1)]
        for s in manifest.stages
    }
    runner = PipelineRunner(manifest, store, budget=budget, providers=providers)
    cp0 = store.load(manifest.stages[0].name)
    if cp0 is None:
        from vicp.core.pipelines import Checkpoint

        cp0 = Checkpoint(stage=manifest.stages[0].name, data={"topic": body.topic})
        store.save(cp0)
    else:
        cp0.data = {**(cp0.data or {}), "topic": body.topic}
        store.save(cp0)
    results = runner.run(handlers, stop_on_gate=not body.approve_gates)
    if body.approve_gates:
        for r in results:
            if r.ok:
                store.approve(r.stage)
    return {
        "stages": [{"stage": r.stage, "ok": r.ok, "provider": r.provider, "message": r.message} for r in results],
        "budget_spent": budget.spent_usd,
        "budget_reserved": budget.reserved_usd,
    }
