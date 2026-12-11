"""Pipeline editor: list and run OpenMontage-style pipelines end-to-end."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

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
    PODCAST_HANDLERS,
    POLISH_HANDLERS,
    SCREEN_DEMO_HANDLERS,
    TALKING_HEAD_HANDLERS,
    CheckpointStore,
    PipelineManifest,
    PipelineRunner,
    load_manifest,
    pipeline_defs_dir,
)
from ...core.providers import ProviderSpec
from ...core.providers.adapters import all_providers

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
    "hybrid": HYBRID_HANDLERS,
    "localization": LOCALIZATION_HANDLERS,
    "podcast": PODCAST_HANDLERS,
    "polish": POLISH_HANDLERS,
    "screen_demo": SCREEN_DEMO_HANDLERS,
    "talking_head": TALKING_HEAD_HANDLERS,
}


def _defs_dir() -> Path:
    # Manifests ship inside the package (vicp/core/pipeline_defs/), so this
    # resolves correctly in a source checkout, a wheel install, and Docker.
    return pipeline_defs_dir()


def _providers_by_stage(manifest: PipelineManifest) -> dict[str, list[ProviderSpec]]:
    catalog = all_providers()
    providers: dict[str, list[ProviderSpec]] = {}
    for stage in manifest.stages:
        matched = [p for p in catalog if p.capabilities & set(stage.tools)]
        # Stages without a catalog-backed tool keep the generic catalog so
        # provider selection/budget bookkeeping still uses real providers.
        providers[stage.name] = matched or catalog
    return providers


@router.get("/list")
def list_pipelines() -> dict[str, Any]:
    root = _defs_dir()
    items = sorted(p.stem for p in root.glob("*.yaml")) if root.is_dir() else []
    return {"pipelines": items, "handlers": sorted(PIPELINE_HANDLERS)}


class RunBody(BaseModel):
    """approve_gates=True approves gates under the auto-policy before execution; False stops at gates."""

    manifest_path: str
    project_dir: str
    topic: str = "topic"
    approve_gates: bool = True
    pipeline: str | None = None


def _confined(value: str, env_key: str) -> Path:
    """Confine a caller-supplied path when an allowlist env var is configured."""
    resolved = Path(value).resolve()
    raw = os.environ.get(env_key, "")
    roots = [Path(item).resolve() for item in raw.split(os.pathsep) if item.strip()]
    if roots and not any(resolved == root or root in resolved.parents for root in roots):
        raise HTTPException(status_code=403, detail=f"path outside {env_key}")
    return resolved


@router.post("/run")
def run_pipeline(body: RunBody) -> dict[str, Any]:
    path = _confined(body.manifest_path, "VICP_PIPELINE_MANIFEST_ROOTS")
    if not path.is_file():
        raise HTTPException(status_code=404, detail="manifest not found")
    manifest = load_manifest(path)
    handlers = PIPELINE_HANDLERS.get(body.pipeline or manifest.name, HANDLERS)
    store = CheckpointStore(_confined(body.project_dir, "VICP_PIPELINE_PROJECT_ROOTS"))
    budget = Budget(cap_usd=10.0, mode=BudgetMode.CAP)
    providers = _providers_by_stage(manifest)
    runner = PipelineRunner(manifest, store, budget=budget, providers=providers)
    cp0 = store.load(manifest.stages[0].name)
    if cp0 is None:
        from vicp.core.pipelines import Checkpoint

        cp0 = Checkpoint(stage=manifest.stages[0].name, data={"topic": body.topic})
        store.save(cp0)
    else:
        cp0.data = {**(cp0.data or {}), "topic": body.topic}
        store.save(cp0)
    # approve_gates=True maps to stop_on_gate=False: the runner records
    # auto-policy approval before executing a gated stage. False pauses.
    results = runner.run(handlers, stop_on_gate=not body.approve_gates)
    return {
        "stages": [{"stage": r.stage, "ok": r.ok, "provider": r.provider, "message": r.message} for r in results],
        "budget_spent": budget.spent_usd,
        "budget_reserved": budget.reserved_usd,
    }
