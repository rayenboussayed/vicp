"""Pipeline editor: run an OpenMontage-style pipeline end-to-end."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ...core.budget import Budget, BudgetMode
from ...core.pipelines import HANDLERS, CheckpointStore, PipelineRunner, load_manifest
from ...core.providers import ProviderSpec

router = APIRouter(prefix="/api/pipeline", tags=["pipeline"])


class RunBody(BaseModel):
    manifest_path: str
    project_dir: str
    topic: str = "topic"
    approve_gates: bool = True


@router.post("/run")
def run_pipeline(body: RunBody) -> dict[str, Any]:
    path = Path(body.manifest_path)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="manifest not found")
    manifest = load_manifest(path)
    store = CheckpointStore(Path(body.project_dir))
    budget = Budget(cap_usd=10.0, mode=BudgetMode.CAP)
    # default providers: one per stage
    providers = {
        s.name: [ProviderSpec(name=f"{s.name}-provider", capabilities={s.name}, cost_per_unit=0.1)]
        for s in manifest.stages
    }
    runner = PipelineRunner(manifest, store, budget=budget, providers=providers)
    # seed topic into first checkpoint
    cp0 = store.load(manifest.stages[0].name)
    if cp0 is None:
        from vicp.core.pipelines import Checkpoint

        cp0 = Checkpoint(stage=manifest.stages[0].name, data={"topic": body.topic})
        store.save(cp0)
    else:
        cp0.data = {**(cp0.data or {}), "topic": body.topic}
        store.save(cp0)
    # propagate topic through handlers by storing in checkpoint data (handlers read cp.data)
    results = runner.run(HANDLERS, stop_on_gate=not body.approve_gates)
    if body.approve_gates:
        for r in results:
            if r.ok:
                store.approve(r.stage)
    return {
        "stages": [{"stage": r.stage, "ok": r.ok, "provider": r.provider, "message": r.message} for r in results],
        "budget_spent": budget.spent_usd,
        "budget_reserved": budget.reserved_usd,
    }
