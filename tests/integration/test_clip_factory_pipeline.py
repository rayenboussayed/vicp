"""Integration: clip factory pipeline runs end-to-end."""

from __future__ import annotations

from pathlib import Path

from vicp.core.budget import Budget, BudgetMode
from vicp.core.pipelines import (
    CLIP_FACTORY_HANDLERS,
    CheckpointStore,
    PipelineRunner,
    load_manifest,
)
from vicp.core.providers import ProviderSpec


def test_clip_factory_pipeline_runs(tmp_path: Path) -> None:
    manifest = load_manifest(Path("pipeline_defs/clip_factory.yaml"))
    store = CheckpointStore(tmp_path)
    budget = Budget(cap_usd=10.0, mode=BudgetMode.CAP)
    providers = {
        s.name: [ProviderSpec(name=f"{s.name}-p", capabilities={s.name}, cost_per_unit=0.05)] for s in manifest.stages
    }
    runner = PipelineRunner(manifest, store, budget=budget, providers=providers)
    from vicp.core.pipelines import Checkpoint

    store.save(Checkpoint(stage=manifest.stages[0].name, data={"source": "long.mp4"}))
    res = runner.run(CLIP_FACTORY_HANDLERS, stop_on_gate=False)
    for r in res:
        if r.ok:
            store.approve(r.stage)
    assert len(res) == len(manifest.stages)
    assert all(r.ok for r in res)
    assert budget.spent_usd > 0
