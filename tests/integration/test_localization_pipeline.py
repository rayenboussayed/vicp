"""Integration: localization pipeline runs end-to-end."""

from __future__ import annotations

from pathlib import Path

from vicp.core.budget import Budget, BudgetMode
from vicp.core.pipelines import (
    LOCALIZATION_HANDLERS,
    CheckpointStore,
    PipelineRunner,
    load_manifest,
)
from vicp.core.providers import ProviderSpec


def test_localization_pipeline_runs(tmp_path: Path) -> None:
    manifest = load_manifest(Path("pipeline_defs/localization.yaml"))
    store = CheckpointStore(tmp_path)
    budget = Budget(cap_usd=10.0, mode=BudgetMode.CAP)
    providers = {
        s.name: [ProviderSpec(name=f"{s.name}-p", capabilities={s.name}, cost_per_unit=0.1)] for s in manifest.stages
    }
    runner = PipelineRunner(manifest, store, budget=budget, providers=providers)
    from vicp.core.pipelines import Checkpoint

    store.save(Checkpoint(stage=manifest.stages[0].name, data={"source": "video.mp4", "target_language": "es"}))
    res = runner.run(LOCALIZATION_HANDLERS, stop_on_gate=False)
    for r in res:
        if r.ok:
            store.approve(r.stage)
    assert len(res) == len(manifest.stages)
    assert all(r.ok for r in res)
    assert budget.spent_usd > 0
