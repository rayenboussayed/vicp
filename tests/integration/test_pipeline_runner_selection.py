"""Integration: pipeline runner executes stages with scored selection + budget."""

from __future__ import annotations

from pathlib import Path

from vicp.core.budget import Budget, BudgetMode
from vicp.core.pipelines import CheckpointStore, PipelineManifest, PipelineRunner, Stage
from vicp.core.providers import ProviderSpec


def test_runner_executes_with_selection(tmp_path: Path) -> None:
    manifest = PipelineManifest(
        name="p",
        stages=[Stage(name="s1"), Stage(name="s2", human_gate=False)],
    )
    store = CheckpointStore(tmp_path)
    budget = Budget(cap_usd=10.0, mode=BudgetMode.CAP)
    providers = {
        "s1": [ProviderSpec(name="p1", capabilities={"s1"}, cost_per_unit=0.5)],
        "s2": [ProviderSpec(name="p2", capabilities={"s2"}, cost_per_unit=0.25)],
    }
    runner = PipelineRunner(manifest, store, budget=budget, providers=providers)

    def h1(cp: object) -> object:
        from vicp.core.pipelines.runner import StageResult

        return StageResult(stage="s1", ok=True, data={"a": 1})

    def h2(cp: object) -> object:
        from vicp.core.pipelines.runner import StageResult

        return StageResult(stage="s2", ok=True, data={"b": 2})

    res = runner.run({"s1": h1, "s2": h2})
    assert len(res) == 2
    assert all(r.ok for r in res)
    assert res[0].provider == "p1"
    assert res[1].provider == "p2"
    assert budget.spent_usd == 0.75
