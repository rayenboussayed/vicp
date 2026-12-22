"""Integration: hybrid pipeline runs real scene detection on a real clip.

Compose honestly blocks: no timeline is seeded, so no render is claimed.
"""

from __future__ import annotations

from pathlib import Path

from vicp.core.budget import Budget, BudgetMode
from vicp.core.pipelines import HYBRID_HANDLERS, CheckpointStore, PipelineRunner, load_manifest
from vicp.core.providers import ProviderSpec


def test_hybrid_pipeline_runs(tmp_path: Path, media: dict[str, Path]) -> None:
    manifest = load_manifest(Path("vicp/core/pipeline_defs/hybrid.yaml"))
    store = CheckpointStore(tmp_path)
    budget = Budget(cap_usd=10.0, mode=BudgetMode.CAP)
    providers = {
        s.name: [ProviderSpec(name=f"{s.name}-p", capabilities={s.name}, cost_per_unit=0.1)] for s in manifest.stages
    }
    runner = PipelineRunner(manifest, store, budget=budget, providers=providers)
    from vicp.core.pipelines import Checkpoint

    store.save(Checkpoint(stage=manifest.stages[0].name, data={"source": str(media["clip"])}))
    res = runner.run(HYBRID_HANDLERS, stop_on_gate=False)
    for r in res:
        if r.ok:
            store.approve(r.stage)
    assert len(res) == len(manifest.stages)
    assert all(r.ok for r in res[:-1])
    # Support visuals seed a timeline now, so compose blocks on the next missing input.
    assert not res[-1].ok and "project_dir" in res[-1].message
    assert budget.spent_usd > 0


def test_support_visuals_seed_real_overlays(media: dict[str, Path]) -> None:
    from vicp.core.pipelines import Checkpoint
    from vicp.core.pipelines.handlers import hybrid_source_ingest_handler, hybrid_support_visuals_handler
    from vicp.core.schemas import Timeline

    cp = Checkpoint(stage="source_ingest", data={"source": str(media["clip"])})
    assert hybrid_source_ingest_handler(cp).ok
    assert hybrid_support_visuals_handler(cp).ok
    timeline = Timeline.model_validate(cp.data["timeline"])
    labels = [layer for layer in timeline.layers if layer.id.startswith("label-")]
    assert labels and all(isinstance(layer.source.text, str) for layer in labels)  # type: ignore[union-attr]
    assert timeline.duration_f > 0 and cp.data["asset_map"][media["clip"].name] == str(media["clip"])
    assert [overlay["layer"] for overlay in cp.data["support_visuals"]] == [layer.id for layer in labels]
