"""Integration: podcast pipeline runs real audio analysis on a real tone file.

Compose honestly blocks: no timeline is seeded, so no render is claimed.
"""

from __future__ import annotations

from pathlib import Path

from vicp.core.budget import Budget, BudgetMode
from vicp.core.pipelines import PODCAST_HANDLERS, CheckpointStore, PipelineRunner, load_manifest
from vicp.core.providers import ProviderSpec


def test_podcast_pipeline_runs(tmp_path: Path, media: dict[str, Path]) -> None:
    manifest = load_manifest(Path("vicp/core/pipeline_defs/podcast.yaml"))
    store = CheckpointStore(tmp_path)
    budget = Budget(cap_usd=10.0, mode=BudgetMode.CAP)
    providers = {
        s.name: [ProviderSpec(name=f"{s.name}-p", capabilities={s.name}, cost_per_unit=0.1)] for s in manifest.stages
    }
    runner = PipelineRunner(manifest, store, budget=budget, providers=providers)
    from vicp.core.pipelines import Checkpoint

    store.save(Checkpoint(stage=manifest.stages[0].name, data={"source": str(media["tone"])}))
    res = runner.run(PODCAST_HANDLERS, stop_on_gate=False)
    for r in res:
        if r.ok:
            store.approve(r.stage)
    assert len(res) == len(manifest.stages)
    assert all(r.ok for r in res[:-1])
    assert not res[-1].ok and "timeline" in res[-1].message
    assert budget.spent_usd > 0


def test_podcast_pipeline_takes_a_caller_transcript(tmp_path: Path, media: dict[str, Path]) -> None:
    manifest = load_manifest(Path("vicp/core/pipeline_defs/podcast.yaml"))
    store = CheckpointStore(tmp_path)
    runner = PipelineRunner(manifest, store, budget=Budget(cap_usd=10.0, mode=BudgetMode.CAP))
    from vicp.core.pipelines import Checkpoint

    segments = [{"text": "hello", "start": 0.0, "end": 0.4, "words": [{"w": "hello", "start": 0.0, "end": 0.4}]}]
    store.save(Checkpoint(stage=manifest.stages[0].name, data={"source": str(media["tone"]), "transcript": segments}))
    res = runner.run(PODCAST_HANDLERS, stop_on_gate=False)
    transcribe = next(r for r in res if r.stage == "transcribe")
    assert transcribe.ok and transcribe.data["transcribe"]["segments"] == segments
