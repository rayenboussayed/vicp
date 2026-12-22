"""Integration: podcast pipeline runs real audio analysis on a real tone file.

Compose honestly blocks: no timeline is seeded, so no render is claimed.
"""

from __future__ import annotations

from pathlib import Path

import pytest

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
    # The audiogram seeds a timeline now, so compose blocks on the next missing input.
    assert not res[-1].ok and "project_dir" in res[-1].message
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


@pytest.mark.parametrize(
    ("aspect", "size"),
    [("1:1", (720, 720)), ("16:9", (1280, 720)), ("9:16", (720, 1280)), ("bad", (720, 720)), ("0:1", (720, 720))],
)
def test_podcast_audiogram_seeds_visualizer_timeline(
    media: dict[str, Path], aspect: str, size: tuple[int, int]
) -> None:
    from vicp.core.pipelines import Checkpoint
    from vicp.core.pipelines.handlers import podcast_audiogram_handler
    from vicp.core.schemas import Timeline

    cp = Checkpoint(stage="audiogram", data={"source": str(media["tone"]), "audiogram_format": aspect})
    result = podcast_audiogram_handler(cp)
    assert result.ok and cp.data["audiogram"]["scaffold"] is False
    tl = Timeline.model_validate(cp.data["timeline"])
    assert (tl.width, tl.height) == size
    assert cp.data["asset_map"][media["tone"].name] == str(media["tone"])
    assert tl.audio[0].asset == media["tone"].name
    assert tl.layers[0].source.kind == "visualizer"

    plan = podcast_audiogram_handler(Checkpoint(stage="audiogram", data={"audiogram_format": "1:1"}))
    assert plan.ok and plan.data["audiogram"]["scaffold"] is True
