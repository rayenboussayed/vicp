"""Integration: clip factory pipeline on a real generated clip (scene detect).

Compose honestly blocks: no timeline is seeded, so no render is claimed.
"""

from __future__ import annotations

from pathlib import Path

from tests.conftest import ffmpeg
from vicp.core.budget import Budget, BudgetMode
from vicp.core.pipelines import (
    CLIP_FACTORY_HANDLERS,
    CheckpointStore,
    PipelineRunner,
    load_manifest,
)
from vicp.core.providers import ProviderSpec


def _two_color_clip(path: Path) -> Path:
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=c=red:size=64x36:rate=30:duration=1",
        "-f",
        "lavfi",
        "-i",
        "color=c=blue:size=64x36:rate=30:duration=1",
        "-filter_complex",
        "[0][1]concat=n=2:v=1:a=0",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(path),
    )
    return path


def test_clip_factory_pipeline_runs(tmp_path: Path) -> None:
    manifest = load_manifest(Path("vicp/core/pipeline_defs/clip_factory.yaml"))
    store = CheckpointStore(tmp_path)
    budget = Budget(cap_usd=10.0, mode=BudgetMode.CAP)
    providers = {
        s.name: [ProviderSpec(name=f"{s.name}-p", capabilities={s.name}, cost_per_unit=0.05)] for s in manifest.stages
    }
    runner = PipelineRunner(manifest, store, budget=budget, providers=providers)
    from vicp.core.pipelines import Checkpoint

    source = _two_color_clip(tmp_path / "long.mp4")
    store.save(
        Checkpoint(
            stage=manifest.stages[0].name,
            data={"source": str(source), "words": [{"w": "Hi", "start": 0.0, "end": 0.5}]},
        )
    )
    res = runner.run(CLIP_FACTORY_HANDLERS, stop_on_gate=False)
    for r in res:
        if r.ok:
            store.approve(r.stage)
    assert len(res) == len(manifest.stages)
    assert all(r.ok for r in res[:-1])
    assert not res[-1].ok and "timeline" in res[-1].message
    assert budget.spent_usd > 0
