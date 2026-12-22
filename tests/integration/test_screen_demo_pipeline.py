"""Integration: screen demo pipeline on a real recording file.

Compose honestly blocks: no timeline is seeded, so no render is claimed.
"""

from __future__ import annotations

from pathlib import Path

from vicp.core.budget import Budget, BudgetMode
from vicp.core.pipelines import SCREEN_DEMO_HANDLERS, CheckpointStore, PipelineRunner, load_manifest
from vicp.core.providers import ProviderSpec


def test_screen_demo_pipeline_runs(tmp_path: Path, media: dict[str, Path]) -> None:
    manifest = load_manifest(Path("vicp/core/pipeline_defs/screen_demo.yaml"))
    store = CheckpointStore(tmp_path)
    budget = Budget(cap_usd=10.0, mode=BudgetMode.CAP)
    providers = {
        s.name: [ProviderSpec(name=f"{s.name}-p", capabilities={s.name}, cost_per_unit=0.1)] for s in manifest.stages
    }
    runner = PipelineRunner(manifest, store, budget=budget, providers=providers)
    from vicp.core.pipelines import Checkpoint

    store.save(
        Checkpoint(
            stage=manifest.stages[0].name,
            data={
                "url": "https://example.com",
                "source": str(media["clip"]),
                "capture_file": str(media["clip"]),
                "words": [{"w": "Click", "start": 0.0, "end": 0.4}],
            },
        )
    )
    res = runner.run(SCREEN_DEMO_HANDLERS, stop_on_gate=False)
    for r in res:
        if r.ok:
            store.approve(r.stage)
    assert len(res) == len(manifest.stages)
    assert all(r.ok for r in res[:-1])
    assert not res[-1].ok and "timeline" in res[-1].message
    assert budget.spent_usd > 0


def test_screen_demo_zoom_seeds_camera_keyframes(tmp_path: Path, media: dict[str, Path]) -> None:
    from vicp.core.pipelines import Checkpoint
    from vicp.core.pipelines.handlers import screen_demo_zoom_handler
    from vicp.core.schemas import Timeline

    cp = Checkpoint(
        stage="zoom",
        data={
            "source": str(media["clip"]),
            "focus_regions": [
                {"t": 0.1, "x": 0.3, "y": 0.4, "zoom": 2.5},
                {"t": "bad", "zoom": "bad"},
            ],
        },
    )
    result = screen_demo_zoom_handler(cp)
    assert result.ok and cp.data["zoom"]["scaffold"] is False
    tl = Timeline.model_validate(cp.data["timeline"])
    assert [kf.f for kf in tl.camera.keyframes] == [0, 3]  # sorted by frame
    assert tl.camera.keyframes[1].zoom == 2.5 and tl.camera.keyframes[1].x == 0.3
    assert tl.layers[0].source.asset == media["clip"].name  # type: ignore[union-attr]
    assert cp.data["asset_map"][media["clip"].name] == str(media["clip"])

    blocked = Checkpoint(stage="zoom", data={"source": str(media["clip"]), "focus_regions": ["x"]})
    assert not screen_demo_zoom_handler(blocked).ok


def test_seed_asset_map_keeps_existing_entries(media: dict[str, Path]) -> None:
    from vicp.core.pipelines import Checkpoint
    from vicp.core.pipelines.handlers import _seed_asset_map

    cp = Checkpoint(stage="zoom", data={"asset_map": {"keep": "k"}})
    _seed_asset_map(cp, media["tone"])
    assert cp.data["asset_map"] == {"keep": "k", media["tone"].name: str(media["tone"])}
