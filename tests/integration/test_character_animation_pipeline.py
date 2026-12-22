"""Integration: character animation pipeline with a real rig asset file.

Compose honestly blocks: no timeline is seeded, so no render is claimed.
"""

from __future__ import annotations

from pathlib import Path

from vicp.core.budget import Budget, BudgetMode
from vicp.core.pipelines import CHARACTER_ANIMATION_HANDLERS, CheckpointStore, PipelineRunner, load_manifest
from vicp.core.providers import ProviderSpec


def test_character_animation_pipeline_runs(tmp_path: Path, media: dict[str, Path]) -> None:
    manifest = load_manifest(Path("vicp/core/pipeline_defs/character_animation.yaml"))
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
            data={"character": "hero", "rig_asset": str(media["head"])},
        )
    )
    res = runner.run(CHARACTER_ANIMATION_HANDLERS, stop_on_gate=False)
    for r in res:
        if r.ok:
            store.approve(r.stage)
    assert len(res) == len(manifest.stages)
    assert all(r.ok for r in res[:-1])
    assert not res[-1].ok and "timeline" in res[-1].message
    assert budget.spent_usd > 0


def test_character_rig_and_scene_are_built() -> None:
    from vicp.core.pipelines import Checkpoint
    from vicp.core.pipelines.handlers import character_animation_rig_handler, character_animation_scene_handler

    cp = Checkpoint(stage="rig", data={"character": "hero"})
    assert character_animation_rig_handler(cp).ok
    rig = cp.data["rig_plan"]
    assert rig["scaffold"] is False and rig["bones"] == 7 and rig["errors"] == []
    assert {part["name"] for part in rig["parts"]} >= {"root", "spine", "head"}
    assert character_animation_scene_handler(cp).ok
    scene = cp.data["scene_plan"]
    assert scene["scaffold"] is False and scene["errors"] == []
    assert [action["pose"] for action in scene["actions"]] == ["idle", "walk", "talk"]
    assert scene["actions"][-1]["end_f"] == scene["duration_f"]
