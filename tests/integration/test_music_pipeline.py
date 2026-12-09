"""Integration: music pipeline (beats, cut plan, compose) runs end-to-end."""

from __future__ import annotations

from pathlib import Path

from vicp.core.pipelines import MUSIC_HANDLERS, Checkpoint, CheckpointStore, PipelineRunner, load_manifest
from vicp.server.web.pipeline_editor import PIPELINE_HANDLERS, list_pipelines


def test_music_pipeline_runs(tmp_path: Path) -> None:
    manifest = load_manifest(Path("pipeline_defs/music.yaml"))
    store = CheckpointStore(tmp_path / "music")
    store.save(
        Checkpoint(
            stage="beats",
            data={
                "music_path": None,
                "duration_s": 10.0,
                "beat_grid": {"bpm": 120.0, "beats_s": [0.5, 1.0, 1.5, 2.0], "confidence": 0.9},
            },
        )
    )
    runner = PipelineRunner(manifest, store)
    results = runner.run(MUSIC_HANDLERS)
    assert [r.stage for r in results] == ["beats", "cut_plan", "compose"]
    assert all(r.ok for r in results)
    saved = store.load("cut_plan")
    assert saved is not None
    # Four beat gaps plus the tail from the last beat to the 10 s duration.
    assert saved.data["cut_plan"]["shots"] == 5


def test_pipeline_editor_lists_music() -> None:
    out = list_pipelines()
    assert "music" in out["pipelines"]
    assert "music" in PIPELINE_HANDLERS
