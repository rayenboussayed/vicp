"""Integration: analysis pipeline (scenes, audio, pacing) runs end-to-end."""

from __future__ import annotations

from pathlib import Path

from vicp.core.pipelines import ANALYSIS_HANDLERS, Checkpoint, CheckpointStore, PipelineRunner, load_manifest
from vicp.server.web.pipeline_editor import PIPELINE_HANDLERS, list_pipelines


def test_analysis_pipeline_runs(tmp_path: Path) -> None:
    manifest = load_manifest(Path("vicp/core/pipeline_defs/analysis.yaml"))
    store = CheckpointStore(tmp_path / "analysis")
    store.save(
        Checkpoint(
            stage="scenes",
            data={
                "source": None,
                "scenes": {"scenes": [{"start": 0.0, "end": 2.0}, {"start": 2.0, "end": 5.0}]},
            },
        )
    )
    runner = PipelineRunner(manifest, store)
    results = runner.run(ANALYSIS_HANDLERS)
    assert [r.stage for r in results] == ["scenes", "audio_analysis", "pacing"]
    assert all(r.ok for r in results)
    saved = store.load("pacing")
    assert saved is not None
    assert saved.data["pacing"]["shots"] == 2


def test_pipeline_editor_lists_analysis() -> None:
    out = list_pipelines()
    assert "analysis" in out["pipelines"]
    assert "analysis" in PIPELINE_HANDLERS
