"""Integration: polish pipeline (audio mix, silence cut, reframe) runs end-to-end."""

from __future__ import annotations

from pathlib import Path

from vicp.core.pipelines import POLISH_HANDLERS, CheckpointStore, PipelineRunner, load_manifest
from vicp.server.web.pipeline_editor import PIPELINE_HANDLERS, list_pipelines


def test_polish_pipeline_runs(tmp_path: Path) -> None:
    manifest = load_manifest(Path("vicp/core/pipeline_defs/polish.yaml"))
    store = CheckpointStore(tmp_path / "polish")
    from vicp.core.pipelines import Checkpoint

    store.save(
        Checkpoint(
            stage="audio_mix",
            data={
                "source": None,
                "duration_s": 5.0,
                "silence_intervals": [{"start": 1.0, "end": 2.0}],
                "src_width": 1920,
                "src_height": 1080,
                "dst_width": 1080,
                "dst_height": 1920,
            },
        )
    )
    runner = PipelineRunner(manifest, store)
    results = runner.run(POLISH_HANDLERS)
    assert [r.stage for r in results] == ["audio_mix", "silence_cut", "reframe"]
    assert all(r.ok for r in results)
    saved = store.load("audio_mix")
    assert saved is not None
    assert "amix" in saved.data["audio_mix"]["filter"]


def test_pipeline_editor_lists_polish() -> None:
    out = list_pipelines()
    assert "polish" in out["pipelines"]
    assert "polish" in PIPELINE_HANDLERS
    assert "polish" in out["handlers"]
