"""Integration: documentary montage with patched stock search (no network).

Compose honestly blocks: no timeline is seeded, so no render is claimed
(it previously fabricated ``doc_montage.mp4`` / ``"qc": "passed"``).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from vicp.core.budget import Budget, BudgetMode
from vicp.core.pipelines import DOCUMENTARY_MONTAGE_HANDLERS, CheckpointStore, PipelineRunner, load_manifest
from vicp.core.pipelines import handlers as pipeline_handlers
from vicp.core.providers import ProviderSpec
from vicp.core.stock_fetch import StockHit


def test_documentary_montage_pipeline_runs(
    tmp_path: Path, media: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        pipeline_handlers,
        "nasa_search",
        lambda _q, **_kwargs: [
            StockHit(source="nasa", title="Salt flat", url="https://example.com/salt.png", license="Public Domain")
        ],
    )
    monkeypatch.setattr(pipeline_handlers, "wikimedia_search", lambda _q, **_kwargs: [])
    monkeypatch.setattr(pipeline_handlers, "archive_org_search", lambda _q, **_kwargs: [])
    monkeypatch.setattr(pipeline_handlers, "openverse_search", lambda _q, **_kwargs: [])
    monkeypatch.setattr(pipeline_handlers, "pexels_search", lambda _q, **_kwargs: [])
    monkeypatch.setattr(pipeline_handlers, "pixabay_search", lambda _q, **_kwargs: [])
    monkeypatch.setattr(pipeline_handlers, "unsplash_search", lambda _q, **_kwargs: [])

    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "salt-flat.mp4").write_bytes(media["clip"].read_bytes())  # name matches the topic

    manifest = load_manifest(Path("vicp/core/pipeline_defs/documentary_montage.yaml"))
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
                "topic": "salt",
                "project_dir": str(tmp_path),
                "corpus_dir": str(corpus_dir),
            },
        )
    )
    res = runner.run(DOCUMENTARY_MONTAGE_HANDLERS, stop_on_gate=False)
    for r in res:
        if r.ok:
            store.approve(r.stage)
    assert len(res) == len(manifest.stages)
    assert all(r.ok for r in res[:-1])
    assert not res[-1].ok and "timeline" in res[-1].message
    assert budget.spent_usd > 0
    corpus_stage = next(r for r in res if r.stage == "corpus")
    assert corpus_stage.data["corpus"]["indexed"] == 1 and corpus_stage.data["corpus"]["index_json"]
    search_stage = next(r for r in res if r.stage == "search")
    assert any(hit.get("source") == "corpus" for hit in search_stage.data["search"]["hits"])
