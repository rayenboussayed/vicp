"""Integration: cinematic pipeline with patched stock search/download (no network).

Compose honestly blocks: no timeline is seeded, so no render is claimed.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from vicp.core.budget import Budget, BudgetMode
from vicp.core.pipelines import (
    CINEMATIC_HANDLERS,
    CheckpointStore,
    PipelineRunner,
    load_manifest,
)
from vicp.core.pipelines import handlers as pipeline_handlers
from vicp.core.providers import ProviderSpec
from vicp.core.stock_fetch import StockHit


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 24), (30, 200, 30)).save(buf, "PNG")
    return buf.getvalue()


def _patch_stock(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = _png_bytes()
    monkeypatch.setattr(
        pipeline_handlers,
        "nasa_search",
        lambda _q, **_kwargs: [
            StockHit(source="nasa", title="Horizon", url="https://example.com/horizon.png", license="Public Domain")
        ],
    )
    monkeypatch.setattr(pipeline_handlers, "wikimedia_search", lambda _q, **_kwargs: [])
    monkeypatch.setattr(pipeline_handlers, "archive_org_search", lambda _q, **_kwargs: [])
    monkeypatch.setattr(pipeline_handlers, "openverse_search", lambda _q, **_kwargs: [])
    monkeypatch.setattr(pipeline_handlers, "pexels_search", lambda _q, **_kwargs: [])
    monkeypatch.setattr(pipeline_handlers, "pixabay_search", lambda _q, **_kwargs: [])
    monkeypatch.setattr(pipeline_handlers, "unsplash_search", lambda _q, **_kwargs: [])

    def fake_download(_url: str, dest: Any) -> dict[str, Any]:
        target = Path(dest)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        return {"ok": True, "path": str(target), "bytes": len(payload)}

    monkeypatch.setattr(pipeline_handlers, "download", fake_download)


def test_cinematic_pipeline_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_stock(monkeypatch)
    manifest = load_manifest(Path("vicp/core/pipeline_defs/cinematic.yaml"))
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
            data={"topic": "waves", "project_dir": str(tmp_path)},
        )
    )
    res = runner.run(CINEMATIC_HANDLERS, stop_on_gate=False)
    for r in res:
        if r.ok:
            store.approve(r.stage)
    assert len(res) == len(manifest.stages)
    assert all(r.ok for r in res[:-1])
    assert not res[-1].ok and "timeline" in res[-1].message
    assert budget.spent_usd > 0


def test_cinematic_concept_and_storyboard_are_derived() -> None:
    from vicp.core.pipelines import Checkpoint
    from vicp.core.pipelines.handlers import cinematic_concept_handler, cinematic_storyboard_handler

    cp = Checkpoint(stage="concept", data={"topic": "waves"})
    assert cinematic_concept_handler(cp).ok
    concept = cp.data["concept"]
    assert concept["scaffold"] is False and concept["title"] and concept["changes"]
    assert cinematic_storyboard_handler(cp).ok
    storyboard = cp.data["storyboard"]
    assert storyboard["scaffold"] is False and len(storyboard["shots"]) >= 3
    assert [shot["id"] for shot in storyboard["shots"]] == list(range(len(storyboard["shots"])))
    # A caller-supplied concept wins over the derived one.
    supplied = Checkpoint(stage="concept", data={"concept": {"title": "mine"}})
    cinematic_concept_handler(supplied)
    assert supplied.data["concept"]["title"] == "mine" and supplied.data["concept"]["scaffold"] is False
