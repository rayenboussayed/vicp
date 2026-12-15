"""Integration: animated explainer pipeline end-to-end with patched stock I/O.

Research/assets/edit do real work on patched search hits and real downloaded
bytes. Compose honestly blocks on the render-frame guard instead of
rendering a full-size timeline: no render is claimed.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from vicp.core.budget import Budget, BudgetMode
from vicp.core.pipelines import HANDLERS, Checkpoint, CheckpointStore, PipelineRunner, load_manifest
from vicp.core.pipelines import handlers as pipeline_handlers
from vicp.core.providers import ProviderSpec
from vicp.core.schemas import Timeline
from vicp.core.stock_fetch import StockHit


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 24), (200, 30, 30)).save(buf, "PNG")
    return buf.getvalue()


def _patch_stock(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = _png_bytes()
    monkeypatch.setattr(
        pipeline_handlers,
        "nasa_search",
        lambda _q, **_kwargs: [
            StockHit(source="nasa", title="Hook visual", url="https://example.com/hook.png", license="Public Domain")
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


def test_animated_explainer_pipeline_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_stock(monkeypatch)
    manifest = load_manifest(Path("vicp/core/pipeline_defs/animated_explainer.yaml"))
    assert [s.name for s in manifest.stages] == [
        "research",
        "proposal",
        "script",
        "scene_plan",
        "assets",
        "edit",
        "compose",
    ]
    store = CheckpointStore(tmp_path)
    budget = Budget(cap_usd=10.0, mode=BudgetMode.CAP)
    providers = {
        s.name: [ProviderSpec(name=f"{s.name}-p", capabilities={s.name}, cost_per_unit=0.1)] for s in manifest.stages
    }
    runner = PipelineRunner(manifest, store, budget=budget, providers=providers)
    store.save(
        Checkpoint(
            stage=manifest.stages[0].name,
            data={
                "topic": "numbers",
                "project_dir": str(tmp_path),
                "script_lines": ["Hook line"],
                "max_render_frames": 1,
            },
        )
    )
    res = runner.run(HANDLERS, stop_on_gate=False)
    for r in res:
        if r.ok:
            store.approve(r.stage)
    assert len(res) == len(manifest.stages) == 7
    assert all(r.ok for r in res[:-1])
    assert not res[-1].ok and "max_render_frames" in res[-1].message
    assert budget.spent_usd > 0

    research = store.load("research")
    assert research is not None
    hits = research.data["research"]["hits"]
    assert [h["url"] for h in hits] == ["https://example.com/hook.png"]

    assets_dir = tmp_path / "assets"
    downloaded = sorted(p for p in assets_dir.iterdir() if p.is_file())
    assert downloaded and all(p.stat().st_size > 0 for p in downloaded)

    edit = store.load("edit")
    assert edit is not None
    Timeline.model_validate(edit.data["timeline"])
