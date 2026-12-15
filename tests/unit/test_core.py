"""Config, store, content-addressed assets and the job queues."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path

import pytest
from pydantic import SecretStr, ValidationError

import vicp.core.config as config
from vicp.core.assets import AssetStore, check_name, kind_of
from vicp.core.config import PoolName, RuntimeConfig, Settings
from vicp.core.db import JobStatus, NotFoundError, Store
from vicp.core.jobs import JobContext, JobManager, Limiter, ModelCache


def test_settings_paths_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VICP_TOKEN", "s3cret")
    monkeypatch.setenv("VICP_DATA_DIR", str(tmp_path / "x"))
    s = Settings()
    assert s.token == SecretStr("s3cret") and s.data_dir == (tmp_path / "x").resolve()
    s.ensure_dirs()
    assert all(p.is_dir() for p in (s.blobs_dir, s.models_dir, s.work_dir)) and s.db_path.parent == s.data_dir


def test_ffmpeg_falls_back_to_bundled_binary(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config.shutil, "which", lambda _n: None)
    assert "ffmpeg" in config._ffmpeg() and config._which("ffprobe") == "ffprobe"


def test_runtime_config_merges_and_validates() -> None:
    rt = RuntimeConfig(concurrency={PoolName.TTS: 3})
    assert rt.concurrency[PoolName.TTS] == 3 and rt.concurrency[PoolName.AUDIO] == 2
    with pytest.raises(ValidationError):
        RuntimeConfig(concurrency={PoolName.TTS: 0})
    with pytest.raises(ValidationError):
        RuntimeConfig(encoder="h265_magic")  # type: ignore[arg-type]


def test_store_round_trips(tmp_path: Path) -> None:
    store = Store(tmp_path / "db" / "s.sqlite3")
    s = store.create_session("demo")
    assert store.get_session(s.id).title == "demo" and store.list_sessions()[0].id == s.id
    store.log_action(s.id, "tool", {"a": 1}, "ok", {"r": 2}, None, 1.5)
    store.log_action(None, "server_status", {}, "ok", None, None, 0.1)
    assert store.list_actions(s.id)[0].result == {"r": 2}
    store.put_blob("ab" * 32, 3, "png", "image")
    asset = store.link_asset(s.id, "a.png", "ab" * 32, {"k": 1})
    assert asset.kind == "image" and store.list_assets(s.id)[0].meta == {"k": 1}
    assert store.link_asset(s.id, "a.png", "ab" * 32).meta == {}  # upsert
    store.save_timeline(s.id, "main", {"x": 1})
    store.save_timeline(s.id, "main", {"x": 2})
    assert store.get_timeline(s.id, "main") == {"x": 2} and store.list_timelines(s.id) == ["main"]
    store.save_document(s.id, "canvas.board", {"items": [1]})
    store.save_document(s.id, "canvas.board", {"items": [2]})
    assert store.get_document(s.id, "canvas.board") == {"items": [2]}
    assert store.list_documents(s.id) == ["canvas.board"]
    with pytest.raises(NotFoundError, match="document"):
        store.get_document(s.id, "missing")
    assert store.delete_document(s.id, "canvas.board") is True
    assert store.delete_document(s.id, "canvas.board") is False  # nothing left to delete
    assert store.list_documents(s.id) == []
    with pytest.raises(NotFoundError):
        store.list_documents("00000000-0000-0000-0000-000000000000")  # a typo'd session is an error
    job = store.create_job(s.id, "render", "render", {"p": 1})
    store.update_job(job.id, status=JobStatus.RUNNING, result={"ok": True})
    assert store.get_job(job.id).result == {"ok": True}
    with pytest.raises(ValueError, match="unknown job columns"):
        store.update_job(job.id, **{"status": JobStatus.DONE, "1=1; --": 1})  # type: ignore[arg-type]
    assert store.list_jobs(session_id=s.id)[0].id == job.id and store.list_jobs()[0].id == job.id
    assert store.fail_unfinished_jobs("restart") == 1 and store.get_job(job.id).status is JobStatus.FAILED
    fn = store.save_function("fx_one", "data", "desc", "src", "h1")
    assert store.save_function("fx_one", "data", "new", "src2", "h2").created_at == fn.created_at
    assert [f.name for f in store.list_functions()] == ["fx_one"]
    store.delete_function("fx_one")
    store.set_setting("k", {"v": 1})
    store.set_setting("k", {"v": 2})
    assert store.get_setting("k") == {"v": 2} and store.get_setting("missing") is None
    assert store.orphan_blobs() == []
    store.delete_session(s.id)
    assert [b.sha256 for b in store.orphan_blobs()] == ["ab" * 32]
    store.delete_blob("ab" * 32)
    for call in (
        lambda: store.get_session("x"),
        lambda: store.delete_session("x"),
        lambda: store.get_blob("x"),
        lambda: store.get_asset(s.id, "x"),
        lambda: store.get_timeline(s.id, "x"),
        lambda: store.get_job("x"),
        lambda: store.get_function("x"),
        lambda: store.delete_function("x"),
    ):
        with pytest.raises(NotFoundError):
            call()
    store.close()


def test_assets_deduplicate_and_gc(tmp_path: Path) -> None:
    store = Store(tmp_path / "s.sqlite3")
    assets = AssetStore(tmp_path / "blobs", store)
    a = assets.ingest_bytes(b"hello", ".png")
    b = assets.ingest_bytes(b"hello", "png")
    assert a.sha256 == b.sha256 and assets.blob_path(a).read_bytes() == b"hello"
    assert len(list((tmp_path / "blobs").rglob("*.png"))) == 1 and not list(assets.tmp_dir.iterdir())
    src = tmp_path / "x.wav"
    src.write_bytes(b"\0" * 10)
    assert assets.ingest_file(src, 100).kind == "audio"
    with pytest.raises(ValueError, match="limit"):
        assets.ingest_file(src, 5)
    assert not list(assets.tmp_dir.iterdir())  # the aborted upload left nothing behind
    assert assets.gc() == 2 and not assets.blob_path(a).exists()
    with pytest.raises(ValueError, match="escapes the asset store"):
        assets.path("../../outside", "png")
    with pytest.raises(ValueError, match="unsupported"):
        kind_of("exe")
    with pytest.raises(ValueError, match="invalid asset name"):
        check_name("../etc/passwd")
    store.close()


async def _run_limiter() -> list[int]:
    lim, peak, seen = Limiter(1), 0, []

    async def task(i: int) -> None:
        nonlocal peak
        async with lim:
            peak = max(peak, lim.active)
            seen.append(i)
            await asyncio.sleep(0.01)

    tasks = [asyncio.create_task(task(i)) for i in range(4)]
    await asyncio.sleep(0)
    assert lim.waiting >= 1
    await lim.set_limit(4)
    await asyncio.gather(*tasks)
    return [peak, len(seen)]


@pytest.mark.anyio
async def test_limiter_admits_up_to_limit_and_resizes_live() -> None:
    peak, count = await _run_limiter()
    assert count == 4 and peak >= 1


@pytest.mark.anyio
async def test_job_manager_lifecycle(tmp_path: Path) -> None:
    store = Store(tmp_path / "s.sqlite3")
    jm = JobManager(store)
    await jm.apply(RuntimeConfig())
    gate = threading.Event()

    def slow(ctx: JobContext) -> dict[str, int]:
        ctx.progress(0.5, "half")
        gate.wait(5)
        ctx.progress(1.0, "done")
        return {"n": 1}

    def boom(_ctx: JobContext) -> None:
        raise RuntimeError("kaput")

    def cancellable(ctx: JobContext) -> None:
        while True:
            ctx.progress(0.1)
            time.sleep(0.01)

    first = jm.submit(PoolName.RENDER, "render", {}, slow)
    queued = jm.submit(PoolName.RENDER, "render", {}, slow)
    await asyncio.sleep(0.1)
    assert jm.stats()["render"] == {"limit": 1, "active": 1, "waiting": 1}
    assert jm.cancel(queued.id).status is JobStatus.CANCELLED
    gate.set()
    failing = jm.submit(PoolName.AUDIO, "x", {}, boom)
    running = jm.submit(PoolName.AUDIO, "y", {}, cancellable)
    await asyncio.sleep(0.3)
    jm.cancel(running.id)
    for _ in range(50):
        if all(
            store.get_job(j.id).status in (JobStatus.DONE, JobStatus.FAILED, JobStatus.CANCELLED)
            for j in (first, failing, running)
        ):
            break
        await asyncio.sleep(0.1)
    assert store.get_job(first.id).result == {"n": 1}
    assert store.get_job(failing.id).error == "RuntimeError: kaput"
    assert store.get_job(running.id).status is JobStatus.CANCELLED
    assert jm.cancel(first.id).status is JobStatus.DONE  # finished jobs stay as they are
    store.create_job(None, "render", "orphan", {})
    assert jm.recover() == 1
    hanging = jm.submit(PoolName.STT, "z", {}, cancellable)
    await asyncio.sleep(0.1)
    await jm.shutdown()
    assert store.get_job(hanging.id).status in (JobStatus.RUNNING, JobStatus.CANCELLED)
    store.close()


def test_model_cache_reuses_and_caps_instances() -> None:
    cache, made = ModelCache(), []

    def factory() -> object:
        made.append(1)
        return object()

    with cache.lease("m", factory, 1) as a:
        assert cache.loaded() == {"m": 1}
    with cache.lease("m", factory, 1) as b:
        assert a is b
    assert len(made) == 1
    results: list[object] = []

    def worker() -> None:
        with cache.lease("m", factory, 2) as inst:
            results.append(inst)
            time.sleep(0.05)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(made) == 2  # two concurrent lanes, two instances
    with cache.lease("m", factory, 1):
        pass  # the limit went down: the surplus instance is dropped on release
    assert cache.loaded() == {"m": 1}
    assert cache.clear() == 1 and cache.loaded() == {}

    def broken() -> object:
        raise OSError("no weights")

    with pytest.raises(OSError, match="no weights"), cache.lease("bad", broken, 1):
        pass
    assert cache.loaded() == {}
