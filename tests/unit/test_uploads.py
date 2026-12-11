"""Filesystem uploads: plain files under ``uploads/<session>/`` via temp+rename, caps and confinement."""

from __future__ import annotations

import hashlib
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from vicp.core.db import NotFoundError
from vicp.core.service import Service

pytestmark = pytest.mark.anyio


async def _achunks(parts: list[bytes]) -> AsyncIterator[bytes]:
    for part in parts:
        yield part


async def test_chunked_streaming_round_trip(svc: Service) -> None:
    """Many small chunks assemble byte-identical; hash/size/ext/kind land in the returned info."""
    session = svc.create_session("uploads")
    parts = [b"ab", b"cdef", b"g" * 100, b"hijkl"]
    info = await svc.uploads.asave_stream(session.id, "clip.txt", _achunks(parts), 1 << 20)
    assert info.session_id == session.id and info.name == "clip.txt"
    assert info.size == sum(map(len, parts)) == 111
    assert info.sha256 == hashlib.sha256(b"".join(parts)).hexdigest()
    assert (info.ext, info.kind) == ("txt", "data")
    assert info.path.is_file() and info.path.read_bytes() == b"".join(parts)
    assert info.path.is_relative_to(svc.settings.uploads_dir)
    assert list(info.path.parent.glob("*.part")) == []


def test_save_stream_sync_writes_plain_file(sync_svc: Service) -> None:
    """The sync path streams without loading the whole body: temp+rename, no debris left."""
    session = sync_svc.create_session("sync")
    target = sync_svc.uploads.save_stream(session.id, "data.txt", [b"abc", b"def"], 1 << 20)
    assert target == sync_svc.settings.uploads_dir.resolve() / session.id / "data.txt"
    assert target.read_bytes() == b"abcdef"
    assert list(target.parent.glob("*.part")) == []


async def test_traversal_names_rejected(svc: Service, sync_svc: Service) -> None:
    """Path separators and dot games never reach the filesystem: names raise ValueError."""
    session = sync_svc.create_session("t")
    for bad in ("../evil.txt", "..\\evil.txt", "a/b.txt", "/abs.txt", "", ".", " space.txt"):
        with pytest.raises(ValueError):
            sync_svc.uploads.save_stream(session.id, bad, [b"x"], 1 << 20)
        with pytest.raises(ValueError):
            await svc.uploads.asave_stream(session.id, bad, _achunks([b"x"]), 1 << 20)
        with pytest.raises(ValueError):
            sync_svc.uploads.resolve(session.id, bad)


async def test_session_id_confinement(svc: Service, sync_svc: Service) -> None:
    """Session ids cannot escape the store or squat the reserved ``voices`` directory."""
    for bad_sid in ("", ".", "..", "voices", "a/b", "..\\evil", "../evil"):
        with pytest.raises(NotFoundError):
            sync_svc.uploads.save_stream(bad_sid, "a.txt", [b"x"], 1 << 20)
        with pytest.raises(NotFoundError):
            await svc.uploads.asave_stream(bad_sid, "a.txt", _achunks([b"x"]), 1 << 20)
        with pytest.raises(NotFoundError):
            sync_svc.uploads.delete_session(bad_sid)
    outside = sync_svc.settings.uploads_dir.parent / "evil.txt"
    with pytest.raises(NotFoundError):
        sync_svc.uploads._confine(outside)


async def test_size_cap_aborts_without_half_file(svc: Service, sync_svc: Service) -> None:
    """Past ``max_bytes`` the write raises and neither the target nor a temp file survives."""
    session = sync_svc.create_session("cap")
    with pytest.raises(ValueError, match="MiB limit"):
        sync_svc.uploads.save_stream(session.id, "big.txt", [b"ab", b"cd"], 3)
    target = sync_svc.settings.uploads_dir / session.id / "big.txt"
    assert not target.exists() and list(target.parent.glob("*.part")) == []

    session2 = svc.create_session("cap-async")
    with pytest.raises(ValueError, match="MiB limit"):
        await svc.uploads.asave_stream(session2.id, "big.txt", _achunks([b"ab", b"cd"]), 3)
    target2 = svc.settings.uploads_dir / session2.id / "big.txt"
    assert not target2.exists() and list(target2.parent.glob("*.part")) == []


async def test_service_upload_enforces_configured_cap(svc: Service) -> None:
    """``Service.upload`` passes ``max_upload_mb`` through: a 1 MiB+1 body is refused at 1 MiB."""
    session = svc.create_session("cap-wiring")
    svc.settings.max_upload_mb = 1
    big = b"x" * ((1 << 20) + 1)
    with pytest.raises(ValueError, match="MiB limit"):
        await svc.upload(session.id, "big.txt", _achunks([big]))
    assert not (svc.settings.uploads_dir / session.id / "big.txt").exists()


async def test_service_upload_meta_and_resolve_branch(svc: Service, media: dict[str, Path]) -> None:
    """``upload()`` stores ``meta={"storage": "uploads", ...}``; ``resolve()`` branches on it."""
    from tests.conftest import b64

    session = svc.create_session("meta")
    asset = await svc.upload(session.id, "data.txt", _achunks([b"abc", b"def"]))
    assert asset.meta == {"storage": "uploads", "path": f"{session.id}/data.txt", "source": "upload"}
    assert asset.size == 6 and asset.sha256 == hashlib.sha256(b"abcdef").hexdigest()
    resolved = svc.resolve(session.id, "data.txt")
    assert resolved == svc.settings.uploads_dir.resolve() / session.id / "data.txt"
    assert resolved.read_bytes() == b"abcdef"
    assert svc.store.get_blob(asset.sha256).size == 6  # placeholder blob row keys the asset

    blob_asset = svc.import_asset(session.id, "head.png", data_base64=b64(media["head"]))
    assert blob_asset.meta.get("storage") != "uploads"
    assert svc.resolve(session.id, "head.png").is_relative_to(svc.settings.blobs_dir)


async def test_resolve_confinement_and_symlink_escape(svc: Service) -> None:
    """``resolve()`` stays inside the store: missing files 404 and symlinks cannot smuggle out."""
    session = svc.create_session("resolve")
    await svc.upload(session.id, "ok.txt", _achunks([b"hi"]))
    assert svc.resolve(session.id, "ok.txt").is_relative_to(svc.settings.uploads_dir.resolve())
    with pytest.raises(NotFoundError):
        svc.resolve(session.id, "missing.txt")
    link = svc.settings.uploads_dir / session.id / "link.txt"
    link.symlink_to("/etc/hostname")
    try:
        with pytest.raises(NotFoundError):
            svc.resolve(session.id, "link.txt")
    finally:
        link.unlink(missing_ok=True)


async def test_delete_session_removes_only_its_dir(svc: Service) -> None:
    """``delete_session`` returns the file count, is idempotent, and spares ``voices/``."""
    voices_dir = svc.settings.uploads_dir / "voices"
    voices_dir.mkdir(parents=True, exist_ok=True)
    keeper = voices_dir / "alice.wav"
    keeper.write_bytes(b"voice")
    session = svc.create_session("bye")
    await svc.upload(session.id, "a.txt", _achunks([b"1"]))
    await svc.upload(session.id, "b.txt", _achunks([b"22"]))
    assert svc.uploads.delete_session(session.id) == 2
    assert not (svc.settings.uploads_dir / session.id).exists()
    assert svc.uploads.delete_session(session.id) == 0
    assert keeper.read_bytes() == b"voice"


async def test_gc_collects_temps_orphans_and_unreferenced(svc: Service) -> None:
    """``gc`` sweeps ``*.part`` temps, deleted-session dirs and unlinked files, never voices."""
    voices_dir = svc.settings.uploads_dir / "voices"
    voices_dir.mkdir(parents=True, exist_ok=True)
    (voices_dir / "keep.wav").write_bytes(b"v")

    live = svc.create_session("live")
    await svc.upload(live.id, "keep.txt", _achunks([b"keep"]))
    stray = svc.settings.uploads_dir / live.id / "stray.txt"
    stray.write_bytes(b"junk")
    (svc.settings.uploads_dir / live.id / "tmp.txt.part").write_bytes(b"half")

    dead = svc.create_session("dead")
    await svc.upload(dead.id, "old.txt", _achunks([b"old"]))
    svc.store.delete_session(dead.id)  # bypass the service hook: files orphaned on disk

    removed = svc.uploads.gc()
    assert removed >= 3  # stray + temp + the orphaned session file
    assert not stray.exists()
    assert not (svc.settings.uploads_dir / dead.id).exists()
    assert svc.resolve(live.id, "keep.txt").read_bytes() == b"keep"
    assert (voices_dir / "keep.wav").read_bytes() == b"v"
    assert svc.uploads.gc() == 0  # second sweep is a no-op
