"""Plain-filesystem upload storage for large files.

Content-addressed blobs (:mod:`vicp.assets`) deduplicate small assets, but large uploads live as regular files:
streaming a multi-gigabyte body through ``blobs/`` would hash bytes that are never deduplicated, and uploads belong
to exactly one session while blobs are shared. :class:`UploadStore` streams each upload to
``uploads/<session_id>/<name>`` through a temporary file in the same directory that is renamed into place, so a
crash never leaves a half file behind.

The database still holds one row per asset (see :meth:`vicp.db.Store.link_asset`): the writer hashes incrementally
while streaming — the hash is metadata only, the bytes live once as the plain file — and the service stores a
placeholder blob row plus ``meta={"storage": "uploads", "path": "<session>/<name>", "source": "upload"}``.
:mod:`vicp.service` resolves upload assets back here; everything else keeps using the blob store.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import shutil
import tempfile
from collections.abc import AsyncIterable, Iterable
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Self

from .assets import check_name, kind_of
from .db import NotFoundError, Store

PART_SUFFIX = ".part"
SKIP_DIRS = frozenset({"voices"})


@dataclass(frozen=True)
class UploadedFile:
    """What landed on disk after one streamed upload: location plus the metadata row inputs."""

    session_id: str
    name: str
    path: Path
    sha256: str
    size: int
    ext: str
    kind: str


class UploadWriter:
    """Streams one upload to its final plain-file home. Use as a context manager, then :meth:`commit`."""

    def __init__(self, store: UploadStore, session_id: str, name: str, max_bytes: int) -> None:
        """Validate the name and extension, then open a temp file next to the destination."""
        check_name(name)
        ext = Path(name).suffix
        if not ext:
            raise ValueError(f"asset name {name!r} needs a file extension, e.g. logo.png")
        self._store, self.session_id, self.name = store, session_id, name
        self.ext = ext.lstrip(".").lower()
        self.kind = kind_of(self.ext)
        self._max = max_bytes
        self._target = store._target(session_id, name)
        self._target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=str(self._target.parent), prefix=f"{name}.", suffix=PART_SUFFIX)
        self._file, self._tmp = os.fdopen(fd, "wb"), Path(tmp_name)
        self._hash, self.size = hashlib.sha256(), 0

    def write(self, chunk: bytes) -> None:
        """Append one chunk; past ``max_bytes`` raises and the context manager drops the temp file."""
        self.size += len(chunk)
        if self.size > self._max:
            raise ValueError(f"asset larger than the {self._max // (1 << 20)} MiB limit")
        self._hash.update(chunk)
        self._file.write(chunk)

    def commit(self) -> UploadedFile:
        """Rename the temp file into place and describe what landed."""
        self._file.close()
        self._tmp.replace(self._target)
        return UploadedFile(
            session_id=self.session_id,
            name=self.name,
            path=self._target,
            sha256=self._hash.hexdigest(),
            size=self.size,
            ext=self.ext,
            kind=self.kind,
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, _exc_type: type[BaseException] | None, _exc: BaseException | None, _tb: TracebackType | None
    ) -> None:
        """Close the writer and drop the temp file (exit args unused, kept for protocol)."""
        self._file.close()
        self._tmp.unlink(missing_ok=True)


class UploadStore:
    """Owns ``uploads/``: one directory per session, plain files, temp+rename writes, confined resolution."""

    def __init__(self, root: Path, store: Store) -> None:
        self.root, self._store = root, store
        self._base = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def writer(self, session_id: str, name: str, max_bytes: int) -> UploadWriter:
        """Open a streaming writer for one upload (see :class:`UploadWriter`)."""
        return UploadWriter(self, session_id, name, max_bytes)

    def save_stream(self, session_id: str, name: str, chunks: Iterable[bytes], max_bytes: int) -> Path:
        """Stream sync ``chunks`` to ``uploads/<session_id>/<name>``: constant memory whatever the total size."""
        with self.writer(session_id, name, max_bytes) as w:
            for chunk in chunks:
                w.write(chunk)
            return w.commit().path

    async def asave_stream(
        self, session_id: str, name: str, chunks: AsyncIterable[bytes], max_bytes: int
    ) -> UploadedFile:
        """Stream async ``chunks`` (e.g. an HTTP body) to ``uploads/<session_id>/<name>``."""
        with self.writer(session_id, name, max_bytes) as w:
            async for chunk in chunks:
                w.write(chunk)
            return w.commit()

    def _target(self, session_id: str, name: str) -> Path:
        """Validated absolute destination; ``ValueError`` for bad names, ``NotFoundError`` on escape."""
        check_name(name)
        return self._confine(self._session_dir(session_id) / name)

    def _session_dir(self, session_id: str) -> Path:
        """Validated absolute session directory; ``NotFoundError`` on escape or reserved names."""
        if (
            not session_id
            or session_id in SKIP_DIRS
            or session_id in {".", ".."}
            or "/" in session_id
            or "\\" in session_id
        ):
            raise NotFoundError(f"invalid session id: {session_id!r}")
        confined = self._confine(self.root / session_id)
        if confined.parent != self._base:
            raise NotFoundError(f"invalid session id: {session_id!r}")
        return confined

    def _confine(self, candidate: Path) -> Path:
        """Resolve ``candidate`` and refuse anything outside the store root."""
        resolved = candidate.resolve()
        if not resolved.is_relative_to(self._base):
            raise NotFoundError(f"path escapes the upload store: {candidate}")
        return resolved

    def resolve(self, session_id: str, name: str) -> Path:
        """Absolute path of a stored upload; ``NotFoundError`` when it escaped or is missing."""
        target = self._target(session_id, name)
        if not target.is_file():
            raise NotFoundError(f"upload {name!r} not found in session {session_id}")
        return target

    def delete_session(self, session_id: str) -> int:
        """Remove a session's upload directory; returns files removed (0 when nothing was stored)."""
        session_dir = self._session_dir(session_id)
        if not session_dir.is_dir():
            session_dir.unlink(missing_ok=True)
            return 0
        count = sum(1 for path in session_dir.rglob("*") if path.is_file())
        shutil.rmtree(session_dir)
        return count

    def gc(self) -> int:
        """Collect temp files, uploads of deleted sessions, and files no asset references. Returns files removed."""
        removed = 0
        for tmp in sorted(self.root.rglob(f"*{PART_SUFFIX}")):
            with contextlib.suppress(OSError):
                tmp.unlink()
                removed += 1
        for child in sorted(self.root.iterdir()):
            if child.name in SKIP_DIRS or not child.is_dir():
                continue
            try:
                self._store.get_session(child.name)
            except NotFoundError:
                removed += sum(1 for path in child.rglob("*") if path.is_file())
                shutil.rmtree(child)
                continue
            expected = {
                f"{child.name}/{asset.name}"
                for asset in self._store.list_assets(child.name)
                if asset.meta.get("storage") == "uploads"
            }
            for path in sorted(child.iterdir()):
                if not path.is_file():
                    continue
                if path.relative_to(self.root).as_posix() not in expected:
                    with contextlib.suppress(OSError):
                        path.unlink()
                        removed += 1
        return removed
