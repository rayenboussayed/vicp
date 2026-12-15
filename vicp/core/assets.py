"""Content-addressed asset storage.

Every file is stored once under its SHA-256 (``blobs/ab/abcdef….ext``); sessions hold named references to
blobs. Uploading the same bytes twice, from any session, costs one copy on disk. Writes stream through a
temporary file on the same filesystem and are renamed into place, so a crash never leaves a half blob.
"""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from pathlib import Path
from types import TracebackType
from typing import Self

from .db import Blob, Store

KINDS: dict[str, frozenset[str]] = {
    "image": frozenset({"png", "jpg", "jpeg", "webp", "gif", "bmp", "tif", "tiff", "svg"}),
    "video": frozenset({"mp4", "mov", "mkv", "webm", "avi", "m4v"}),
    "audio": frozenset({"wav", "mp3", "flac", "ogg", "m4a", "aac", "opus"}),
    "font": frozenset({"ttf", "otf", "ttc"}),
    "model3d": frozenset({"glb", "gltf", "obj", "stl"}),
    "hdri": frozenset({"hdr", "exr"}),
    "data": frozenset({"json", "otio", "srt", "vtt", "ass", "txt", "csv", "xml", "html"}),
}
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
CHUNK = 1 << 20


def kind_of(ext: str) -> str:
    """Asset kind for a file extension; unknown extensions are refused."""
    ext = ext.lower().lstrip(".")
    for kind, exts in KINDS.items():
        if ext in exts:
            return kind
    raise ValueError(f"unsupported file type .{ext}")


def check_name(name: str) -> str:
    if not NAME_RE.fullmatch(name):
        raise ValueError(f"invalid asset name {name!r}: use letters, digits, '.', '_' or '-' (max 128)")
    return name


class _StreamingWriter:
    """Shared streaming-writer base: temp file + sha256 + size cap + cleanup.

    Both :class:`BlobWriter` and :class:`vicp.uploads.UploadWriter` derive from this; only their
    ``commit()`` (destination + returned record) differs.
    """

    def __init__(self, tmp_dir: Path, max_bytes: int) -> None:
        self._max = max_bytes
        tmp_dir.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(dir=str(tmp_dir), suffix=".part")
        self._file, self._tmp = os.fdopen(fd, "wb"), Path(name)
        self._hash, self.size = hashlib.sha256(), 0

    def write(self, chunk: bytes) -> None:
        self.size += len(chunk)
        if self.size > self._max:
            raise ValueError(f"asset larger than the {self._max // (1 << 20)} MiB limit")
        self._hash.update(chunk)
        self._file.write(chunk)

    @property
    def sha256(self) -> str:
        return self._hash.hexdigest()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, _exc_type: type[BaseException] | None, _exc: BaseException | None, _tb: TracebackType | None
    ) -> None:
        """Close the writer and drop the temp file (exit args unused, kept for protocol)."""
        self._file.close()
        self._tmp.unlink(missing_ok=True)


class BlobWriter(_StreamingWriter):
    """Streams bytes into the store while hashing them. Use as a context manager, then :meth:`commit`."""

    def __init__(self, assets: AssetStore, ext: str, max_bytes: int) -> None:
        self._assets = assets
        self._ext = ext.lower().lstrip(".")
        self._kind = kind_of(self._ext)
        super().__init__(assets.tmp_dir, max_bytes)

    def commit(self) -> Blob:
        self._file.close()
        sha = self._hash.hexdigest()
        dest = self._assets.path(sha, self._ext)
        if dest.exists():
            self._tmp.unlink()
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            self._tmp.replace(dest)
        return self._assets.store.put_blob(sha, self.size, self._ext, self._kind)


class AssetStore:
    def __init__(self, root: Path, store: Store) -> None:
        self.root, self.store = root, store
        self.tmp_dir = root / "tmp"
        self.tmp_dir.mkdir(parents=True, exist_ok=True)

    def path(self, sha256: str, ext: str) -> Path:
        dest = self.root / sha256[:2] / f"{sha256}.{ext}"
        if not dest.resolve().is_relative_to(self.root.resolve()):
            raise ValueError(f"blob path escapes the asset store: {sha256!r}")
        return dest

    def blob_path(self, blob: Blob) -> Path:
        return self.path(blob.sha256, blob.ext)

    def writer(self, ext: str, max_bytes: int) -> BlobWriter:
        return BlobWriter(self, ext, max_bytes)

    def ingest_bytes(self, data: bytes, ext: str) -> Blob:
        with self.writer(ext, max(len(data), 1)) as w:
            w.write(data)
            return w.commit()

    def ingest_file(self, src: Path, max_bytes: int, ext: str | None = None) -> Blob:
        with self.writer(ext or src.suffix, max_bytes) as w, src.open("rb") as f:
            while chunk := f.read(CHUNK):
                w.write(chunk)
            return w.commit()

    def gc(self) -> int:
        """Delete blobs no session references any more. Returns how many were removed."""
        orphans = self.store.orphan_blobs()
        for blob in orphans:
            self.blob_path(blob).unlink(missing_ok=True)
            self.store.delete_blob(blob.sha256)
        return len(orphans)
