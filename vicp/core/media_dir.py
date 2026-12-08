"""Media directory (fframes features #13/#14: ``include_media_dir!`` and the runtime ``MediaDirectory``).

fframes can embed a folder of media into the binary at compile time (``include_media_dir!``: fonts
registered by family, audio decoded to mono unless the ``stereo`` option is set) and keeps large or
changing files, such as video sources, in a runtime folder (``MediaDirectory``). This module is the
pure-Python analog: :class:`MediaDirectory` scans a folder and classifies every file by extension,
:func:`embed_plan` summarises what an embed step would bake in, and :func:`stereo_decode_plan`
returns the ffmpeg arguments that normalise an audio asset to 16-bit PCM.

Only the standard library is used; there are no framework dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from stat import S_ISREG

IMAGE_EXT: set[str] = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff", ".avif"}
AUDIO_EXT: set[str] = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus"}
VIDEO_EXT: set[str] = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
FONT_EXT: set[str] = {".ttf", ".otf", ".woff", ".woff2"}
SUBTITLES_EXT: set[str] = {".vtt", ".srt", ".ass", ".ssa"}
#: Lottie animations are JSON documents (fframes' ``lottie`` feature), so ``.json`` maps here.
LOTTIE_EXT: set[str] = {".json"}

_MEDIA_EXTS: tuple[tuple[str, set[str]], ...] = (
    ("image", IMAGE_EXT),
    ("audio", AUDIO_EXT),
    ("video", VIDEO_EXT),
    ("font", FONT_EXT),
    ("subtitles", SUBTITLES_EXT),
    ("lottie", LOTTIE_EXT),
)

#: Every media kind, in display order.
KINDS: tuple[str, ...] = tuple(kind for kind, _exts in _MEDIA_EXTS)

#: Lower-case extension (with the dot) -> media kind.
EXT_KINDS: dict[str, str] = {ext: kind for kind, exts in _MEDIA_EXTS for ext in exts}


@dataclass
class MediaEntry:
    """One media file found in a directory.

    Attributes:
        name: Path relative to the directory root, in POSIX form (``audio/voice.mp3``).
        path: Absolute filesystem path, with symlinks resolved.
        kind: Media kind: ``image``, ``audio``, ``video``, ``font``, ``subtitles`` or ``lottie``.
        size_bytes: File size in bytes.
    """

    name: str
    path: str
    kind: str
    size_bytes: int


def _kind_of(name: str) -> str | None:
    """Media kind for a file name's extension, or ``None`` when the extension is unknown."""
    return EXT_KINDS.get(Path(name).suffix.lower())


class MediaDirectory:
    """A folder of media files scanned at runtime (fframes' ``MediaDirectory``).

    The folder may not exist yet: it is the runtime home of large or changing files, so a
    missing folder simply scans as empty. Nothing is cached; every lookup re-reads the folder,
    so files added or replaced while a video renders are seen.

    Args:
        root: Folder that holds the media files.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser()
        self._base = self.root.resolve()

    def _entry(self, path: Path) -> MediaEntry | None:
        """Entry for one path, or ``None`` when it escapes the root or is not a known media file."""
        resolved = path.resolve()
        if not resolved.is_relative_to(self._base):
            return None
        try:
            info = resolved.stat()
        except OSError:  # dangling symlink, symlink loop or a file that vanished mid-scan
            return None
        kind = _kind_of(resolved.name)
        if not S_ISREG(info.st_mode) or kind is None:
            return None
        return MediaEntry(
            name=resolved.relative_to(self._base).as_posix(),
            path=str(resolved),
            kind=kind,
            size_bytes=info.st_size,
        )

    def scan(self) -> list[MediaEntry]:
        """Every media file under the root, sorted by name; unknown extensions are skipped."""
        entries = (self._entry(path) for path in self._base.rglob("*"))
        return sorted((entry for entry in entries if entry is not None), key=lambda entry: entry.name)

    def get(self, name: str) -> MediaEntry | None:
        """Entry for a root-relative ``name`` such as ``audio/voice.mp3``, or ``None``.

        Absolute names, names with a ``..`` component and anything that resolves outside the
        root (for example a symlink pointing elsewhere) are refused.
        """
        if not name or "\x00" in name:
            return None
        rel = Path(name)
        if rel.is_absolute() or rel.drive or ".." in rel.parts:
            return None
        return self._entry(self._base / rel)

    def by_kind(self, kind: str) -> list[MediaEntry]:
        """Every entry of ``kind``, sorted by name; an unknown kind yields an empty list."""
        return [entry for entry in self.scan() if entry.kind == kind]

    def manifest(self) -> dict[str, list[str]]:
        """Names grouped by kind in :data:`KINDS` order; kinds with no files are omitted."""
        grouped: dict[str, list[str]] = {}
        for entry in self.scan():
            grouped.setdefault(entry.kind, []).append(entry.name)
        return {kind: grouped[kind] for kind in KINDS if kind in grouped}


def embed_plan(entries: list[MediaEntry]) -> dict[str, int]:
    """What ``include_media_dir!`` would embed: file counts and total bytes per kind.

    Returns a flat mapping with ``<kind>_count`` and ``<kind>_bytes`` for every kind in
    :data:`KINDS` (zero when absent), plus ``total_count`` and ``total_bytes``. Entries are
    counted as given, so passing a scan result covers the whole folder.

    Raises:
        ValueError: If an entry has a kind outside :data:`KINDS`.
    """
    plan = {f"{kind}_{unit}": 0 for kind in KINDS for unit in ("count", "bytes")}
    for entry in entries:
        if entry.kind not in KINDS:
            raise ValueError(f"unknown media kind {entry.kind!r}")
        plan[f"{entry.kind}_count"] += 1
        plan[f"{entry.kind}_bytes"] += entry.size_bytes
    plan["total_count"] = len(entries)
    plan["total_bytes"] = sum(entry.size_bytes for entry in entries)
    return plan


def stereo_decode_plan(entry: MediaEntry, *, stereo: bool = False) -> list[str]:
    """ffmpeg arguments that decode an audio asset to 16-bit PCM WAV on stdout.

    Mono by default, the way voices are mixed; ``stereo=True`` keeps two channels (the
    ``stereo`` option of fframes' ``include_media_dir!``). The list is everything after the
    ``ffmpeg`` binary: ``ffmpeg -i voice.mp3 -vn -ac 1 -c:a pcm_s16le -f wav -``.

    Raises:
        ValueError: If ``entry`` is not an audio file.
    """
    if entry.kind != "audio":
        raise ValueError(f"{entry.name!r} is {entry.kind!r}, not audio")
    return ["-i", entry.path, "-vn", "-ac", "2" if stereo else "1", "-c:a", "pcm_s16le", "-f", "wav", "-"]


def to_dict(entry: MediaEntry) -> dict[str, str | int]:
    """JSON-safe mapping of ``entry``, with its fields in declaration order."""
    return {"name": entry.name, "path": entry.path, "kind": entry.kind, "size_bytes": entry.size_bytes}
