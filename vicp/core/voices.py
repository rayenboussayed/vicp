"""Voice enrollment for cloning: validation and the stored voice record.

Enrollment clips live under ``Settings.uploads_dir/voices`` - inside the
``UploadStore`` root but outside its per-session directories, because a
voice outlives the session it was enrolled from while UploadStore GC is
session-scoped. Sources are session assets resolved by ``Service.resolve``
(which routes upload-backed assets through ``UploadStore``).
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel

from .media import ffmpeg

MIN_SAMPLE_S = 3.0
MAX_SAMPLE_S = 120.0
ALLOWED_EXTS = frozenset({"wav", "mp3", "m4a"})


class Voice(BaseModel):
    """An enrolled cloning voice: one validated sample clip plus consent metadata."""

    id: str
    name: str
    model: str
    sample_path: str
    language: str | None = None
    consent: bool = True
    note: str = ""
    created_at: float


def check_consent(consent: bool) -> None:
    """Require explicit consent; refusal names consent so MCP callers see why."""
    if not consent:
        raise ValueError("voice enrollment requires explicit consent: pass consent=true to confirm consent")


def check_extension(path: Path) -> str:
    """Allowed enrollment extension for a sample path, without the dot."""
    ext = path.suffix.lower().lstrip(".")
    if ext not in ALLOWED_EXTS:
        raise ValueError(f"voice sample must be one of WAV/MP3/M4A, got .{ext or 'unknown'}")
    return ext


def check_duration(duration_s: float) -> None:
    """Enrollment clips must hold enough speech without becoming unwieldy."""
    if not MIN_SAMPLE_S <= duration_s <= MAX_SAMPLE_S:
        raise ValueError(f"voice sample must be {MIN_SAMPLE_S:.0f}s-{MAX_SAMPLE_S:.0f}s, got {duration_s:.2f}s")


def sample_duration(ffprobe: str, path: Path) -> float:
    """Probe the container duration of a sample clip."""
    info = ffmpeg.probe(ffprobe, path)
    return float(info["format"]["duration"])


def voice_dest(uploads_dir: Path, name: str, ext: str) -> Path:
    """Filesystem destination for an enrolled sample under ``uploads/voices``."""
    # Lazy import: vicp.assets imports vicp.db at runtime, so a top-level
    # import here would close the assets -> db -> voices -> assets cycle.
    from .assets import check_name

    check_name(name)
    return uploads_dir / "voices" / f"{name}.{ext}"
