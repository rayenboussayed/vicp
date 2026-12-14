"""Configuration.

Two layers, on purpose:

* :class:`Settings` are fixed for the life of the process and come from the environment
  (``VICP_*`` variables or a ``.env`` file): paths, network binding, secrets, binaries.
* :class:`RuntimeConfig` is live. It is stored in SQLite, edited from the dashboard and re-read by every
  process that shares the data directory (an HTTP server and a stdio server can run side by side).
"""

from __future__ import annotations

import importlib.util
import os
import shutil
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def skia_available() -> bool:
    """True when the optional ``skia`` module imports on this host."""
    if importlib.util.find_spec("skia") is None:
        return False
    try:
        import skia  # noqa: F401

        return True
    except (ImportError, OSError):  # pragma: no cover
        return False  # pragma: no cover


class PoolName(StrEnum):
    """Work queues. Each one runs at most ``RuntimeConfig.concurrency[pool]`` jobs at a time."""

    RENDER = "render"
    TTS = "tts"
    STT = "stt"
    AUDIO = "audio"
    BLENDER = "blender"
    EVAL = "eval"
    INSTALL = "install"


def _which(name: str) -> str:
    return shutil.which(name) or name


def _ffmpeg() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    import imageio_ffmpeg  # static ffmpeg binary from the imageio-ffmpeg package when the system has none

    return str(imageio_ffmpeg.get_ffmpeg_exe())


class Settings(BaseSettings):
    """Process settings, read once at start-up."""

    model_config = SettingsConfigDict(env_prefix="VICP_", env_file=".env", extra="ignore")

    data_dir: Path = Field(default_factory=lambda: Path.home() / ".vicp")
    host: str = "127.0.0.1"
    port: int = Field(default=8765, ge=1, le=65535)
    token: SecretStr | None = None
    allowed_hosts: list[str] = Field(default_factory=list, description="Extra Host headers accepted by /mcp")
    ffmpeg: str = Field(default_factory=_ffmpeg)
    ffprobe: str = Field(default_factory=lambda: _which("ffprobe"))
    blender: str | None = Field(default=None, description="Blender binary; unset = the bpy module of this Python")
    import_roots: list[Path] = Field(default_factory=list, description="Server folders asset_import may read")
    max_upload_mb: int = Field(default=4096, ge=1)
    inline_upload_mb: int = Field(default=3, ge=1, le=3, description="Base64 imports; MCP caps bodies at 4 MiB")
    max_document_mb: int = Field(default=32, ge=1, description="Largest editor document (Canvas/Color/Corpus state)")
    local_save_max_mb: int = Field(
        default=0,
        ge=0,
        description="Cap (MiB) for persisting locally rendered outputs to the blob store; "
        "0 = no cap beyond the 1 TiB sanity bound",
    )

    @field_validator("data_dir", mode="after")
    @classmethod
    def _expand(cls, value: Path) -> Path:
        """Expand user home and resolve symlinks for the data directory."""
        return value.expanduser().resolve()

    @field_validator("token", mode="after")
    @classmethod
    def _empty_token_is_unset(cls, value: SecretStr | None) -> SecretStr | None:
        """A blank token (the stock .env.example default) means no token.

        Without this, ``VICP_TOKEN=`` in a copied .env yields ``SecretStr("")``:
        falsy in the Guard (auth open) yet non-None at the public-bind check,
        so the server could start on 0.0.0.0 with no authentication at all.
        """
        if value is not None and not value.get_secret_value().strip():
            return None
        return value

    @property
    def db_path(self) -> Path:
        return self.data_dir / "vicp.sqlite3"

    @property
    def blobs_dir(self) -> Path:
        return self.data_dir / "blobs"

    @property
    def uploads_dir(self) -> Path:
        """Large session uploads as plain files (not content-addressed blobs)."""
        return self.data_dir / "uploads"

    @property
    def voices_dir(self) -> Path:
        """Voice-clone reference audio, kept out of per-session upload GC."""
        return self.uploads_dir / "voices"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def fonts_dir(self) -> Path:
        return self.data_dir / "fonts"

    @property
    def graphics_backend(self) -> str:
        """Preferred 2D graphics backend: ``pillow`` (default) or ``skia``.

        Skia requires the optional ``graphics`` extra and the system ``libegl1``
        package; if skia cannot be imported the value is forced to ``pillow``.
        """
        requested = os.environ.get("VICP_GRAPHICS_BACKEND", "pillow").strip().lower()
        if requested == "skia" and skia_available():
            return "skia"
        return "pillow"

    @property
    def work_dir(self) -> Path:
        return self.data_dir / "work"

    def ensure_dirs(self) -> None:
        paths = (
            self.data_dir,
            self.blobs_dir,
            self.models_dir,
            self.fonts_dir,
            self.work_dir,
            self.uploads_dir,
            self.voices_dir,
        )
        for path in paths:
            path.mkdir(parents=True, exist_ok=True)


def _default_concurrency() -> dict[PoolName, int]:
    # Models and renders are memory heavy: one at a time unless the operator raises it.
    return {pool: 2 if pool is PoolName.AUDIO else 1 for pool in PoolName}


Encoder = Literal["auto", "libx264", "h264_nvenc", "h264_qsv", "h264_videotoolbox"]
Preset = Literal["ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow"]


class RuntimeConfig(BaseModel):
    """Live configuration, persisted in SQLite and editable from the dashboard."""

    model_config = ConfigDict(validate_assignment=True, extra="forbid")

    mcp_enabled: bool = True
    concurrency: dict[PoolName, int] = Field(default_factory=_default_concurrency)
    render_workers: int = Field(default_factory=lambda: max(1, (os.cpu_count() or 2) // 2), ge=1, le=64)
    encoder: Encoder = "auto"
    crf: int = Field(default=18, ge=0, le=51)
    preset: Preset = "veryfast"
    device: Literal["auto", "cpu", "cuda"] = "auto"
    eval_enabled: bool = True
    eval_timeout_s: float = Field(default=120.0, gt=0, le=3600)
    eval_memory_mb: int = Field(default=2048, ge=128)
    stt_model: str = "small"
    tts_model: str = "tts_models/en/ljspeech/vits"
    auto_install_models: bool = True
    coqui_tos_agreed: bool = False
    loudness_lufs: float = Field(default=-14.0, ge=-40, le=-5)

    @field_validator("concurrency", mode="after")
    @classmethod
    def _complete(cls, value: dict[PoolName, int]) -> dict[PoolName, int]:
        """Merge user concurrency with defaults and validate the 1-64 range."""
        merged = _default_concurrency() | value
        if any(not 1 <= n <= 64 for n in merged.values()):
            raise ValueError("concurrency must be between 1 and 64")
        return merged
