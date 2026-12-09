"""Configuration.

Two layers, on purpose:

* :class:`Settings` are fixed for the life of the process and come from the environment
  (``VICP_*`` variables or a ``.env`` file): paths, network binding, secrets, binaries.
* :class:`RuntimeConfig` is live. It is stored in SQLite, edited from the dashboard and re-read by every
  process that shares the data directory (an HTTP server and a stdio server can run side by side).

An optional ``config.yaml`` file (:class:`YamlConfig`, loaded by :func:`load_yaml_config` and applied with
:func:`apply_yaml_config`, ``vicp serve --config PATH``) overlays the environment defaults of ``Settings``.
Secrets are never read from it: API keys and tokens stay in the environment.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

import yaml  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def skia_available() -> bool:
    """True when the optional ``skia`` module imports on this host."""
    return importlib.util.find_spec("skia") is not None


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
    import imageio_ffmpeg  # shipped with moviepy: a static ffmpeg when the system has none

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
    preview_scale: float = Field(
        default=1.0, gt=0, le=1, description="Scale of preview frames when the caller asks for no width (1 = native)"
    )
    preview_prefetch: int = Field(
        default=0, ge=0, description="Frames the previewer prepares ahead of the drawn one; 0 disables the ring"
    )
    preview_buffer_frames: int = Field(
        default=0, ge=0, description="Compositor preview-buffer size for previews; 0 disables the buffer"
    )
    # config.yaml sections (`vicp serve --config`): process defaults for the runtime models, the LLM,
    # the budget and checkpoints. The live copies of the model settings are in RuntimeConfig.
    stt_model: str = "small"
    tts_model: str = "tts_models/en/ljspeech/vits"
    device: Literal["auto", "cpu", "cuda"] = "auto"
    llm_provider: str | None = None
    llm_model: str | None = None
    llm_base_url: str | None = Field(default=None, description="OpenAI-compatible endpoint; no secrets")
    budget_mode: Literal["observe", "warn", "cap"] = Field(default="warn", description="How a budget is enforced")
    budget_total_usd: float = Field(default=10.0, ge=0)
    budget_reserve_ratio: float = Field(default=0.10, ge=0, le=1)
    budget_approval_threshold_usd: float = Field(default=0.50, ge=0)
    checkpoint_policy: str = Field(default="stage", description="When pipeline stages write checkpoints")
    checkpoint_dir: Path | None = Field(default=None, description="Checkpoint root; unset = the project directory")

    @field_validator("data_dir", mode="after")
    @classmethod
    def _expand(cls, value: Path) -> Path:
        """Expand user home and resolve symlinks for the data directory."""
        return value.expanduser().resolve()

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


class ServerSection(BaseModel):
    """``server`` section: network binding."""

    model_config = ConfigDict(extra="forbid")

    host: str | None = None
    port: int | None = Field(default=None, ge=1, le=65535)
    allowed_hosts: list[str] | None = None


class PathsSection(BaseModel):
    """``paths`` section: the data directory and the external binaries."""

    model_config = ConfigDict(extra="forbid")

    data_dir: Path | None = None
    ffmpeg: str | None = None
    ffprobe: str | None = None


class ModelsSection(BaseModel):
    """``models`` section: start-up defaults for the speech models and the device."""

    model_config = ConfigDict(extra="forbid")

    stt_model: str | None = None
    tts_model: str | None = None
    device: Literal["auto", "cpu", "cuda"] | None = None


class LlmSection(BaseModel):
    """``llm`` section: which model to talk to. API keys stay in the environment."""

    model_config = ConfigDict(extra="forbid")

    provider: str | None = None
    model: str | None = None
    base_url: str | None = None


class BudgetSection(BaseModel):
    """``budget`` section: defaults for :class:`vicp.core.cost_tracker.CostTracker`."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["observe", "warn", "cap"] | None = None
    total_usd: float | None = Field(default=None, ge=0)
    reserve_ratio: float | None = Field(default=None, ge=0, le=1)
    approval_threshold_usd: float | None = Field(default=None, ge=0)


class CheckpointSection(BaseModel):
    """``checkpoint`` section: where and when pipeline stages checkpoint."""

    model_config = ConfigDict(extra="forbid")

    policy: str | None = None
    dir: Path | None = None


class YamlConfig(BaseModel):
    """The optional ``config.yaml`` source: one validated section per configuration area.

    Every field defaults to unset, which means "keep the environment value": a YAML value overrides
    the ``.env``/environment default only when the file sets it, and an explicit CLI flag wins over both.
    """

    model_config = ConfigDict(extra="forbid")

    server: ServerSection = Field(default_factory=ServerSection)
    paths: PathsSection = Field(default_factory=PathsSection)
    models: ModelsSection = Field(default_factory=ModelsSection)
    llm: LlmSection = Field(default_factory=LlmSection)
    budget: BudgetSection = Field(default_factory=BudgetSection)
    checkpoint: CheckpointSection = Field(default_factory=CheckpointSection)


_SECTIONS = frozenset(YamlConfig.model_fields)
_SECRET_MARKERS = ("apikey", "token", "secret", "password")


def _looks_secret(name: object) -> bool:
    """True for an obvious secret key: ``api_key``, ``apiKey``, ``access_token``, ``client_secret``..."""
    compact = str(name).strip().lower().replace("-", "").replace("_", "")
    return any(marker in compact for marker in _SECRET_MARKERS)


def _reject_secrets(value: object, where: str) -> None:
    """Refuse secret-looking keys anywhere in the document: secrets are environment-only."""
    if isinstance(value, dict):
        for key, item in value.items():
            if _looks_secret(key):
                raise ValueError(
                    f"{where}: {key!r} looks like a secret; API keys, tokens and passwords are "
                    "environment-only (VICP_* variables or provider keys), never config.yaml"
                )
            _reject_secrets(item, f"{where}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _reject_secrets(item, f"{where}[{index}]")


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Read and validate a ``config.yaml``, returning the sections it sets as a plain mapping.

    The document is a mapping of the known sections (``server``, ``paths``, ``models``, ``llm``,
    ``budget``, ``checkpoint``); unknown sections and unknown fields are rejected. Secret-looking
    keys are rejected anywhere in the document - API keys and tokens stay in the environment.
    Raises :class:`FileNotFoundError` for a missing file and :class:`ValueError` for unreadable
    YAML or invalid values.
    """
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(str(p))
    try:
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"{p}: malformed YAML: {exc}") from exc
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"{p}: config must be a mapping of sections, got {type(raw).__name__}")
    _reject_secrets(raw, str(p))
    unknown = sorted(str(key) for key in raw if key not in _SECTIONS)
    if unknown:
        allowed = ", ".join(sorted(_SECTIONS))
        raise ValueError(f"{p}: unknown section(s) {', '.join(unknown)}; allowed sections: {allowed}")
    return YamlConfig.model_validate(raw).model_dump(exclude_unset=True)


def apply_yaml_config(settings: Settings, cfg: YamlConfig) -> Settings:
    """Return a new :class:`Settings` with ``cfg`` applied over the environment defaults.

    Precedence: a field the YAML file sets wins over the environment / ``.env`` value, and an explicit
    CLI flag wins over both (``vicp serve`` applies the file first, then its own flags). Fields the file
    does not set keep their environment value. Secrets never come from YAML, so ``token`` is untouched.
    """
    updates: dict[str, Any] = {}
    for plain in (cfg.server, cfg.paths, cfg.models):
        updates |= plain.model_dump(exclude_unset=True, exclude_none=True)
    prefixed = ((cfg.llm, "llm_"), (cfg.budget, "budget_"), (cfg.checkpoint, "checkpoint_"))
    for section, prefix in prefixed:
        updates |= {
            f"{prefix}{key}": value for key, value in section.model_dump(exclude_unset=True, exclude_none=True).items()
        }
    if not updates:
        return settings
    values = {name: getattr(settings, name) for name in type(settings).model_fields} | updates
    return Settings(**values)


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
