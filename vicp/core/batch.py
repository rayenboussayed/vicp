"""Batch processing over session assets with a content-hash cache (ffmpeg-skill batch).

A recipe is an ordered list of ffmpeg_tools operations applied to every
matching asset; each step's output feeds the next. The cache is keyed by the
input asset's SHA-256 plus a canonical digest of the recipe, so a re-run only
processes inputs or steps that changed. Recurring ("watch") runs are the
automation server's job, not a blocking loop inside a render job.

Pure logic: planning and naming live here, execution lives in the Service.
"""

from __future__ import annotations

import fnmatch
import hashlib
import inspect
import json
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import Field, field_validator, model_validator

from .media import ffmpeg_tools
from .schemas import Strict

BATCH_CACHE_DOC = "batch.cache"

# Every tool below takes input_path= and output_path=, so a recipe step is the
# tool name plus its extra keyword arguments. A test keeps this list honest.
ALLOWED_STEPS: frozenset[str] = frozenset(
    {
        "apply_grade",
        "cut_ranges",
        "deinterlace",
        "denoise_video",
        "export_preset",
        "freeze_frame",
        "legalize_range",
        "loop_clip",
        "make_proxy",
        "pad_timeline",
        "redact_rect",
        "reverse_media",
        "speed_ramp",
        "stabilize_video",
        "straighten",
        "tone_map_to_sdr",
    }
)


class BatchStep(Strict):
    """One ffmpeg_tools operation; input/output paths are supplied by the runner."""

    tool: str
    args: dict[str, Any] = Field(default_factory=dict)

    @field_validator("tool")
    @classmethod
    def _known(cls, value: str) -> str:
        if value not in ALLOWED_STEPS:
            raise ValueError(f"unknown batch step {value!r}")
        return value

    @model_validator(mode="after")
    def _bindable(self) -> BatchStep:
        if "input_path" in self.args or "output_path" in self.args:
            raise ValueError("input_path/output_path are supplied by the batch runner")
        try:
            inspect.signature(getattr(ffmpeg_tools, self.tool)).bind(
                input_path=Path("in.mp4"), output_path=Path("out.mp4"), **self.args
            )
        except TypeError as exc:
            raise ValueError(f"step {self.tool}: {exc}") from exc
        return self


class BatchRecipe(Strict):
    """Which assets to process (``glob``), what to run (``steps``) and how to name outputs."""

    glob: str = Field("*", min_length=1, max_length=128, description="Asset-name glob, e.g. '*.mp4'")
    suffix: str = Field("_batch", max_length=40)
    output_ext: str | None = Field(None, max_length=10, description="Final extension; defaults to the input's")
    skip_outputs: bool = Field(True, description="Never re-process assets this recipe produced (stem ends with suffix)")
    steps: list[BatchStep] = Field(min_length=1, max_length=20)

    @field_validator("glob")
    @classmethod
    def _name_glob(cls, value: str) -> str:
        if "/" in value or "\\" in value or ".." in value:
            raise ValueError("glob matches asset names, not paths")
        return value

    @field_validator("suffix", "output_ext")
    @classmethod
    def _name_part(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if "/" in value or "\\" in value or ".." in value:
            raise ValueError("output naming parts match asset names, not paths")
        return value

    def digest(self) -> str:
        """Canonical recipe hash (sorted keys, so arg order does not matter)."""
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()

    def matches(self, asset_name: str) -> bool:
        if self.skip_outputs and self.suffix and Path(asset_name).stem.endswith(self.suffix):
            return False  # our own output would otherwise feed the next run
        return fnmatch.fnmatchcase(asset_name, self.glob)

    def output_name(self, asset_name: str) -> str:
        stem = Path(asset_name).stem
        ext = self.output_ext or Path(asset_name).suffix or ".mp4"
        return f"{stem}{self.suffix}{ext if ext.startswith('.') else '.' + ext}"


def cache_key(asset_sha256: str, recipe: BatchRecipe) -> str:
    """One item's cache identity: input content plus recipe."""
    return hashlib.sha256(f"{asset_sha256}:{recipe.digest()}".encode()).hexdigest()[:32]


def plan_batch(
    assets: Sequence[tuple[str, str]],
    recipe: BatchRecipe,
    cache: Mapping[str, str],
    *,
    known: Collection[str],
    force: bool = False,
) -> dict[str, Any]:
    """Match assets against the recipe, marking each item cached or pending.

    A cache hit only counts while its output asset still exists (``known``).
    ``force`` ignores the cache entirely.
    """
    items: list[dict[str, Any]] = []
    for name, sha256 in assets:
        if not recipe.matches(name):
            continue
        key = cache_key(sha256, recipe)
        cached_as = None if force else cache.get(key)
        if cached_as is not None and cached_as not in known:
            cached_as = None  # the cached output was deleted
        items.append(
            {
                "asset": name,
                "key": key,
                "output": recipe.output_name(name),
                "cached_as": cached_as,
                "status": "cached" if cached_as else "pending",
            }
        )
    return {
        "recipe": recipe.digest(),
        "items": items,
        "pending": sum(item["status"] == "pending" for item in items),
        "cached": sum(item["status"] == "cached" for item in items),
    }
