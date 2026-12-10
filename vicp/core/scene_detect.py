"""Scene detection: PySceneDetect ContentDetector when installed, else ffmpeg's scene filter."""

from __future__ import annotations

import importlib
import importlib.util
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ContentDetector's native threshold units are weighted HSV frame-difference
# scores (upstream default 27.0), unlike ffmpeg's relative 0..1 scene score.
# The scale anchors vicp's default (0.3) on the upstream default (27.0), so
# installing the analysis extra does not silently change default sensitivity.
_CONTENT_THRESHOLD_SCALE = 27.0 / 0.3


@dataclass
class Scene:
    start_s: float
    end_s: float

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end_s - self.start_s)


@dataclass
class SceneDetection:
    scenes: list[Scene] = field(default_factory=list)
    threshold: float = 0.3

    @property
    def count(self) -> int:
        return len(self.scenes)


def _scenedetect_available() -> bool:
    # Lazy probe (never a top-level import): scenedetect/opencv are heavy and
    # optional (vicp[analysis]); detection must still work without them.
    return importlib.util.find_spec("scenedetect") is not None


def _content_threshold(threshold: float) -> float:
    """Map vicp's ffmpeg-style ``threshold`` onto ContentDetector units.

    Existing callers use the historical ffmpeg scale (a relative scene score,
    default 0.3, range 0..1). ContentDetector compares a weighted HSV content
    difference against a native threshold whose upstream default is 27.0; the
    scale is anchored so vicp's default maps onto it (0.3 -> 27.0, hence
    ``threshold * 90``). Values above 1.0 cannot be ffmpeg scores and are
    taken as native ContentDetector units. ``SceneDetection.threshold``
    always echoes the caller's value unchanged.
    """
    return threshold * _CONTENT_THRESHOLD_SCALE if threshold <= 1.0 else threshold


def _timecode_seconds(value: Any) -> float:
    """Seconds for a PySceneDetect timecode across versions.

    0.7 exposes a ``seconds`` property (``get_seconds()`` is deprecated there
    and warns); earlier releases only have ``get_seconds()``.
    """
    seconds = getattr(value, "seconds", None)
    if seconds is None:
        seconds = value.get_seconds()
    return float(seconds)


def _detect_with_scenedetect(path: Path, threshold: float) -> SceneDetection:
    """Detect scenes with PySceneDetect's ContentDetector.

    Raises whatever the import/detection raises; the caller falls back to ffmpeg.
    """
    # Dynamic import (the repo's pattern for optional engines): a static import
    # would fail mypy whenever the analysis extra is not installed, because
    # scenedetect is not listed in the mypy overrides.
    module: Any = importlib.import_module("scenedetect")
    detector = module.ContentDetector(threshold=_content_threshold(threshold))
    pairs = module.detect(str(path), detector)
    scenes = [Scene(_timecode_seconds(start), _timecode_seconds(end)) for start, end in pairs]
    return SceneDetection(scenes=scenes, threshold=threshold)


def detect_scenes(path: str | Path, threshold: float = 0.3) -> SceneDetection:
    """Return scene boundaries for ``path`` (best-effort, never raises for bad media).

    ``threshold`` is the historical ffmpeg-style relative scene score (0..1,
    default 0.3); see :func:`_content_threshold` for how it maps onto
    PySceneDetect's native units when that engine is used; on the ffmpeg
    fallback the value is used verbatim as the scene score. A missing file, a
    missing/broken PySceneDetect install, or a missing ffmpeg all yield an
    empty ``SceneDetection``, matching the previous ffmpeg-only behaviour.
    """
    if not Path(path).exists():
        return SceneDetection(threshold=threshold)
    detected: SceneDetection | None = None
    if _scenedetect_available():
        try:
            detected = _detect_with_scenedetect(Path(path), threshold)
        except Exception:
            # PySceneDetect is an optional accelerator: any failure (broken opencv
            # backend, unreadable video, ...) falls back to the ffmpeg path below
            # instead of failing the caller. This module has no logger; the ffmpeg
            # result is deliberately indistinguishable from a PySceneDetect result.
            detected = None
    if detected is not None:
        return detected
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return SceneDetection(threshold=threshold)
    try:
        out = subprocess.run(
            [
                ffmpeg,
                "-i",
                str(path),
                "-filter_complex",
                f"select='gt(scene,{threshold})',metadata=print:file=-",
                "-an",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return SceneDetection(threshold=threshold)
    cuts: list[float] = []
    for line in (out.stdout or "").splitlines():
        if "pts_time:" in line:
            try:
                cuts.append(float(line.split("pts_time:")[1].split()[0]))
            except (ValueError, IndexError):
                continue
    cuts = sorted(set(cuts))
    scenes: list[Scene] = []
    prev = 0.0
    for c in cuts:
        if c > prev:
            scenes.append(Scene(prev, c))
            prev = c
    return SceneDetection(scenes=scenes, threshold=threshold)
