"""Scene detection via ffmpeg's scene filter (OpenMontage analysis tool #56)."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path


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


def detect_scenes(path: str | Path, threshold: float = 0.3) -> SceneDetection:
    """Return scene boundaries using ffmpeg ``select='gt(scene,threshold)'``."""
    if not Path(path).exists():
        return SceneDetection(threshold=threshold)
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
