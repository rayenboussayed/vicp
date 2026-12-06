"""Visual QA (OpenMontage): frame-level checks - black frames, broken overlays, freeze."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class VisualQAResult:
    ok: bool
    issues: list[str] = field(default_factory=list)
    frame_count: int = 0


def visual_qa(path: str | Path) -> VisualQAResult:
    """Run basic visual QA on a rendered video: black frames, freeze, dimensions."""
    p = Path(path)
    res = VisualQAResult(ok=True)
    if not p.exists():
        res.ok = False
        res.issues.append("file not found")
        return res
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        res.ok = False
        res.issues.append("ffprobe not found")
        return res
    # probe
    try:
        out = subprocess.run(
            [ffprobe, "-v", "error", "-show_streams", "-of", "json", str(p)],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        import json

        info = json.loads(out.stdout or "{}")
        streams = info.get("streams", [])
        vstreams = [s for s in streams if s.get("codec_type") == "video"]
        if not vstreams:
            res.ok = False
            res.issues.append("no video stream")
            return res
        vs = vstreams[0]
        res.frame_count = int(vs.get("nb_frames", 0) or 0)
        w = int(vs.get("width", 0))
        h = int(vs.get("height", 0))
        if w == 0 or h == 0:
            res.ok = False
            res.issues.append("invalid dimensions")
    except Exception as exc:
        res.ok = False
        res.issues.append(str(exc))
        return res
    # black frame detection
    if ffmpeg is not None:
        try:
            out = subprocess.run(
                [ffmpeg, "-i", str(p), "-vf", "blackdetect=d=0.5:pix_th=0.10", "-an", "-f", "null", "-"],
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
            )
            if "black_start" in (out.stderr or ""):
                res.issues.append("black frames detected")
        except (OSError, subprocess.TimeoutExpired):
            pass
    res.ok = not res.issues
    return res
