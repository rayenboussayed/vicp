"""Audio enhancement: noise reduction + normalization (OpenMontage)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any


def enhance(
    path: str | Path, output: str | Path, *, denoise: bool = True, normalize_lufs: float = -16.0
) -> dict[str, Any]:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return {"ok": False, "error": "ffmpeg not found"}
    filters: list[str] = []
    if denoise:
        filters.append("afftdn=nf=-25")
    filters.append(f"loudnorm=I={normalize_lufs}:TP=-1.5:LRA=11")
    try:
        out = subprocess.run(
            [ffmpeg, "-y", "-i", str(path), "-af", ",".join(filters), str(output)],
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
        return {"ok": out.returncode == 0, "returncode": out.returncode}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "error": str(exc)}
