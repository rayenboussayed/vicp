"""Source-media inspection: probe a file with ffprobe before planning with it."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def inspect_media(path: str | Path) -> dict[str, Any]:
    """Probe a media file via ffprobe. Returns {} on failure."""
    import shutil
    import subprocess

    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        return {}
    try:
        out = subprocess.run(
            [ffprobe, "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if out.returncode != 0:
            return {}
        result = json.loads(out.stdout or "{}")
        return result if isinstance(result, dict) else {}
    except (OSError, json.JSONDecodeError, subprocess.TimeoutExpired):
        return {}
