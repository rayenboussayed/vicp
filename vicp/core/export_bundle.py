"""Export bundle (OpenMontage publishers/export_bundle): collect deliverables into a bundle dir."""

from __future__ import annotations

import json
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def build_bundle(output_dir: str | Path, files: Sequence[str | Path], manifest: dict[str, Any] | None = None) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for f in files:
        src = Path(f)
        if src.exists():
            shutil.copy2(src, out / src.name)
    if manifest is not None:
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return out
