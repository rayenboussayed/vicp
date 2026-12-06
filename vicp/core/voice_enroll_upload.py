"""Voice enrollment using UploadStore (audit fix: avoid duplicate storage paths)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from vicp.core.uploads import UploadStore


def enroll_voice(upload_store: UploadStore, session_id: str, name: str, sample_path: str | Path) -> dict[str, Any]:
    """Enroll a voice using the upload store instead of AssetStore+shutil.copyfile."""
    src = Path(sample_path)
    if not src.exists():
        return {"ok": False, "error": f"sample not found: {sample_path}"}
    data = src.read_bytes()
    path = upload_store.save_stream(session_id, name, [data], len(data) + 1)
    return {"ok": True, "name": name, "path": str(path), "size": len(data)}
