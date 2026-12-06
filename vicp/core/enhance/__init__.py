"""Enhancement tools: upscale, background removal, face restore (optional deps)."""

from __future__ import annotations

import importlib.util
from typing import Any


def available_tools() -> dict[str, bool]:
    return {
        "realesrgan": importlib.util.find_spec("realesrgan") is not None,
        "rembg": importlib.util.find_spec("rembg") is not None,
        "codeformer": importlib.util.find_spec("codeformer") is not None,
        "gfpgan": importlib.util.find_spec("gfpgan") is not None,
    }


def upscale(path: str, scale: int = 2) -> dict[str, Any]:
    if not available_tools()["realesrgan"]:
        return {"ok": False, "error": "realesrgan not installed", "path": path, "scale": scale}
    return {"ok": True, "tool": "realesrgan", "path": path, "scale": scale, "note": "invoke realesrgan CLI"}


def remove_background(path: str) -> dict[str, Any]:
    if not available_tools()["rembg"]:
        return {"ok": False, "error": "rembg not installed", "path": path}
    return {"ok": True, "tool": "rembg", "path": path, "note": "invoke rembg"}


def restore_face(path: str) -> dict[str, Any]:
    tools = available_tools()
    if not (tools["codeformer"] or tools["gfpgan"]):
        return {"ok": False, "error": "codeformer/gfpgan not installed", "path": path}
    tool = "codeformer" if tools["codeformer"] else "gfpgan"
    return {"ok": True, "tool": tool, "path": path, "note": f"invoke {tool}"}
