"""Enhancement tools: upscale, background removal, face restore.

Offline-first: uses Pillow for basic operations; upgrades to Real-ESRGAN/rembg/
CodeFormer/GFPGAN when installed. No API keys required.
"""

from vicp.core.enhance.onnx_runner import ENHANCE_MODELS
from vicp.core.enhance.onnx_runner import onnx_available as onnx_available
from vicp.core.enhance.onnx_runner import run_onnx as run_onnx
from vicp.core.enhance.tools import (
    available_models,
    available_tools,
    model_info,
    remove_background,
    restore_face,
    upscale,
)

__all__ = [
    "ENHANCE_MODELS",
    "available_models",
    "available_tools",
    "model_info",
    "remove_background",
    "restore_face",
    "upscale",
]
