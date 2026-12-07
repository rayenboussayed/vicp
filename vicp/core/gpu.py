"""Local GPU generation detection (OpenMontage #60): capability probing for local models.

Detects CUDA/MPS/ROCm availability, VRAM and a conservative list of local video
models that can run. No model is downloaded or executed here; this is planning.
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
from dataclasses import dataclass, field


@dataclass
class GpuInfo:
    available: bool
    backend: str = "none"  # cuda | mps | rocm | none
    name: str = ""
    vram_gb: float = 0.0
    torch_version: str | None = None
    notes: list[str] = field(default_factory=list)


def detect_gpu() -> GpuInfo:
    """Probe the local machine for a usable GPU and its VRAM."""
    if importlib.util.find_spec("torch") is not None:
        try:
            import torch

            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                return GpuInfo(
                    available=True,
                    backend="cuda",
                    name=torch.cuda.get_device_name(0),
                    vram_gb=round(props.total_memory / (1024**3), 2),
                    torch_version=torch.__version__,
                )
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return GpuInfo(
                    available=True, backend="mps", name="Apple MPS", vram_gb=0.0, torch_version=torch.__version__
                )
        except Exception:  # pragma: no cover - optional heavy dep
            import logging

            logging.getLogger("vicp.gpu").debug("torch GPU probe failed", exc_info=True)
    # Fallback: nvidia-smi is present but torch is not.
    if shutil.which("nvidia-smi") is not None:
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            line = (out.stdout or "").splitlines()[0] if (out.stdout or "").splitlines() else ""
            if "," in line:
                name, mem = [part.strip() for part in line.split(",", 1)]
                return GpuInfo(available=True, backend="cuda", name=name, vram_gb=round(float(mem) / 1024, 2))
        except (OSError, subprocess.TimeoutExpired, ValueError):
            pass
    return GpuInfo(available=False)


@dataclass(frozen=True)
class LocalModelRequirement:
    model: str
    min_vram_gb: float
    capability: str


LOCAL_MODELS: tuple[LocalModelRequirement, ...] = (
    LocalModelRequirement("ltx-video", 8.0, "video_gen"),
    LocalModelRequirement("wan-2.2", 12.0, "video_gen"),
    LocalModelRequirement("hunyuan-video", 24.0, "video_gen"),
    LocalModelRequirement("cogvideo", 16.0, "video_gen"),
    LocalModelRequirement("sd-xl", 6.0, "image_gen"),
    LocalModelRequirement("flux-schnell", 8.0, "image_gen"),
)


def runnable_models(info: GpuInfo | None = None) -> list[LocalModelRequirement]:
    """Return local models whose VRAM requirement is met."""
    info = info or detect_gpu()
    if not info.available:
        return []
    return [m for m in LOCAL_MODELS if info.vram_gb >= m.min_vram_gb]


def summary(info: GpuInfo | None = None) -> dict[str, object]:
    info = info or detect_gpu()
    return {
        "available": info.available,
        "backend": info.backend,
        "name": info.name,
        "vram_gb": info.vram_gb,
        "torch_version": info.torch_version,
        "runnable_models": [m.model for m in runnable_models(info)],
        "notes": info.notes,
    }
