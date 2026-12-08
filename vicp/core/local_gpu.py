"""Local GPU generation gating (OpenMontage #60).

Decides whether local video generation may run on this machine: the feature
flag must be on (``VIDEO_GEN_LOCAL_ENABLED``), a GPU device must be present and
it must have enough VRAM. Pure helpers only; no model is downloaded or run.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

DEFAULT_MIN_VRAM_GB = 12.0

_TRUTHY = {"1", "true", "yes", "on"}


@dataclass
class GpuGate:
    """Decision returned by :func:`evaluate`."""

    enabled: bool
    device: str | None
    reason: str
    vram_gb: float | None


def evaluate(
    enabled: bool,
    device: str | None,
    vram_gb: float | None,
    *,
    min_vram_gb: float = DEFAULT_MIN_VRAM_GB,
) -> GpuGate:
    """Decide whether local GPU generation is allowed.

    Allowed only when ``enabled`` is true, a non-empty ``device`` is given and
    ``vram_gb`` is known and at least ``min_vram_gb``. The first failing
    condition sets :attr:`GpuGate.reason`; an allowed gate has an empty reason.
    """
    if not enabled:
        return GpuGate(False, device, "local GPU generation is disabled", vram_gb)
    if device is None or not device.strip():
        return GpuGate(False, None, "no GPU device configured", vram_gb)
    if vram_gb is None:
        return GpuGate(False, device, "GPU VRAM is unknown", vram_gb)
    if vram_gb < min_vram_gb:
        return GpuGate(
            False,
            device,
            f"insufficient VRAM: {vram_gb:g} GB available, {min_vram_gb:g} GB required",
            vram_gb,
        )
    return GpuGate(True, device, "", vram_gb)


def from_env(env: dict[str, str] | None = None) -> GpuGate:
    """Build a gate from the environment (``os.environ`` when ``env`` is ``None``).

    Reads ``VIDEO_GEN_LOCAL_ENABLED`` (``1``/``true``/``yes``/``on``),
    ``VICP_GPU_DEVICE`` and ``VICP_GPU_VRAM_GB``. An unparsable VRAM value is
    treated as unknown, which blocks generation.
    """
    source: Mapping[str, str] = os.environ if env is None else env
    enabled = source.get("VIDEO_GEN_LOCAL_ENABLED", "").strip().lower() in _TRUTHY
    device = source.get("VICP_GPU_DEVICE", "").strip() or None
    raw_vram = source.get("VICP_GPU_VRAM_GB", "").strip()
    try:
        vram_gb = float(raw_vram) if raw_vram else None
    except ValueError:
        vram_gb = None
    return evaluate(enabled, device, vram_gb)


def describe(gate: GpuGate) -> str:
    """Return a one-line, human-readable summary of ``gate``."""
    if not gate.enabled:
        return f"local GPU generation blocked: {gate.reason}"
    vram = f"{gate.vram_gb:g} GB VRAM" if gate.vram_gb is not None else "unknown VRAM"
    return f"local GPU generation allowed on {gate.device} ({vram})"


def to_dict(gate: GpuGate) -> dict[str, object]:
    """Return a JSON-friendly view of ``gate``."""
    return {
        "enabled": gate.enabled,
        "device": gate.device,
        "reason": gate.reason,
        "vram_gb": gate.vram_gb,
    }
