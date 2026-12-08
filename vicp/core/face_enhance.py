"""Face enhance / restore planning (OpenMontage #86).

A :class:`FaceEnhancePlan` describes a face-restoration pass: which model to
use, how strongly to blend the restored face, how much sharpening to apply and
how much denoising. :func:`plan` builds and validates one, :func:`validate`
reports problems without raising, :func:`ffmpeg_filter` turns it into an
``unsharp`` + ``hqdn3d`` ffmpeg filter string and :func:`to_dict` serialises
it. Pure Python, no framework dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class FaceEnhancePlan:
    """Parameters for a face-restore / enhance pass.

    ``model`` is the restoration model name (e.g. ``"gfpgan"`` or
    ``"codeformer"``). ``strength`` blends the restored face over the original
    (0 = keep original, 1 = fully restored). ``sharpen`` controls the unsharp
    mask amount and ``denoise`` controls the ``hqdn3d`` denoiser strength.
    All three floats must lie in ``[0, 1]``.
    """

    model: str = "gfpgan"
    strength: float = 0.5
    sharpen: float = 0.3
    denoise: float = 0.2


def validate(plan: FaceEnhancePlan) -> list[str]:
    """Return every problem with ``plan``; an empty list means it is usable."""
    errors: list[str] = []
    if not isinstance(plan.model, str) or not plan.model.strip():
        errors.append(f"model must be a non-empty string, got {plan.model!r}")
    for name in ("strength", "sharpen", "denoise"):
        value = getattr(plan, name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            errors.append(f"{name} must be a number, got {value!r}")
            continue
        if value < 0.0 or value > 1.0:
            errors.append(f"{name} must be between 0 and 1, got {value!r}")
    return errors


def plan(
    model: str = "gfpgan",
    strength: float = 0.5,
    sharpen: float = 0.3,
    denoise: float = 0.2,
) -> FaceEnhancePlan:
    """Build a :class:`FaceEnhancePlan`. Ranges are checked by :func:`validate`."""

    return FaceEnhancePlan(
        model=model,
        strength=float(strength),
        sharpen=float(sharpen),
        denoise=float(denoise),
    )


def ffmpeg_filter(plan: FaceEnhancePlan) -> str:
    """Return an ffmpeg filter string (unsharp + hqdn3d) for ``plan``.

    ``strength`` scales both the sharpening and denoising contributions so a
    zero strength yields a neutral (no-op-ish) filter while the individual
    knobs still shape the result.
    """
    sharpen_amount = max(0.0, min(1.0, plan.strength * plan.sharpen))
    denoise_amount = max(0.0, min(1.0, plan.strength * plan.denoise))
    return (
        f"unsharp=5:5:{sharpen_amount:.3f}:5:5:{sharpen_amount / 2.0:.3f},"
        f"hqdn3d={denoise_amount:.3f}:{denoise_amount:.3f}:{denoise_amount * 2.0:.3f}:{denoise_amount * 2.0:.3f}"
    )


def to_dict(plan: FaceEnhancePlan) -> dict[str, Any]:
    """Serialise ``plan`` to a plain dict."""
    return {
        "model": plan.model,
        "strength": plan.strength,
        "sharpen": plan.sharpen,
        "denoise": plan.denoise,
    }
