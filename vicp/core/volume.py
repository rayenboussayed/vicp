"""Volume automation: gain nodes on a frame grid, interpolated piecewise-linearly.

A :class:`VolumePoint` is one automation node - frame ``at_f`` and linear ``gain`` - and :func:`gain_at`
evaluates a sorted list of them at any frame, holding the first and last values outside the curve. The
timeline schema (``Layer.volume_points``), the numpy mixer and the ffmpeg filter planner share these, so
one curve means the same thing everywhere.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Annotated

import numpy as np
from numpy.typing import NDArray
from pydantic import Field


@dataclass
class VolumePoint:
    """One gain automation node.

    Attributes:
        at_f: Frame of the node (layer-relative on a layer, plan-relative on a mix track).
        gain: Linear gain (0 silence, 1 unchanged); must be finite and non-negative.
    """

    at_f: Annotated[int, Field(ge=0)]
    gain: Annotated[float, Field(ge=0)]

    def __post_init__(self) -> None:
        # The Field constraints validate through pydantic; this covers plain construction too.
        if self.at_f < 0:
            raise ValueError(f"volume point frame must be >= 0, got {self.at_f}")
        if not math.isfinite(self.gain) or self.gain < 0:
            raise ValueError(f"volume point gain must be finite and >= 0, got {self.gain!r}")


def validate_points(points: Sequence[VolumePoint]) -> None:
    """Check that ``points`` are strictly ordered by frame.

    Raises:
        ValueError: two points share a frame or the frames go backwards.
    """
    for prev, nxt in itertools.pairwise(points):
        if nxt.at_f <= prev.at_f:
            raise ValueError(
                f"volume points must be sorted by at_f with no duplicates, got {prev.at_f} then {nxt.at_f}"
            )


def gain_at(points: Sequence[VolumePoint], frame: int) -> float:
    """Gain at ``frame``: linear between points, held before the first and after the last.

    Args:
        points: Automation nodes, sorted by frame (see :func:`validate_points`).
        frame: Frame to evaluate.

    Returns:
        The interpolated gain; ``1.0`` when there are no points.
    """
    if not points:
        return 1.0
    if frame <= points[0].at_f:
        return points[0].gain
    for prev, nxt in itertools.pairwise(points):
        if frame <= nxt.at_f:
            return prev.gain + (nxt.gain - prev.gain) * (frame - prev.at_f) / (nxt.at_f - prev.at_f)
    return points[-1].gain


def gain_curve(points: Sequence[VolumePoint], samples: int, fps: int, sample_rate: int) -> NDArray[np.float32]:
    """Per-sample gains for ``samples`` samples of audio at ``sample_rate``, sampled at ``fps``.

    ``np.interp`` gives the same piecewise-linear, clamped-at-both-ends curve as :func:`gain_at`,
    vectorised over the whole signal: one gain per sample, indexed by the sample's frame.

    Args:
        points: Automation nodes, sorted by frame.
        samples: Number of samples in the decoded signal.
        fps: Frame rate that gives ``at_f`` its time base.
        sample_rate: Sample rate of the signal.

    Returns:
        A float32 array of ``samples`` linear gains; all ones when there are no points.
    """
    if not points:
        return np.ones(samples, np.float32)
    frames = np.arange(samples, dtype=np.float64) * fps / sample_rate
    xs = np.array([p.at_f for p in points], np.float64)
    ys = np.array([p.gain for p in points], np.float64)
    return np.interp(frames, xs, ys).astype(np.float32)
