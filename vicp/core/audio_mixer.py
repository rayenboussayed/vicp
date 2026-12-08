"""Audio mixer: multi-track mixing, ducking, fades (OpenMontage audio_mixer)."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import signal

from .ducking import DuckConfig, ffmpeg_sidechain_filter
from .volume import VolumePoint, gain_curve, validate_points

F32 = NDArray[np.float32]

# ffmpeg's atempo accepts one factor in [0.5, 2]; extreme rates are reached by chaining factors.
ATEMPO_MIN = 0.5
ATEMPO_MAX = 2.0
# Fastest and slowest playback a Track may ask for (a chain of atempo filters covers the range).
RATE_MIN = 0.1
RATE_MAX = 100.0


def _check_range(name: str, value: float, low: float, high: float) -> None:
    """Reject values ffmpeg (or the numpy path) would silently clamp or choke on."""
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} must be finite and in [{low:g}, {high:g}], got {value!r}")


def atempo_chain(speed: float) -> list[float]:
    """atempo factors for ``speed``: each in [0.5, 2] and their product is ``speed``.

    ffmpeg's atempo accepts one factor between 0.5 and 2, so speeds outside that range are
    reached by chaining filters (4.0 -> ``[2.0, 2.0]``, 0.25 -> ``[0.5, 0.5]``).

    Args:
        speed: Playback rate, in [0.1, 100].

    Returns:
        The factors in filter order.

    Raises:
        ValueError: if ``speed`` is not finite and in [0.1, 100].
    """
    _check_range("speed", speed, RATE_MIN, RATE_MAX)
    factors: list[float] = []
    remaining = speed
    while remaining > ATEMPO_MAX:
        factors.append(ATEMPO_MAX)
        remaining /= ATEMPO_MAX
    while remaining < ATEMPO_MIN:
        factors.append(ATEMPO_MIN)
        remaining /= ATEMPO_MIN
    factors.append(remaining)
    return factors


@dataclass
class Track:
    """One track of a :class:`MixPlan`.

    ``id`` names the track for ``duck_under`` (a track's ``path`` and its stem also resolve, so
    plans written before ids existed keep working). ``pan`` is a stereo balance (-1 left, 0 centre,
    1 right: the opposite channel is attenuated), ``width`` scales the mid/side side signal
    (0 mono, 1 unchanged, 2 wide), ``offset_s`` delays the track and ``rate`` (in [0.1, 100])
    changes its speed while keeping the pitch (a chained atempo in ffmpeg). ``volume_points``
    automate the gain per frame of the plan's ``fps`` (linear gain, applied after fades and ``gain_db``).
    """

    path: str
    gain_db: float = 0.0
    start_s: float = 0.0  # legacy placement hint: the mix applies offset_s, not this field
    fade_in_s: float = 0.0
    fade_out_s: float = 0.0
    duck_under: str | None = None  # id (or path/stem) of the track this one ducks under
    duck_amount_db: float = -12.0
    id: str = ""
    pan: float = 0.0
    width: float = 1.0
    offset_s: float = 0.0
    rate: float = 1.0
    volume_points: list[VolumePoint] = field(default_factory=list)

    def __post_init__(self) -> None:
        _check_range("pan", self.pan, -1.0, 1.0)
        _check_range("width", self.width, 0.0, 2.0)
        _check_range("offset_s", self.offset_s, 0.0, math.inf)
        _check_range("rate", self.rate, RATE_MIN, RATE_MAX)
        if self.duck_under is not None and not self.duck_under:
            raise ValueError("duck_under must name a track")
        if self.duck_under is not None and self.duck_under == self.id:
            raise ValueError(f"track {self.id!r} cannot duck under itself")
        validate_points(self.volume_points)

    def render_numpy(self, x: F32, sample_rate: int = 48000, fps: int = 30) -> F32:
        """Apply this track's chain to one decoded stereo signal, in the ffmpeg plan's order.

        ``rate`` rescales the length by ``1/rate`` with a plain polyphase resample (the pitch
        follows, unlike atempo - use the ffmpeg plan when pitch must be preserved), ``pan`` and
        ``width`` use the same matrix as the ``pan`` filter, then fades, gain, the ``volume_points``
        curve (frames at ``fps``) and ``offset_s`` silence at ``sample_rate``.
        """
        y = np.asarray(x, np.float32)
        if y.ndim == 1:
            y = np.repeat(y[:, None], 2, axis=1)
        if self.rate != 1.0:
            ratio = Fraction(self.rate).limit_denominator(1000)
            y = np.asarray(signal.resample_poly(y, ratio.denominator, ratio.numerator, axis=0), np.float32)
        if self.pan != 0.0 or self.width != 1.0:
            a, b = (1 + self.width) / 2, (1 - self.width) / 2
            gl, gr = 1 - max(self.pan, 0.0), 1 + min(self.pan, 0.0)
            matrix = np.array([[gl * a, gl * b], [gr * b, gr * a]], np.float32)
            y = np.asarray(y @ matrix.T, np.float32)
        n = len(y)
        fade_in_n, fade_out_n = (
            min(n, round(self.fade_in_s * sample_rate)),
            min(n, round(self.fade_out_s * sample_rate)),
        )
        if fade_in_n:
            y[:fade_in_n] *= np.linspace(0, 1, fade_in_n, dtype=np.float32)[:, None]
        if fade_out_n:
            # Mirrors the ffmpeg chain, which anchors both fades at st=0.
            y[:fade_out_n] *= np.linspace(1, 0, fade_out_n, dtype=np.float32)[:, None]
        if self.gain_db != 0.0:
            y = y * np.float32(10 ** (self.gain_db / 20))
        if self.volume_points:
            y = y * gain_curve(self.volume_points, len(y), fps, sample_rate)[:, None]
        if self.offset_s > 0:
            y = np.concatenate([np.zeros((round(self.offset_s * sample_rate), 2), np.float32), y])
        return y


@dataclass
class MixPlan:
    tracks: list[Track] = field(default_factory=list)
    output: str = "mix.wav"
    sample_rate: int = 48000
    channels: int = 2
    fps: int = 30  # time base of Track.volume_points for both the ffmpeg expression and numpy

    def __post_init__(self) -> None:
        _check_range("fps", self.fps, 1, 240)

    def ffmpeg_filter(self) -> str:
        """Build an ffmpeg filter_complex string for the mix.

        Per track, in order: ``atempo`` for ``rate`` (chained the way playback does), ``pan`` for
        ``width`` and ``pan`` (one filter carrying the mid/side width matrix then the balance
        gains), the fades, ``volume`` and ``adelay`` for ``offset_s`` last so the fades shape the
        clip rather than the leading silence. ``volume_points`` become one ``volume`` filter with an
        ``if`` expression per segment and ``eval=frame``, so ffmpeg evaluates the curve every frame
        (see :func:`_volume_expression`). ``pan`` is used instead of ``stereotools`` because
        stereotools' side level bottoms out at 0.015625 (width 0 could not be exact), and
        ``aformat`` first so a mono source upmixes instead of failing on a missing ``c1``.

        ``duck_under`` adds one ``sidechaincompress`` per ducked track, keyed on the named
        track's pre-duck audio (split with ``asplit`` when several tracks duck under the same one).
        Tracks taking part in ducking get an explicit ``anull`` when they have no other filter,
        because a bare label passthrough is invalid ffmpeg; plans without ducking keep their
        historical string exactly.
        """
        if not self.tracks:
            return ""
        ids: dict[str, int] = {}
        for i, t in enumerate(self.tracks):
            if t.id:
                if t.id in ids:
                    raise ValueError(f"duplicate track id: {t.id!r}")
                ids[t.id] = i

        def resolve(name: str) -> int:
            if name in ids:
                return ids[name]
            for i, t in enumerate(self.tracks):
                if name in (t.path, Path(t.path).stem):
                    return i
            raise ValueError(f"duck_under names unknown track: {name!r}")

        duck_key: dict[int, int] = {}
        for i, t in enumerate(self.tracks):
            if t.duck_under is not None:
                key = resolve(t.duck_under)
                if key == i:
                    raise ValueError(f"track {i} cannot duck under itself")
                duck_key[i] = key
        key_uses: dict[int, int] = {}
        for key in duck_key.values():
            key_uses[key] = key_uses.get(key, 0) + 1

        parts: list[str] = []
        for i, t in enumerate(self.tracks):
            filters: list[str] = []
            if t.rate != 1.0:
                filters += _atempo_chain(t.rate)
            if t.pan != 0.0 or t.width != 1.0:
                filters += ["aformat=channel_layouts=stereo", _pan_filter(t.pan, t.width)]
            if t.fade_in_s > 0:
                filters.append(f"afade=t=in:st=0:d={t.fade_in_s}")
            if t.fade_out_s > 0:
                filters.append(f"afade=t=out:st=0:d={t.fade_out_s}")
            if t.gain_db != 0:
                filters.append(f"volume={t.gain_db}dB")
            if t.volume_points:
                filters.append(f"volume=eval=frame:volume='{_volume_expression(t.volume_points, self.fps)}'")
            if t.offset_s > 0:
                filters.append(f"adelay={_num(t.offset_s * 1000)}:all=1")
            if not filters and (i in duck_key or i in key_uses):
                # Bare label passthroughs are invalid ffmpeg; only ducking plans need a real chain here.
                filters.append("anull")
            parts.append(f"[{i}:a]{','.join(filters)}[a{i}]")

        # A track used as a key is split: one branch stays in the mix, the others feed sidechains.
        main = [f"[a{i}]" for i in range(len(self.tracks))]
        for j, uses in key_uses.items():
            main[j] = f"[a{j}m]"
            parts.append(f"[a{j}]asplit={uses + 1}[a{j}m]" + "".join(f"[key{j}_{u}]" for u in range(uses)))

        mix_labels: list[str] = []
        key_cursor: dict[int, int] = {}
        for i, t in enumerate(self.tracks):
            if i not in duck_key:
                mix_labels.append(main[i])
                continue
            key = duck_key[i]
            used = key_cursor.get(key, 0)
            key_cursor[key] = used + 1
            parts.append(
                f"{main[i]}[key{key}_{used}]{ffmpeg_sidechain_filter(DuckConfig(depth_db=t.duck_amount_db))}[d{i}]"
            )
            mix_labels.append(f"[d{i}]")

        parts.append("".join(mix_labels) + f"amix=inputs={len(self.tracks)}:duration=longest:dropout_transition=2[mix]")
        return ";".join(parts)

    def mix_numpy(self, sources: Sequence[F32]) -> F32:
        """Mix decoded stereo signals in numpy, mirroring :meth:`ffmpeg_filter`'s chain.

        ``sources`` holds one ``(n, 2)`` float array per track, in track order (decode files with
        ``vicp.core.media.ffmpeg.decode_audio``). ``offset_s``, ``rate``, ``pan`` and ``width`` match
        the ffmpeg graph (see :meth:`Track.render_numpy` for the rate caveat). ``duck_under`` is not
        applied here: a sidechain needs a second live stream and only the ffmpeg plan builds one, so
        a plan with ducking mixes here exactly like one without it.
        """
        if len(sources) != len(self.tracks):
            raise ValueError(f"expected {len(self.tracks)} sources, got {len(sources)}")
        rendered = [t.render_numpy(s, self.sample_rate, self.fps) for t, s in zip(self.tracks, sources, strict=True)]
        if not rendered:
            return np.zeros((0, 2), np.float32)
        out = np.zeros((max(len(x) for x in rendered), 2), np.float32)
        for x in rendered:
            out[: len(x)] += x
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "tracks": [asdict(t) for t in self.tracks],
            "output": self.output,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "fps": self.fps,
        }


def _volume_expression(points: Sequence[VolumePoint], fps: int) -> str:
    """ffmpeg ``volume`` expression for ``points``: linear per segment, held at both ends.

    ``t`` is the filter input's timestamp in seconds (``at_f / fps``). One nested ``if`` per segment
    covers the interpolation, a leading ``if`` holds the first gain before its frame and the final
    gain is the fallback after the last, so the curve is clamped at both ends like :func:`gain_at`.
    Pair it with ``eval=frame`` so ffmpeg evaluates the expression every frame instead of once.
    """
    if len(points) == 1:
        return _num(points[0].gain)
    expr = _num(points[-1].gain)
    for prev, nxt in reversed(list(itertools.pairwise(points))):
        t0, t1 = prev.at_f / fps, nxt.at_f / fps
        slope = (nxt.gain - prev.gain) / (t1 - t0)
        expr = f"if(lt(t,{_num(t1)}),{_num(prev.gain)}+(t-{_num(t0)})*{_num(slope)},{expr})"
    return f"if(lt(t,{_num(points[0].at_f / fps)}),{_num(points[0].gain)},{expr})"


def _num(value: float) -> str:
    """Render an ffmpeg option value without trailing zeros."""
    return f"{value:.4f}".rstrip("0").rstrip(".")


def _atempo_chain(rate: float) -> list[str]:
    """atempo filters for ``rate``, one per factor of :func:`atempo_chain`."""
    return [f"atempo={_num(factor)}" for factor in atempo_chain(rate)]


def _pan_filter(pan: float, width: float) -> str:
    """One ``pan`` filter: mid/side width, then stereo balance.

    Width keeps the mid signal and scales the side: ``L' = (1+w)/2 L + (1-w)/2 R`` and the mirror
    for ``R'``. The balance cuts the channel opposite the pan direction (``pan > 0`` turns right).
    """
    a, b = (1 + width) / 2, (1 - width) / 2
    gl, gr = 1 - max(pan, 0.0), 1 + min(pan, 0.0)
    return f"pan=stereo|c0={_num(gl * a)}*c0+{_num(gl * b)}*c1|c1={_num(gr * b)}*c0+{_num(gr * a)}*c1"
