"""Audio DSP effects: shelving EQ, LUFS normalization, stereo width and tape rate.

Pure numpy (no scipy, no ffmpeg). The EQ and loudness stages are linear filters applied in the
frequency domain: ``rfft`` the signal, multiply by the filter's response evaluated on the bins,
``irfft`` back, with a second of zero padding so the circular convolution the FFT computes matches
linear filtering for the filter's decay. Loudness follows ITU-R BS.1770-4 (K-weighting, gated
400 ms blocks) and true peak is estimated by 4x FFT (sinc) oversampling. :func:`tape_rate` covers
both tape behaviours: resampling, where pitch follows speed, and a plain overlap-add stretch,
which keeps pitch. :func:`limiter` is the true-peak mastering limiter and :func:`resample_sinc`
the windowed-sinc sample-rate converter.
"""

from __future__ import annotations

from typing import cast

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.floating]

# ITU-R BS.1770-4 constants: the -0.691 dB offset makes a 1 kHz sine at -3.01 dBFS read -3.70 LUFS,
# the absolute gate drops digital silence and the relative gate drops quiet passages around loud ones.
_LUFS_OFFSET = -0.691
_ABSOLUTE_GATE_LUFS = -70.0
_RELATIVE_GATE_LU = -10.0
_TRUE_PEAK_CEILING_DBTP = -1.0
_OVERSAMPLE = 4
# The limiter's gain is smooth, but the interpolated product can still overshoot by a fraction
# of a dB; one tiny correction pass with a small margin closes that gap.
_LIMIT_RADIUS = 16
_LIMIT_SLACK_DB = 0.2


def shelf_eq(
    samples: FloatArray,
    rate: int,
    *,
    low_gain_db: float = 0.0,
    high_gain_db: float = 0.0,
    low_hz: float = 200.0,
    high_hz: float = 4000.0,
) -> FloatArray:
    """Boost or cut the lows and highs with first-order shelving filters.

    ``low_hz`` / ``high_hz`` are the shelf corner frequencies and ``low_gain_db`` / ``high_gain_db``
    the gains applied below / above them (0 dB leaves that shelf flat). Each shelf is a one-pole
    filter: the low shelf reaches ``low_gain_db`` at DC and comes back to 0 dB at Nyquist, the high
    shelf does the opposite. ``samples`` is mono ``(n,)`` or multichannel ``(n, ch)``; shape and
    dtype are preserved.
    """
    x = _signal(samples)
    _check_rate(rate)
    _check_finite("low_gain_db", low_gain_db)
    _check_finite("high_gain_db", high_gain_db)
    _check_cutoff("low_hz", low_hz, rate)
    _check_cutoff("high_hz", high_hz, rate)
    if x.shape[0] == 0:
        return _restore(x, samples)
    size = _padded_size(x.shape[0], rate)
    freqs = np.fft.rfftfreq(size)
    low_shelf = _shelf_response(freqs, _db_to_gain(low_gain_db), low_hz, rate, high=False)
    high_shelf = _shelf_response(freqs, _db_to_gain(high_gain_db), high_hz, rate, high=True)
    return _restore(_fft_filter(x, low_shelf * high_shelf, size), samples)


def normalize_lufs(samples: FloatArray, rate: int, target_lufs: float = -14.0) -> FloatArray:
    """Normalize integrated loudness to ``target_lufs`` and cap the true peak at -1 dBTP.

    Integrated loudness is measured BS.1770-style on the K-weighted signal (see
    :func:`_integrated_lufs`; it approximates ebur128, which only ffmpeg has in this repo), the
    gain that hits the target is applied, and if the result would clip the whole signal is turned
    down further until its true peak (4x oversampled) sits at -1 dBTP: the peak cap wins over the
    loudness target. Raises ``ValueError`` on silence, which has no loudness to normalize.
    """
    x = _signal(samples)
    _check_rate(rate)
    _check_finite("target_lufs", target_lufs)
    if not -70.0 <= target_lufs <= -5.0:
        raise ValueError(f"target_lufs must be in [-70, -5] (loudnorm's range), got {target_lufs!r}")
    measured = _integrated_lufs(x, rate)
    if not np.isfinite(measured):
        raise ValueError("cannot normalize silence: integrated loudness is -inf")
    y = x * _db_to_gain(target_lufs - measured)
    peak = _true_peak_db(y)
    if peak > _TRUE_PEAK_CEILING_DBTP:
        y = y * _db_to_gain(_TRUE_PEAK_CEILING_DBTP - peak)
    return _restore(y, samples)


def mid_side_width(samples: FloatArray, width: float = 1.0) -> FloatArray:
    """Scale the stereo side signal: 0 collapses to mono, 1 is unchanged, 2 doubles the side.

    Only ``(n, 2)`` input is accepted: width is a stereo concept and mono has no side signal.
    Shape and dtype are preserved.
    """
    x = _signal(samples)
    if x.ndim != 2 or x.shape[1] != 2:
        raise ValueError(f"mid_side_width needs stereo (n, 2) input, got shape {x.shape}")
    if not np.isfinite(width) or not 0.0 <= width <= 2.0:
        raise ValueError(f"width must be finite and in [0, 2], got {width!r}")
    mid = (x[:, 0] + x[:, 1]) / 2.0
    side = (x[:, 0] - x[:, 1]) / 2.0 * width
    return _restore(np.stack([mid + side, mid - side], axis=1), samples)


def tape_rate(samples: FloatArray, rate: int, speed: float = 1.0, *, pitch: bool = True) -> FloatArray:
    """Play the signal at another speed, like changing a tape reel's rate.

    ``speed`` 2 is twice as fast, 0.5 half as fast (supported range 0.25..4). With ``pitch=True``
    the signal is resampled, so the length divides by ``speed`` and the pitch multiplies by it -
    exactly what a tape does. With ``pitch=False`` the length still divides by ``speed`` but the
    pitch is kept, via a simple overlap-add time stretch (a Hann window at 50 % overlap with the
    analysis hop scaled by ``speed``; no phase locking, so tonal material can sound slightly
    phasey). ``rate`` sizes the stretch window and is validated here. Dtype is preserved.
    """
    x = _signal(samples)
    _check_rate(rate)
    _check_finite("speed", speed)
    if not 0.25 <= speed <= 4.0:
        raise ValueError(f"speed must be in [0.25, 4], got {speed!r}")
    if speed == 1.0 or x.shape[0] == 0:
        return _restore(x.copy(), samples)
    y = _resample_linear(x, speed) if pitch else _ola_stretch(x, speed, rate)
    return _restore(y, samples)


def limiter(
    samples: FloatArray,
    rate: int,
    ceiling_db: float = -1.0,
    lookahead_ms: float = 5.0,
    release_ms: float = 50.0,
) -> FloatArray:
    """Peak-limit the signal so its true peak stays at or under ``ceiling_db`` dBTP.

    The detector is a true-peak one: the signal is oversampled 4x with the same band-limited
    (FFT sinc) interpolation as :func:`_true_peak_db`, and each sample's peak ``p[n]`` is the
    largest magnitude over its four phases, so inter-sample peaks are seen, not just sample
    peaks. The reduction a peak needs is ``a[n] = max(0, 1 - ceiling / p[n])``. A peak at ``m``
    must be fully attenuated by the time it plays, so its reduction is ramped in linearly over
    the lookahead window::

        r_attack[n] = max_{0 <= d <= look} (look - d) / look * a[n + d]

    The attack *is* that ramp: it starts ``lookahead_ms`` before the peak and reaches the full
    reduction exactly on it. The release is a one-pole decay of the remaining reduction with
    time constant ``release_ms``, ``r[n] = max(r_attack[n], exp(-1/tau) * r[n-1])``, so the gain
    comes back smoothly instead of pumping. The applied gain is ``1 - r[n]``, then one small
    correction pass (:func:`_clamp_true_peak`) keeps the interpolated peak of the result under
    the ceiling with a 0.2 dB safety margin.

    No latency is added: instead of delaying the audio by the lookahead, the gain is lowered
    before the peak arrives. ``samples`` is mono ``(n,)`` or ``(n, ch)``; all channels share one
    gain per sample, so the stereo image is kept, and shape and dtype are preserved. Empty input
    returns empty, silence stays silent, and a signal already below the ceiling passes through
    unchanged (gain exactly 1). ``ceiling_db`` must be in [-60, 0], ``lookahead_ms`` in
    (0, 100] and ``release_ms`` in (0, 10000].
    """
    x = _signal(samples)
    _check_rate(rate)
    _check_finite("ceiling_db", ceiling_db)
    _check_finite("lookahead_ms", lookahead_ms)
    _check_finite("release_ms", release_ms)
    if not -60.0 <= ceiling_db <= 0.0:
        raise ValueError(f"ceiling_db must be in [-60, 0], got {ceiling_db!r}")
    if not 0.0 < lookahead_ms <= 100.0:
        raise ValueError(f"lookahead_ms must be in (0, 100], got {lookahead_ms!r}")
    if not 0.0 < release_ms <= 10000.0:
        raise ValueError(f"release_ms must be in (0, 10000], got {release_ms!r}")
    n = x.shape[0]
    if n == 0:
        return _restore(x.copy(), samples)
    ceiling = _db_to_gain(ceiling_db)
    look = max(1, round(lookahead_ms * rate / 1000.0))
    needed = np.maximum(0.0, 1.0 - ceiling / np.maximum(_true_peak_inst(x), 1e-12))
    if not needed.any():
        return _restore(x.copy(), samples)
    reduction = np.zeros(n, np.float64)
    for d in range(min(look, n - 1) + 1):
        weight = (look - d) / look
        if weight == 0.0:
            continue
        np.maximum(reduction[: n - d], weight * needed[d:], out=reduction[: n - d])
    tau = max(1.0, release_ms * rate / 1000.0)
    gain = 1.0 - _max_release(reduction, float(np.exp(-1.0 / tau)))
    gain = _clamp_true_peak(x, gain, ceiling)
    return _restore(x * gain.reshape((-1,) + (1,) * (x.ndim - 1)), samples)


def resample_sinc(samples: FloatArray, src_rate: int, dst_rate: int, *, taps: int = 16) -> FloatArray:
    """Convert between sample rates with a windowed-sinc (polyphase) interpolator.

    The output has ``round(n * dst_rate / src_rate)`` samples, so the duration is preserved and
    the pitch in Hz does not change. Output sample ``i`` sits at source position
    ``t = i * src_rate / dst_rate`` and is a weighted sum of the ``2 * taps`` source samples
    around it::

        y[i] = sum_k h(t - k) * x[k]
        h(u) = sinc(cutoff * u) * w(u)
        w(u) = 0.42 + 0.5 cos(pi u / taps) + 0.08 cos(2 pi u / taps)   (Blackman, |u| <= taps)

    with ``cutoff = min(1, dst_rate / src_rate)``: upsampling just interpolates (cutoff 1),
    while downsampling first low-passes to the new Nyquist, which is what prevents aliasing.
    The weights are normalized per output sample so DC gain stays 1. ``taps`` is the number of
    source samples on each side of the interpolation point (kernel length ``2 * taps``, allowed
    1..128; more taps is sharper and slower).

    ``samples`` is mono ``(n,)`` or ``(n, ch)``; channel count and dtype are preserved and only
    the length changes. Samples outside the signal count as zero, so the edges fade instead of
    wrapping. Equal rates return ``samples`` unchanged, and empty input returns empty.
    """
    _check_rate(src_rate)
    _check_rate(dst_rate)
    if not 1 <= taps <= 128:
        raise ValueError(f"taps must be in [1, 128], got {taps!r}")
    if src_rate == dst_rate:
        return samples
    x = _signal(samples)
    n = x.shape[0]
    if n == 0:
        return _restore(x.copy(), samples)
    n_out = max(1, round(n * dst_rate / src_rate))
    cutoff = min(1.0, dst_rate / src_rate)
    offsets = np.arange(-taps + 1, taps + 1, dtype=np.float64)
    out = np.zeros((n_out, *x.shape[1:]), np.float64)
    chunk = 1 << 16
    for start in range(0, n_out, chunk):
        stop = min(n_out, start + chunk)
        pos = np.arange(start, stop, dtype=np.float64) * src_rate / dst_rate
        base = np.floor(pos)
        rel = pos[:, None] - base[:, None] - offsets[None, :]
        weights = cutoff * np.sinc(cutoff * rel) * _blackman(rel, taps)
        weights /= weights.sum(axis=1, keepdims=True)
        idx = (base[:, None] + offsets[None, :]).astype(np.int64)
        weights = np.where((idx >= 0) & (idx < n), weights, 0.0)
        np.clip(idx, 0, n - 1, out=idx)
        taken = x[idx]
        if x.ndim == 1:
            out[start:stop] = np.sum(weights * taken, axis=1)
        else:
            out[start:stop] = np.sum(weights[:, :, None] * taken, axis=1)
    return _restore(out, samples)


def to_int16(samples: FloatArray) -> bytes:
    """Pack samples as interleaved 16-bit little-endian PCM bytes.

    Values are scaled by 32768 and clipped to the int16 range (1.0 -> 32767, -1.0 -> -32768), so
    anything beyond full scale clips instead of wrapping. Multichannel input is interleaved in the
    array's own row-major order, ready to be wrapped in a WAV header.
    """
    x = _signal(samples)
    ints = np.clip(np.round(x * 32768.0), -32768.0, 32767.0).astype("<i2")
    return ints.ravel(order="C").tobytes()


def _signal(samples: FloatArray) -> NDArray[np.float64]:
    """Validate ``samples`` (floating, finite, mono or multichannel) and upcast to float64."""
    x = np.asarray(samples)
    if not np.issubdtype(x.dtype, np.floating):
        raise ValueError(f"samples must be floating point, got dtype {x.dtype}")
    if x.ndim not in (1, 2):
        raise ValueError(f"samples must be (n,) or (n, channels), got shape {x.shape}")
    y = x.astype(np.float64)
    if not np.isfinite(y).all():
        raise ValueError("samples must be finite (no NaN or inf)")
    return y


def _restore(y: NDArray[np.float64], like: FloatArray) -> FloatArray:
    """Cast a float64 result back to the input's dtype."""
    return cast(FloatArray, np.asarray(y, dtype=like.dtype))


def _check_rate(rate: int) -> None:
    """Reject a sample rate the filters cannot work with."""
    if rate <= 0:
        raise ValueError(f"rate must be a positive sample rate, got {rate!r}")


def _check_finite(name: str, value: float) -> None:
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")


def _check_cutoff(name: str, hz: float, rate: int) -> None:
    """Cutoffs must stay strictly inside (0, Nyquist) for the shelf to be well defined."""
    if not np.isfinite(hz) or not 0.0 < hz < rate / 2:
        raise ValueError(f"{name} must be finite and in (0, {rate / 2:g}) Hz, got {hz!r}")


def _db_to_gain(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def _padded_size(n: int, rate: int) -> int:
    """FFT length: ``n`` plus a second of tail (at most ``n``) for the filter's decay."""
    return n + min(n, max(1024, rate))


def _fft_filter(x: NDArray[np.float64], response: NDArray[np.complex128], size: int) -> NDArray[np.float64]:
    """Filter ``x`` in the frequency domain with ``response`` sampled on ``size`` rfft bins.

    ``size`` is larger than ``len(x)``, so the zero padding absorbs the filter tail and the
    circular convolution the FFT computes matches linear filtering.
    """
    spectrum = np.fft.rfft(x, n=size, axis=0)
    spectrum *= response.reshape((-1,) + (1,) * (x.ndim - 1))
    return np.asarray(np.fft.irfft(spectrum, n=size, axis=0)[: x.shape[0]], np.float64)


def _shelf_response(
    freqs: NDArray[np.float64], gain: float, cutoff_hz: float, rate: int, *, high: bool
) -> NDArray[np.complex128]:
    """First-order shelf via the bilinear transform: exactly ``gain`` at one end, 0 dB at the other.

    The analog prototypes are ``(s + gain*w0) / (s + w0)`` (low shelf: gain at DC) and
    ``(gain*s + w0) / (s + w0)`` (high shelf: gain at Nyquist), prewarped at ``cutoff_hz``.
    """
    k = float(np.tan(np.pi * cutoff_hz / rate))
    if high:
        b0, b1 = (gain + k) / (1.0 + k), (k - gain) / (1.0 + k)
    else:
        b0, b1 = (1.0 + gain * k) / (1.0 + k), (gain * k - 1.0) / (1.0 + k)
    a1 = (k - 1.0) / (1.0 + k)
    z1 = np.exp(-2j * np.pi * freqs)
    return np.asarray((b0 + b1 * z1) / (1.0 + a1 * z1), np.complex128)


def _biquad_response(
    freqs: NDArray[np.float64], b: tuple[float, float, float], a: tuple[float, float, float]
) -> NDArray[np.complex128]:
    """Evaluate ``H(z) = (b0 + b1 z^-1 + b2 z^-2) / (a0 + a1 z^-1 + a2 z^-2)`` on ``freqs``."""
    z1 = np.exp(-2j * np.pi * freqs)
    z2 = z1 * z1
    return np.asarray((b[0] + b[1] * z1 + b[2] * z2) / (a[0] + a[1] * z1 + a[2] * z2), np.complex128)


def _k_weighting_response(freqs: NDArray[np.float64], rate: int) -> NDArray[np.complex128]:
    """ITU-R BS.1770-4 K-weighting: a ~+4 dB high shelf, then the RLB high-pass.

    The analog prototypes are digitized with the bilinear transform for any sample rate (the same
    constants libebur128 uses), so 48 kHz measurements match ebur128.
    """
    # Stage 1: high shelf, +4 dB above ~1.7 kHz.
    f0, gain_db, q = 1681.9744509555319, 3.999843853973347, 0.7071752369554196
    k = float(np.tan(np.pi * f0 / rate))
    vh = _db_to_gain(gain_db)
    vb = float(vh**0.4996667741545416)
    a0 = 1.0 + k / q + k * k
    shelf_b = ((vh + vb * k / q + k * k) / a0, 2.0 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0)
    shelf_a = (1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0)
    # Stage 2: RLB high-pass at ~38 Hz.
    f0, q = 38.13547087602444, 0.5003270373238773
    k = float(np.tan(np.pi * f0 / rate))
    d = 1.0 + k / q + k * k
    hp_b = (1.0, -2.0, 1.0)
    hp_a = (1.0, 2.0 * (k * k - 1.0) / d, (1.0 - k / q + k * k) / d)
    return _biquad_response(freqs, shelf_b, shelf_a) * _biquad_response(freqs, hp_b, hp_a)


def _integrated_lufs(x: NDArray[np.float64], rate: int) -> float:
    """Integrated loudness in LUFS, BS.1770-4 style, approximating ebur128.

    K-weighting is exact BS.1770-4 and gating is the standard absolute (-70 LUFS) then relative
    (-10 LU) gate over 400 ms blocks at a 100 ms hop. The approximation: channel weights are 1.0
    for the first three channels and 1.41 beyond (no LFE exclusion), and a signal shorter than one
    block is zero padded instead of being unmeasurable. Returns ``-inf`` for silence.
    """
    n = x.shape[0]
    if n == 0:
        return float("-inf")
    size = _padded_size(n, rate)
    freqs = np.fft.rfftfreq(size)
    weighted = _fft_filter(x, _k_weighting_response(freqs, rate), size)
    block, hop = max(1, round(0.4 * rate)), max(1, round(0.1 * rate))
    if weighted.shape[0] < block:
        pad = np.zeros((block - weighted.shape[0], *weighted.shape[1:]), np.float64)
        weighted = np.concatenate([weighted, pad])
    weights = np.ones(weighted.shape[1] if weighted.ndim == 2 else 1)
    if weights.size > 3:
        weights[3:] = 1.41
    energies = np.array(
        [
            float(np.sum(np.mean(weighted[i : i + block] ** 2, axis=0) * weights))
            for i in range(0, weighted.shape[0] - block + 1, hop)
        ]
    )
    with np.errstate(divide="ignore"):
        loudness = _LUFS_OFFSET + 10.0 * np.log10(energies)
        above_absolute = energies[loudness > _ABSOLUTE_GATE_LUFS]
        if above_absolute.size == 0:
            return float("-inf")
        relative_gate = _LUFS_OFFSET + 10.0 * np.log10(float(above_absolute.mean())) + _RELATIVE_GATE_LU
        gated = above_absolute[_LUFS_OFFSET + 10.0 * np.log10(above_absolute) > relative_gate]
    return float(_LUFS_OFFSET + 10.0 * np.log10(float(gated.mean())))


def _true_peak_db(x: NDArray[np.float64]) -> float:
    """True peak in dBTP, estimated by 4x FFT (sinc) oversampling in 1M-sample chunks.

    Chunking keeps memory bounded on long clips; each chunk is oversampled with 512 samples of
    context on both sides and only its interior is measured, so a chunk edge never contributes a
    spurious peak. Returns ``-inf`` for an empty signal.
    """
    n = x.shape[0]
    if n == 0:
        return float("-inf")
    peak = 0.0
    chunk, margin = 1 << 20, 512
    for start in range(0, n, chunk):
        stop = min(n, start + chunk)
        lo, hi = max(0, start - margin), min(n, stop + margin)
        over = _oversample(x[lo:hi])
        kept = over[(start - lo) * _OVERSAMPLE : (stop - lo) * _OVERSAMPLE]
        peak = max(peak, float(np.abs(kept).max(initial=0.0)))
    return float(20.0 * np.log10(max(peak, 1e-12)))


def _oversample(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Band-limited interpolation at ``_OVERSAMPLE`` times the rate via rfft zero padding."""
    n = x.shape[0]
    size = n * _OVERSAMPLE
    spectrum = np.fft.rfft(x, axis=0)
    padded = np.zeros((size // 2 + 1, *spectrum.shape[1:]), np.complex128)
    padded[: spectrum.shape[0]] = spectrum
    if n % 2 == 0:
        # The Nyquist bin becomes a regular bin when oversampled: halve it so the Hermitian
        # pair reconstructs the original real amplitude.
        padded[spectrum.shape[0] - 1] *= 0.5
    return np.asarray(np.fft.irfft(padded, n=size, axis=0) * _OVERSAMPLE, np.float64)


def _resample_linear(x: NDArray[np.float64], speed: float) -> NDArray[np.float64]:
    """Linear-interpolation resampling: ``speed`` 2 halves the length and doubles the pitch."""
    n_out = max(1, round(x.shape[0] / speed))
    positions = np.arange(n_out, dtype=np.float64) * speed
    source = np.arange(x.shape[0], dtype=np.float64)
    if x.ndim == 1:
        return np.asarray(np.interp(positions, source, x), np.float64)
    channels = [np.interp(positions, source, x[:, c]) for c in range(x.shape[1])]
    return np.asarray(np.stack(channels, axis=1), np.float64)


def _ola_stretch(x: NDArray[np.float64], speed: float, rate: int) -> NDArray[np.float64]:
    """Overlap-add time stretch: analysis hop = synthesis hop x ``speed``, pitch unchanged.

    Frames are windowed with a periodic Hann (50 % overlap sums to 1) and dropped every half
    window of output while the source advances by ``speed`` times as much, so the output is
    ``len(x) / speed`` long. Plain OLA, no phase locking or WSOLA alignment: some phasiness on
    tonal material is the documented trade-off for a fast, dependency-free stretch.
    """
    n = x.shape[0]
    frame = min(n, max(8, round(0.085 * rate)))
    hop = max(1, frame // 2)
    window = np.hanning(frame + 2)[1:-1]
    n_out = max(1, round(n / speed))
    out = np.zeros((n_out + frame, *x.shape[1:]), np.float64)
    gain = window if x.ndim == 1 else window[:, None]
    k = 0
    while True:
        src, dst = round(k * hop * speed), k * hop
        if src + frame > n or dst >= n_out:
            break
        out[dst : dst + frame] += x[src : src + frame] * gain
        k += 1
    out = out[:n_out]
    fade = min(hop, n_out)
    out[-fade:] *= np.linspace(1.0, 0.0, fade).reshape((-1,) + (1,) * (x.ndim - 1))
    return out


def _true_peak_inst(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Per-sample true peak: max magnitude over each sample's four oversampled phases.

    Chunked like :func:`_true_peak_db` (1M-sample chunks with 512 samples of context on each
    side, only the interior kept) so memory stays bounded on long clips.
    """
    n = x.shape[0]
    out = np.zeros(n, np.float64)
    chunk, margin = 1 << 20, 512
    for start in range(0, n, chunk):
        stop = min(n, start + chunk)
        lo, hi = max(0, start - margin), min(n, stop + margin)
        over = np.abs(_oversample(x[lo:hi]))
        if over.ndim == 2:
            over = over.max(axis=1)
        per_sample = over.reshape(-1, _OVERSAMPLE).max(axis=1)
        out[start:stop] = per_sample[start - lo : stop - lo]
    return out


def _max_release(x: NDArray[np.float64], coeff: float) -> NDArray[np.float64]:
    """Exact one-pole max-release ``y[n] = max(x[n], coeff * y[n-1])`` in O(n).

    The closed form is ``y[n] = max_{m <= n} x[m] * coeff ** (n - m)``: every past value
    decays exponentially and the envelope keeps the largest. Instead of a per-sample loop the
    signal is processed in blocks of a few time constants: inside a block the powers are
    rescaled by ``coeff ** -(m - start)`` (at most ``exp(8)``, so no overflow), a
    ``maximum.accumulate`` takes the max, and only the block's final value is carried into
    the next block.
    """
    n = x.shape[0]
    log_coeff = float(np.log(coeff))
    tau = -1.0 / log_coeff
    block = max(1, min(n, int(np.ceil(8.0 * tau))))
    decay = np.exp(np.arange(block + 1, dtype=np.float64) * log_coeff)
    out = np.empty(n, np.float64)
    carry = -np.inf
    for start in range(0, n, block):
        stop = min(n, start + block)
        span = stop - start
        local = np.maximum.accumulate(x[start:stop] / decay[:span]) * decay[:span]
        out[start:stop] = np.maximum(local, carry * decay[1 : span + 1])
        carry = out[stop - 1]
    return out


def _clamp_true_peak(x: NDArray[np.float64], gain: NDArray[np.float64], ceiling: float) -> NDArray[np.float64]:
    """Lower ``gain`` where the limited signal's interpolated peak still exceeds ``ceiling``.

    The gain is smooth, yet interpolating the *product* can land a fraction of a dB over the
    ceiling. So the limited signal is re-measured: every sample over the ceiling gets a
    correction, spread over its neighbours by a sliding minimum so the correction is locally
    constant across the interpolation kernel (which is what makes the product scale cleanly).
    A 0.2 dB margin covers the kernel's tails.
    """
    shape = (-1,) + (1,) * (x.ndim - 1)
    target = ceiling * _db_to_gain(-_LIMIT_SLACK_DB)
    peak = _true_peak_inst(x * gain.reshape(shape))
    return gain * _sliding_min(np.minimum(1.0, target / np.maximum(peak, 1e-12)), _LIMIT_RADIUS)


def _sliding_min(x: NDArray[np.float64], radius: int) -> NDArray[np.float64]:
    """Minimum over ``[i - radius, i + radius]`` (the edges keep their nearest value)."""
    out = x.copy()
    for d in range(1, min(radius, x.shape[0] - 1) + 1):
        out[d:] = np.minimum(out[d:], x[:-d])
        out[:-d] = np.minimum(out[:-d], x[d:])
    return out


def _blackman(u: NDArray[np.float64], taps: int) -> NDArray[np.float64]:
    """Blackman window on ``u`` in ``[-taps, taps]``: 0 at the ends, 1 at the center."""
    weights = 0.42 + 0.5 * np.cos(np.pi * u / taps) + 0.08 * np.cos(2.0 * np.pi * u / taps)
    return np.asarray(weights, np.float64)
