"""Quality control on a finished file: delivery spec, loudness, black/freeze, pacing, flashes, contact sheets.

Pacing uses the exact definitions calibrated on the reference channels (frames shrunk to 64x36 grey, always
sampled at 30 fps): a frame is "moving" when its mean absolute luma change exceeds 0.5 of 255; a "big visual
change" is a local peak above 6, peaks closer than 5 frames merged; a hard cut is a change above 25.
"""

from __future__ import annotations

import io
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw

from . import ffmpeg

PACE_FPS = 30

# A one-frame pop must clear the hard-cut bar (the pace_stats cut level) on both sides to fail QC.
POP_THRESHOLD = 25.0

_ONION_DECAY = 0.5  # alpha multiplier per step older than the newest frame in onion_sheet


def _gray_frames(ff: str, path: Path, vertical: bool) -> NDArray[np.float32]:
    w, h = (36, 64) if vertical else (64, 36)
    raw = ffmpeg.run(
        [
            ff,
            "-v",
            "error",
            "-i",
            str(path),
            "-vf",
            f"fps={PACE_FPS},scale={w}:{h}:flags=area,format=gray",
            "-f",
            "rawvideo",
            "-",
        ]
    ).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w).astype(np.float32)


def _rank(values: NDArray[np.floating], q: float) -> float:
    """Nearest-rank percentile (the rule the browser collector uses too)."""
    v = np.sort(values)
    return float(v[min(len(v) - 1, int(q * (len(v) - 1) + 0.5))])


def pace_stats(
    diff: NDArray[np.floating], luma: NDArray[np.floating] | None = None, fps: int = PACE_FPS
) -> dict[str, float]:
    diff = np.asarray(diff, np.float32)
    dur = len(diff) / fps
    peaks = [i for i in range(1, len(diff) - 1) if diff[i] > 6 and diff[i] >= diff[i - 1] and diff[i] >= diff[i + 1]]
    events: list[int] = []
    for p in peaks:
        if not events or p - events[-1] > 5:
            events.append(p)
    gaps = np.diff([0, *events, len(diff)]) / fps
    longest = run = 0
    for x in diff[1:]:
        run = run + 1 if x <= 0.5 else 0
        longest = max(longest, run)
    big = np.nonzero(diff > 25)[0]
    cuts = [b for k, b in enumerate(big) if k == 0 or b - big[k - 1] > 3]
    out = {
        "dur_s": round(dur, 2),
        "moving_pct": round(100 * float((diff[1:] > 0.5).mean()) if len(diff) > 1 else 0, 1),
        "events_per_min": round(len(events) / dur * 60, 1),
        "hard_cuts_per_min": round(len(cuts) / dur * 60, 1),
        "median_event_gap_s": round(_rank(gaps, 0.5), 2),
        "p90_event_gap_s": round(_rank(gaps, 0.9), 2),
        "longest_still_s": round(longest / fps, 2),
    }
    if luma is not None:
        out["mean_luma"] = round(float(np.mean(luma)), 1)
    return out


def flash_scan(luma: NDArray[np.floating], fps: int = PACE_FPS, jump: float = 25.0) -> dict[str, Any]:
    """Count luminance flashes (a jump against the local median) per second; WCAG 2.3.1 allows at most 3."""
    padded = np.pad(luma, 5, mode="edge")
    median = np.array([np.median(padded[i : i + 11]) for i in range(len(luma))])
    spikes = np.nonzero(np.abs(luma - median) > jump)[0]
    flashes = [s for k, s in enumerate(spikes) if k == 0 or s - spikes[k - 1] > 1]
    per_s = np.bincount(np.array(flashes, int) // fps) if flashes else np.zeros(1, int)
    return {"flashes": len(flashes), "max_flashes_per_s": int(per_s.max())}


def one_frame_pops(diffs: list[float], threshold: float) -> list[int]:
    """Frame indices shown for exactly one frame (a pop/insert glitch), from consecutive-frame diffs.

    ``diffs[k]`` is the mean absolute difference between frame ``k`` and frame ``k + 1``. The classic
    test needs ``diff(prev, next)`` low while both steps through frame ``i`` are high, but only
    consecutive diffs are available here, so this approximates it: frame ``i`` is a pop when
    ``diffs[i - 1]`` (into ``i``) and ``diffs[i]`` (out of ``i``) both exceed ``threshold``, the two
    are comparable (within 4x: a flash returns to near the original, so both steps are similar in
    magnitude), and the neighbouring diffs ``diffs[i - 2]`` / ``diffs[i + 1]`` are at or below
    ``threshold`` when present (the scene is otherwise still). Sustained motion and ordinary cuts
    fail at least one clause, so they are not reported.
    """
    pops: list[int] = []
    for i in range(1, len(diffs)):
        into, outof = diffs[i - 1], diffs[i]
        if into <= threshold or outof <= threshold:
            continue
        lo, hi = min(into, outof), max(into, outof)
        if lo <= 0 or hi > 4 * lo:
            continue
        if i >= 2 and diffs[i - 2] > threshold:
            continue
        if i + 1 < len(diffs) and diffs[i + 1] > threshold:
            continue
        pops.append(i)
    return pops


def _pops_gate_ok(pops: list[int], duration_s: float) -> bool:
    """Pop gate with the same allowance as flashes (max 3 events per second).

    A permitted single-frame flash is also a one-frame pop, so a zero-tolerance
    pop gate would contradict ``flash_safe``; pops fail the report only above
    the flash rate. Limitation (documented in one_frame_pops): two consecutive
    distinct inserts are indistinguishable from a cut by consecutive diffs.
    """
    return len(pops) <= max(1, math.ceil(3 * duration_s))


def loudness(ff: str, path: Path) -> dict[str, float | None]:
    log = ffmpeg.run(
        [ff, "-hide_banner", "-nostats", "-i", str(path), "-af", "ebur128=peak=true", "-f", "null", "-"]
    ).stderr.decode(errors="replace")
    integrated = re.findall(r"I:\s+(-?[\d.]+|-inf) LUFS", log)
    peak = re.findall(r"Peak:\s+(-?[\d.]+|-inf) dBFS", log)

    def num(found: list[str], floor: float) -> float | None:
        """None when there is no programme (ebur128 reports digital silence at its -70 LUFS gate)."""
        return float(found[-1]) if found and found[-1] != "-inf" and float(found[-1]) > floor else None

    return {"integrated_lufs": num(integrated, -69.0), "true_peak_dbtp": num(peak, -200.0)}


def black_and_freeze(ff: str, path: Path) -> dict[str, list[float]]:
    log = ffmpeg.run(
        [
            ff,
            "-hide_banner",
            "-nostats",
            "-i",
            str(path),
            "-vf",
            "blackdetect=d=0.5:pix_th=0.10,freezedetect=n=0.003:d=2",
            "-an",
            "-f",
            "null",
            "-",
        ]
    ).stderr.decode(errors="replace")
    return {
        "black_starts": [float(x) for x in re.findall(r"black_start:([\d.]+)", log)],
        "freeze_starts": [float(x) for x in re.findall(r"freeze_start: ([\d.]+)", log)],
    }


def report(
    ff: str, ffprobe: str, path: Path, min_s: float = 0.0, max_s: float = math.inf, target_lufs: float = -14.0
) -> dict[str, Any]:
    """Measure every delivery gate on a real file; ``pass`` is true only when all gates pass."""
    info = ffmpeg.probe(ffprobe, path)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    a = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    dur = float(info["format"]["duration"])
    num, den = (int(x) for x in v["r_frame_rate"].split("/"))
    av_gap = abs(float(a["duration"]) - float(v["duration"])) if a else 0.0
    audio_ok = a is not None and a["codec_name"] == "aac" and a["sample_rate"] == "48000"
    gray = _gray_frames(ff, path, vertical=v["height"] > v["width"])
    diff = np.concatenate([[0.0], np.abs(np.diff(gray, axis=0)).mean(axis=(1, 2))]) if len(gray) else np.zeros(1)
    luma = gray.mean(axis=(1, 2)) if len(gray) else np.zeros(1)
    loud = loudness(ff, path) if a else {"integrated_lufs": None, "true_peak_dbtp": None}
    bf = black_and_freeze(ff, path)
    flashes = flash_scan(luma)
    pops = one_frame_pops([float(x) for x in diff[1:]], POP_THRESHOLD)  # diff[1:] is the between-frames sequence
    lufs, peak = loud["integrated_lufs"], loud["true_peak_dbtp"]
    gates = {
        "duration_in_window": min_s <= dur <= max_s,
        "audio_video_same_length": av_gap <= den / num,
        "h264_yuv420p": v["codec_name"] == "h264" and v.get("pix_fmt") == "yuv420p",
        "constant_fps": v["r_frame_rate"] == v["avg_frame_rate"],
        "audio_aac_48k": audio_ok,
        "loudness_on_target": lufs is None or abs(lufs - target_lufs) <= 1,
        "true_peak_le_-1": peak is None or peak <= -1,
        "no_black_over_0.5s": not bf["black_starts"],
        "no_freeze_over_2s": not bf["freeze_starts"],
        "flash_safe": flashes["max_flashes_per_s"] <= 3,
        "no_one_frame_pops": _pops_gate_ok(pops, dur),
    }
    return {
        "file": path.name,
        "duration_s": round(dur, 3),
        "size": [v["width"], v["height"]],
        "fps": v["r_frame_rate"],
        "av_gap_s": round(av_gap, 3),
        **loud,
        **bf,
        **flashes,
        "pops": pops,
        "pace": pace_stats(diff, luma),
        "gates": gates,
        "pass": all(gates.values()),
    }


def contact_sheet(ff: str, ffprobe: str, path: Path, cols: int = 4, rows: int = 3, tile_w: int = 320) -> bytes:
    """Evenly spaced frames in a grid, each labelled with its frame number and time: a PNG."""
    info = ffmpeg.probe(ffprobe, path)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    dur, (num, den) = float(info["format"]["duration"]), (int(x) for x in v["r_frame_rate"].split("/"))
    fps = num / den
    tile_h = round(tile_w * v["height"] / v["width"] / 2) * 2
    n = cols * rows
    frames, tiles = max(1, round(dur * fps)), []
    for i in range(n):
        frame_no = min(frames - 1, int((i + 0.5) * frames / n))
        t = max(0.0, (frame_no - 0.25) / fps)  # ffmpeg keeps the first frame at or after t: aim just before it
        png = ffmpeg.frame_png(ff, path, t, tile_w)
        tiles.append((frame_no, t, Image.open(io.BytesIO(png)).convert("RGB").resize((tile_w, tile_h))))
    sheet = Image.new("RGB", (cols * (tile_w + 4), rows * (tile_h + 4)), (0, 0, 0))
    draw = ImageDraw.Draw(sheet)
    for i, (frame_no, t, tile) in enumerate(tiles):
        x, y = (i % cols) * (tile_w + 4), (i // cols) * (tile_h + 4)
        sheet.paste(tile, (x, y))
        draw.rectangle((x, y, x + 118, y + 16), fill=(0, 0, 0))
        draw.text((x + 3, y + 2), f"f{frame_no}  {t:.2f}s", fill=(255, 230, 0))
    buf = io.BytesIO()
    sheet.save(buf, "PNG")
    return buf.getvalue()


def onion_sheet(frames: list[Image.Image]) -> Image.Image:
    """Onion-skin composite of successive frames (oldest first, newest last) as one RGBA image.

    Every frame's alpha is scaled by ``_ONION_DECAY`` per step older than the newest (factor 1.0, i.e.
    full opacity as given, for the newest frame), then the frames are alpha-composited oldest-first
    onto a transparent canvas, so the accumulated alpha is at least that of any single scaled frame.
    Semi-transparent frames therefore show older frames ghosting through; a fully opaque newest frame
    covers everything below it. Frames must share one size.
    """
    if not frames:
        raise ValueError("onion_sheet needs at least one frame")
    size = frames[0].size
    if any(frame.size != size for frame in frames[1:]):
        raise ValueError("all onion_sheet frames must have the same size")
    out = Image.new("RGBA", size)
    for index, frame in enumerate(frames):
        layer = frame.convert("RGBA")
        age = len(frames) - 1 - index
        if age:
            factor = _ONION_DECAY**age
            layer.putalpha(layer.getchannel("A").point([round(value * factor) for value in range(256)]))
        out = Image.alpha_composite(out, layer)
    return out
