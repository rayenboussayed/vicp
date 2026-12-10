"""pyo renderer, run as ``python -m vicp.core.engines.pyo_worker`` with a JSON job on stdin.

pyo's Server is a process-wide singleton, so every render gets a fresh process: jobs never share DSP state and
several can run at once. The server runs in offline mode (no audio device), faster than real time.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.io import wavfile

os.environ.setdefault("PYO_GUI_WX", "0")
import pyo

TAIL_S = {"reverb": 2.0}
PV_SIZE = 1024  # phase-vocoder window; its latency is trimmed after the render


def _build(op: str, name: str, p: dict[str, Any], src: Any, dur: float) -> list[Any]:
    """Create the pyo objects for one job; they must stay referenced until the render ends."""
    if op == "fx":
        match name:
            case "reverb":
                return [pyo.Freeverb(src, size=p["size"], damp=p["damp"], bal=p["mix"]).out()]
            case "pitch_shift":  # pyo 1.1.0's Harmonizer outputs NaN; the phase vocoder is clean
                analysis = pyo.PVAnal(src, size=PV_SIZE)
                shifted = pyo.PVTranspose(analysis, transpo=2 ** (p["semitones"] / 12))
                return [analysis, shifted, pyo.PVSynth(shifted).out()]
            case "chorus":
                return [pyo.Chorus(src, depth=p["depth"], feedback=p["feedback"], bal=p["mix"]).out()]
            case "freq_shift":
                return [pyo.FreqShift(src, shift=p["shift_hz"]).out()]
    match name:
        case "bell_fm":
            env = pyo.Linseg([(0, 0), (0.005, 1), (dur, 0)]).play()
            index = pyo.Linseg([(0, 9), (dur, 0)]).play()
            return [env, index, pyo.FM(carrier=[660, 663], ratio=1.4, index=index, mul=env).out()]
        case "wind":
            gust = pyo.Randi(min=0.15, max=0.8, freq=[0.6, 0.7])
            centre = pyo.Randi(min=300, max=1400, freq=[0.4, 0.5])
            return [gust, centre, pyo.ButBP(pyo.Noise(), freq=centre, q=3, mul=gust).out()]
        case "space_sweep":
            sweep = pyo.Expseg([(0, 150), (dur, 5000)], exp=3).play()
            return [
                sweep,
                pyo.Reson(pyo.Noise(), freq=sweep, q=25, mul=8).out(),
                pyo.SineLoop(freq=sweep * 0.5, feedback=0.08, mul=0.15).out(),
            ]
    raise ValueError(f"unknown pyo {op} {name!r}")


def render(job: dict[str, Any]) -> NDArray[np.float32]:
    sr = int(job["sr"])
    with tempfile.TemporaryDirectory(prefix="pyo-") as tmp:
        src_wav, out_wav = Path(tmp, "in.wav"), Path(tmp, "out.wav")
        latency = PV_SIZE if job["name"] == "pitch_shift" else 0
        if job["input"]:
            samples = np.fromfile(job["input"], np.float32).reshape(-1, 2)
            wavfile.write(src_wav, sr, samples)
            frames = len(samples) + round(TAIL_S.get(job["name"], 0.0) * sr)
        else:
            frames = round(float(job["duration_s"]) * sr)
        dur = (frames + latency) / sr
        server = pyo.Server(sr=sr, nchnls=2, duplex=0, audio="offline").boot()
        server.setGlobalSeed(int(job["params"].get("seed", 0)) + 1)
        server.recordOptions(dur=dur, filename=str(out_wav), fileformat=0, sampletype=3)
        source = pyo.SfPlayer(str(src_wav)) if job["input"] else None
        graph = _build(job["op"], job["name"], job["params"], source, dur)
        server.start()
        server.shutdown()
        del graph, source
        with warnings.catch_warnings():  # pyo writes an extra (valid) chunk scipy does not know
            warnings.simplefilter("ignore", wavfile.WavFileWarning)
            _rate, out = wavfile.read(out_wav)
    out = np.asarray(out, np.float32).reshape(-1, 2)[latency : latency + frames]  # pyo pads to whole buffers
    if job["name"] == "pitch_shift":
        out = samples * (1 - job["params"]["mix"]) + out * job["params"]["mix"]
    if job["op"] == "sfx":
        peak = float(np.abs(out).max()) or 1.0
        out = out / peak * float(10 ** (job["params"]["gain_db"] / 20))
    return np.asarray(out, np.float32)


def main() -> None:
    job = json.load(sys.stdin)
    np.ascontiguousarray(render(job), np.float32).tofile(job["output"])


if __name__ == "__main__":
    main()
