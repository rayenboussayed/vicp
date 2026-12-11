"""Integration: an explainer-style short built only through the service, checked against the pacing gates
measured on the reference channels (moving >= 60%, median gap between big changes <= 0.6 s)."""

from __future__ import annotations

import asyncio
import socket
from pathlib import Path
from typing import Any

import pytest

from tests.conftest import b64
from tests.unit.test_service import done
from vicp.core.db import JobStatus
from vicp.core.schemas import Timeline
from vicp.core.service import Service

pytestmark = pytest.mark.anyio


def short(fps: int = 30, seconds: int = 4) -> dict[str, Any]:
    """A 9:16 short: moving background, a kinetic title word by word, a card, a sticker, wipes and a punch-in."""
    n = fps * seconds
    words = ["Octopuses", "have", "three", "hearts"]
    layers: list[dict[str, Any]] = [
        {
            "id": "bg",
            "start_f": 0,
            "end_f": n,
            "source": {"kind": "gradient", "colors": ["#1b1464", "#0f9b8e"], "speed": 25},
        },
        {"id": "dust", "start_f": 0, "end_f": n, "source": {"kind": "particles", "mode": "rise", "count": 60}},
        *[
            {
                "id": f"w{i}",
                "start_f": i * 8,
                "end_f": n,
                "z": 3,
                "source": {"kind": "text", "text": w, "size": 0.07, "stroke": 0.1, "glow": "#55aaff"},
                "transform": {"y": 0.2 + 0.07 * i},
                "enter": {"type": "pop", "frames": 6},
                "idle": {"type": "float"},
            }
            for i, w in enumerate(words)
        ],
        {
            "id": "card",
            "start_f": 36,
            "end_f": n,
            "z": 2,
            "source": {"kind": "image", "asset": "head.png"},
            "transform": {"y": 0.6, "height": 0.25},
            "enter": {"type": "pop"},
            "idle": {"type": "audio", "audio": "voice"},
            "effects": [{"name": "sticker"}],
            "keyframes": [{"f": 40, "rotation": -8}, {"f": 70, "rotation": 8}],
        },
        {
            "id": "num",
            "start_f": 60,
            "end_f": n,
            "z": 4,
            "source": {"kind": "text", "text": "3", "size": 0.3, "color": "#ffcc33", "stroke": 0.05},
            "transform": {"x": 0.75, "y": 0.75},
            "enter": {"type": "zoom_out", "frames": 5},
            "idle": {"type": "pulse"},
        },
    ]
    return {
        "fps": fps,
        "width": 360,
        "height": 640,
        "duration_f": n,
        "layers": layers,
        "transitions": [
            {"at_f": f, "type": t} for f, t in ((30, "light_streak"), (60, "zoom_punch"), (90, "wipe"), (105, "glitch"))
        ]
        + [{"at_f": 75, "type": "flash", "frames": 2}],
        "audio": [
            {"asset": "voice", "role": "voice"},
            {"asset": "pad.wav", "role": "music", "loop": True},
            {"asset": "pop.wav", "start_f": 36},
        ],
        "captions": {"words": "words.json", "y": 0.9, "size": 0.035},
    }


async def test_explainer_short_meets_the_reference_pace(svc: Service, media: dict[str, Path]) -> None:
    s = svc.create_session("octopus")
    for name, key in (("head.png", "head"), ("voice", "tone"), ("words.json", "words")):
        svc.import_asset(s.id, name if "." in name else f"{name}.wav", data_base64=b64(media[key]))
    svc.store.link_asset(s.id, "voice", svc.store.get_asset(s.id, "voice.wav").sha256)
    for sound, params in (("pad", {"duration_s": 2}), ("pop", {})):
        assert (await done(svc, svc.sfx(s.id, sound, params))).status is JobStatus.DONE
    saved = svc.save_timeline(s.id, "short", Timeline.model_validate(short()))
    assert saved["warnings"] == [], saved
    job = await done(svc, svc.render(s.id, "short", "short.mp4", 0, None), timeout=300)
    assert job.status is JobStatus.DONE, job.error
    report = svc.quality_check(s.id, "short.mp4", 3.9, 4.1)
    assert report["pass"], report["gates"]
    pace = report["pace"]
    assert pace["moving_pct"] >= 60 and pace["median_event_gap_s"] <= 0.6 and pace["longest_still_s"] <= 3.0, pace
    assert report["max_flashes_per_s"] <= 3 and abs(report["integrated_lufs"] + 14) <= 1


def _online(host: str) -> bool:
    try:
        socket.create_connection((host, 443), timeout=3).close()
    except OSError:
        return False
    return True


@pytest.mark.models
@pytest.mark.skipif(not _online("huggingface.co"), reason="needs network to download model weights")
async def test_real_tts_then_stt_round_trip(svc: Service) -> None:
    """Downloads faster-whisper tiny and coqui VITS (~215 MB) once, then speaks and listens for real."""
    import importlib.util

    if importlib.util.find_spec("TTS") is None or importlib.util.find_spec("faster_whisper") is None:
        pytest.skip("needs vicp[tts] + vicp[stt] extras")
    await svc.update_runtime({"stt_model": "tiny", "tts_model": "tts_models/en/ljspeech/vits"})
    s = svc.create_session("speech")
    tts = await done(svc, svc.tts(s.id, "The cube is spinning faster than ever.", "voice"), timeout=900)
    assert tts.status is JobStatus.DONE, tts.error
    stt = await done(svc, svc.stt(s.id, "voice.wav", "words"), timeout=900)
    assert stt.status is JobStatus.DONE, stt.error
    heard = " ".join(w["w"].lower().strip(".,") for w in stt.result["words"])
    assert "cube" in heard and "spinning" in heard, heard
    assert svc.cache.loaded()  # both models stay loaded for the next job
    await asyncio.sleep(0)
