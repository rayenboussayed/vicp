"""Piper TTS engine + voice catalog: probe, synthesis (mocked voice), model installs."""

from __future__ import annotations

import types
import wave
from pathlib import Path
from typing import Any

import pytest

from vicp.core.engines import models as models_mod
from vicp.core.engines import piper as piper_mod
from vicp.core.engines.models import PIPER_VOICES, ModelManager
from vicp.core.jobs import ModelCache


class FakeVoice:
    """Writes a valid 0.1 s silent WAV per call, like a real PiperVoice."""

    def synthesize_wav(self, text: str, wav_file: wave.Wave_write) -> None:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(22050)
        wav_file.writeframes(b"\x00\x00" * 2205)


def _piper_manager(tmp_path: Path) -> ModelManager:
    mm = ModelManager(tmp_path)
    mm.path("tts", "piper:en_US-lessac-medium").write_bytes(b"fake-onnx")
    return mm


def test_piper_unavailable_without_extra() -> None:
    # The test venv does not install the ``piper`` extra.
    assert piper_mod.piper_available() is False


def test_load_voice_delegates_to_piper_tts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    class FakePiperVoice:
        @staticmethod
        def load(path: str) -> str:
            seen.append(path)
            return "voice"

    monkeypatch.setattr(piper_mod, "optional", lambda mod, extra: types.SimpleNamespace(PiperVoice=FakePiperVoice))
    assert piper_mod._load_voice(tmp_path / "en_US-lessac-medium.onnx") == "voice"
    assert seen == [str(tmp_path / "en_US-lessac-medium.onnx")]


def test_synthesize_piper_single_and_sentences(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mm = _piper_manager(tmp_path)
    monkeypatch.setattr(piper_mod, "_load_voice", lambda _path: FakeVoice())
    out = tmp_path / "voice.wav"
    info = piper_mod.synthesize_piper(
        mm, ModelCache(), model="piper:en_US-lessac-medium", text="Hello", out=out, limit=1, auto_install=False
    )
    assert info == {"model": "piper:en_US-lessac-medium", "engine": "piper"}
    with wave.open(str(out), "rb") as wav_file:
        assert wav_file.getnframes() == 2205

    timed_out = tmp_path / "timed.wav"
    timed = piper_mod.synthesize_piper(
        mm,
        ModelCache(),
        model="piper:en_US-lessac-medium",
        text="One. Two.",
        out=timed_out,
        limit=1,
        auto_install=False,
        sentences=["One.", "Two."],
        pause_s=0.5,
    )
    assert [t["text"] for t in timed["sentences"]] == ["One.", "Two."]
    assert timed["sentences"][1]["start_s"] == pytest.approx(0.6, abs=0.02)  # 0.1 s audio + 0.5 s pause


def test_piper_voice_install_catalog_and_remove(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mm = ModelManager(tmp_path)
    assert mm.installed("tts", "piper:en_US-lessac-medium") is False
    with pytest.raises(ValueError, match="unknown piper voice"):
        mm.install("tts", "piper:nope-medium")

    downloads: list[str] = []

    def fake_download(url: str, dest: Any, **_kw: Any) -> dict[str, Any]:
        downloads.append(url)
        Path(dest).write_bytes(b"voice-bytes")
        return {"ok": True}

    monkeypatch.setattr(models_mod, "download", fake_download)
    dest = mm.install("tts", "piper:en_US-lessac-medium")
    assert dest == mm.path("tts", "piper:en_US-lessac-medium") and dest.is_file()
    assert Path(str(dest) + ".json").is_file()
    assert downloads[0].endswith("/en/en_US/lessac/medium/en_US-lessac-medium.onnx?download=true")
    assert mm.installed("tts", "piper:en_US-lessac-medium") is True

    listed = {info.name: info for info in mm.catalog() if info.name.startswith("piper:")}
    assert set(listed) == {f"piper:{voice}" for voice in PIPER_VOICES}
    assert listed["piper:en_US-lessac-medium"].installed is True
    assert listed["piper:en_US-lessac-medium"].size_bytes == len(b"voice-bytes")

    mm.remove("tts", "piper:en_US-lessac-medium")
    assert not dest.exists() and not Path(str(dest) + ".json").exists()
    with pytest.raises(ValueError, match="outside the piper model directory"):
        mm.remove("tts", "piper:../escape")


def test_piper_install_download_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mm = ModelManager(tmp_path)
    monkeypatch.setattr(models_mod, "download", lambda _u, _d, **_k: {"ok": False, "error": "boom"})
    with pytest.raises(RuntimeError, match="download failed: boom"):
        mm.install("tts", "piper:en_US-lessac-medium")
