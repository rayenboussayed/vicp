"""Voice cloning as a first-class feature: enrollment validation, consent gate, storage and TTS wiring."""

from __future__ import annotations

import asyncio
import base64
import subprocess
from pathlib import Path
from typing import Any

import pytest
from mcp import Client

import vicp.core.voices as voices
import vicp.server.mcp_server as mcp_server
from tests.conftest import b64
from vicp.core.db import NotFoundError
from vicp.core.service import Service
from vicp.core.voices import Voice

pytestmark = pytest.mark.anyio


def make_tone(ffmpeg: str, path: Path, seconds: float = 4.0, fmt: str | None = None) -> Path:
    """Synthesize a sine clip with ffmpeg; format follows the file suffix unless fmt is given."""
    args = ["-y", "-v", "error", "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}", "-ar", "48000"]
    if fmt:
        args += ["-f", fmt]
    args.append(str(path))
    subprocess.run([ffmpeg, *args], check=True)
    return path


async def done(svc: Service, job: Any, timeout: float = 120.0) -> Any:
    from vicp.core.db import FINISHED

    for _ in range(int(timeout * 10)):
        current = svc.store.get_job(job.id)
        if current.status in FINISHED:
            return current
        await asyncio.sleep(0.1)
    raise AssertionError(f"job {job.kind} did not finish")


def test_voice_helpers_validate() -> None:
    voices.check_consent(True)
    with pytest.raises(ValueError, match="consent"):
        voices.check_consent(False)
    assert voices.check_extension(Path("a.wav")) == "wav"
    assert voices.check_extension(Path("A.MP3")) == "mp3"
    assert voices.check_extension(Path("a.m4a")) == "m4a"
    with pytest.raises(ValueError, match="WAV/MP3/M4A"):
        voices.check_extension(Path("a.png"))
    with pytest.raises(ValueError, match="WAV/MP3/M4A"):
        voices.check_extension(Path("noext"))
    voices.check_duration(3.0)
    voices.check_duration(120.0)
    voices.check_duration(30.5)
    with pytest.raises(ValueError, match="3s-120s"):
        voices.check_duration(2.9)
    with pytest.raises(ValueError, match="3s-120s"):
        voices.check_duration(120.1)


def test_voice_dest_and_config_dirs(settings: Any) -> None:
    settings.ensure_dirs()
    assert settings.uploads_dir.is_dir()
    dest = voices.voice_dest(settings.uploads_dir, "alice", "wav")
    assert dest == settings.uploads_dir / "voices" / "alice.wav"
    with pytest.raises(ValueError, match="invalid asset name"):
        voices.voice_dest(settings.uploads_dir, "../evil", "wav")


def test_sample_duration_probes_real_file(settings: Any, media: dict[str, Path]) -> None:
    duration = voices.sample_duration(settings.ffprobe, media["tone"])
    assert duration == pytest.approx(1.0, abs=0.05)


def test_db_voice_round_trip(sync_svc: Service) -> None:
    store = sync_svc.store
    assert store.list_voices() == []
    voice = Voice(
        id="alice",
        name="alice",
        model="m",
        sample_path="/tmp/alice.wav",
        language="en",
        consent=True,
        note="n",
        created_at=1.0,
    )
    saved = store.save_voice(voice)
    assert saved.id == "alice" and saved.consent is True
    assert store.get_voice("alice").name == "alice"
    assert store.get_voice("alice").language == "en"
    assert [v.id for v in store.list_voices()] == ["alice"]
    updated = store.save_voice(voice.model_copy(update={"note": "n2", "language": None}))
    assert updated.note == "n2" and updated.language is None
    assert store.get_voice("alice").note == "n2"
    store.delete_voice("alice")
    assert store.list_voices() == []
    with pytest.raises(NotFoundError):
        store.get_voice("alice")
    with pytest.raises(NotFoundError):
        store.delete_voice("alice")


async def test_enroll_consent_gate(svc: Service, media: dict[str, Path]) -> None:
    session = svc.create_session("v")
    svc.import_asset(session.id, "tone.wav", data_base64=b64(media["tone"]))
    with pytest.raises(ValueError, match="consent"):
        svc.voice_enroll(session.id, "alice", "tone.wav", consent=False)


async def test_enroll_rejects_bad_name_ext_and_short_clip(svc: Service, media: dict[str, Path]) -> None:
    session = svc.create_session("v")
    svc.import_asset(session.id, "tone.wav", data_base64=b64(media["tone"]))
    svc.import_asset(session.id, "head.png", data_base64=b64(media["head"]))
    with pytest.raises(ValueError, match="invalid asset name"):
        svc.voice_enroll(session.id, "../evil", "tone.wav", consent=True)
    with pytest.raises(ValueError, match="WAV/MP3/M4A"):
        svc.voice_enroll(session.id, "alice", "head.png", consent=True)
    with pytest.raises(ValueError, match="3s-120s"):
        svc.voice_enroll(session.id, "alice", "tone.wav", consent=True)


async def test_enroll_rejects_too_long_clip(
    svc: Service, media: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    session = svc.create_session("v")
    svc.import_asset(session.id, "tone.wav", data_base64=b64(media["tone"]))
    monkeypatch.setattr("vicp.core.service.sample_duration", lambda _ffprobe, _path: 200.0)
    with pytest.raises(ValueError, match="3s-120s"):
        svc.voice_enroll(session.id, "alice", "tone.wav", consent=True)


async def test_enroll_list_reenroll_and_delete(svc: Service, settings: Any) -> None:
    wav = make_tone(settings.ffmpeg, settings.data_dir.parent / "sample.wav")
    mp3 = make_tone(settings.ffmpeg, settings.data_dir.parent / "sample_src.mp3")
    session = svc.create_session("v")
    svc.import_asset(session.id, "sample.wav", path=str(wav))
    voice = svc.voice_enroll(session.id, "alice", "sample.wav", language="en", consent=True, note="hi")
    assert voice.id == "alice" and voice.language == "en" and voice.note == "hi"
    assert voice.model == svc.runtime.tts_model and voice.consent is True
    assert Path(voice.sample_path) == settings.uploads_dir / "voices" / "alice.wav"
    assert Path(voice.sample_path).is_file()
    assert [v.id for v in svc.voice_list()] == ["alice"]
    # Re-enroll the same extension: overwrite in place.
    voice2 = svc.voice_enroll(session.id, "alice", "sample.wav", consent=True)
    assert Path(voice2.sample_path).is_file()
    # Re-enroll a different extension: the stale sample is removed.
    svc.import_asset(session.id, "sample.mp3", path=str(mp3))
    voice3 = svc.voice_enroll(session.id, "alice", "sample.mp3", consent=True)
    assert Path(voice3.sample_path).suffix == ".mp3"
    assert not (settings.uploads_dir / "voices" / "alice.wav").exists()
    svc.voice_delete("alice")
    assert svc.voice_list() == [] and not Path(voice3.sample_path).exists()
    with pytest.raises(NotFoundError):
        svc.store.get_voice("alice")
    with pytest.raises(NotFoundError):
        svc.voice_delete("alice")


async def test_voice_delete_never_unlinks_outside_the_voices_dir(svc: Service, settings: Any) -> None:
    victim = settings.data_dir.parent / "victim.wav"
    victim.write_bytes(b"keep me")
    svc.store.save_voice(Voice(id="mallory", name="mallory", model="m", sample_path=str(victim), created_at=0.0))
    svc.voice_delete("mallory")
    assert victim.exists()  # the row is gone; the outside file is untouched
    assert svc.voice_list() == []
    with pytest.raises(ValueError, match="invalid asset name"):
        svc.voice_delete("../mallory")


async def test_tts_mutual_exclusion_and_missing_voice(svc: Service, media: dict[str, Path]) -> None:
    session = svc.create_session("v")
    svc.import_asset(session.id, "ref.wav", data_base64=b64(media["tone"]))
    with pytest.raises(ValueError, match="either voice_id or speaker_asset"):
        svc.tts(session.id, "hi", "o.wav", speaker_asset="ref.wav", voice_id="alice")
    with pytest.raises(NotFoundError):
        svc.tts(session.id, "hi", "o.wav", voice_id="ghost")


async def test_tts_with_enrolled_voice(
    svc: Service, settings: Any, media: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    import vicp.core.service as service_mod

    wav = make_tone(settings.ffmpeg, settings.data_dir.parent / "enroll.wav")
    session = svc.create_session("v")
    svc.import_asset(session.id, "enroll.wav", path=str(wav))
    voice = svc.voice_enroll(session.id, "narrator", "enroll.wav", consent=True)
    seen: dict[str, Any] = {}

    def synthesize(*_a: Any, out: Path, speaker_wav: Path | None, **kw: Any) -> dict[str, Any]:
        seen["speaker_wav"] = speaker_wav
        out.write_bytes(media["tone"].read_bytes())
        return {"model": kw["model"], "device": "cpu"}

    monkeypatch.setattr(service_mod.speech, "synthesize", synthesize)
    job = await done(svc, svc.tts(session.id, "Hello world", "lined.wav", voice_id="narrator"))
    assert job.status.value == "done" and seen["speaker_wav"] == Path(voice.sample_path)
    assert job.result["duration_s"] == pytest.approx(1.0, abs=0.05)


async def test_mcp_voice_tools(svc: Service, settings: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    import vicp.core.service as service_mod

    wav = make_tone(settings.ffmpeg, settings.data_dir.parent / "mcp.wav")
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as client:

        async def call(tool: str, **args: Any) -> Any:
            response = await client.call_tool(tool, args)
            assert not response.is_error, response.content[0].text  # type: ignore[union-attr]
            return response.structured_content if response.structured_content is not None else response.content

        session_id = (await call("session_create", title="v"))["id"]
        await call(
            "asset_import",
            session_id=session_id,
            name="mcp.wav",
            data_base64=base64.b64encode(wav.read_bytes()).decode(),
        )
        refused = await client.call_tool(
            "voice_enroll", {"session_id": session_id, "name": "mcp", "sample_asset": "mcp.wav"}
        )
        assert refused.is_error and "consent" in refused.content[0].text.lower()  # type: ignore[union-attr]
        enrolled = await call("voice_enroll", session_id=session_id, name="mcp", sample_asset="mcp.wav", consent=True)
        assert enrolled["id"] == "mcp"
        assert [v["id"] for v in (await call("voice_list"))["result"]] == ["mcp"]

        def synthesize(*_a: Any, out: Path, **_k: Any) -> dict[str, Any]:
            out.write_bytes(wav.read_bytes())
            return {"model": "m", "device": "cpu"}

        monkeypatch.setattr(service_mod.speech, "synthesize", synthesize)
        tts_job = await call("tts", session_id=session_id, text="hello", voice_id="mcp")
        assert tts_job["status"] == "done"
        assert (await call("voice_delete", name="mcp")) == {"deleted": "mcp"}
        assert (await call("voice_list"))["result"] == []
