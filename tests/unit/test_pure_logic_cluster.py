"""Focused unit tests for uncovered pure-logic branches across small core modules."""

from __future__ import annotations

import logging
import struct
import subprocess
import sys
import types
import wave
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import pytest

from vicp.core import (
    audio_analysis as audio_analysis_mod,
)
from vicp.core import (
    audio_enhance as audio_enhance_mod,
)
from vicp.core import (
    beats as beats_mod,
)
from vicp.core import (
    cache as cache_mod,
)
from vicp.core import (
    color_grade as color_grade_mod,
)
from vicp.core import (
    config as config_mod,
)
from vicp.core import (
    fonts as fonts_mod,
)
from vicp.core import (
    gpu as gpu_mod,
)
from vicp.core import (
    paste_video as paste_video_mod,
)
from vicp.core.approval_gate import can_complete, enforce, enforce_approval
from vicp.core.audio_analysis import analyze_audio
from vicp.core.audio_enhance import enhance
from vicp.core.audio_mixer import MixPlan, Track
from vicp.core.avatar import Avatar, AvatarScene, LipSyncPlan, build_avatar_bundle, estimate_duration_s
from vicp.core.beats import detect_beats, nearest_beat
from vicp.core.budget import BudgetMode
from vicp.core.cache import cached
from vicp.core.character import (
    Action,
    ActionTimeline,
    CharacterDesign,
    CharacterQA,
    Pose,
    PoseLibrary,
    RigPart,
    RigPlan,
    build_character_bundle,
)
from vicp.core.clip_retrieval import ClipCandidate, RetrievalResult, rank_clips, top_k
from vicp.core.color_grade import apply_lut
from vicp.core.composition_validator import validate_composition
from vicp.core.contract_tests import check_tool_contract, run_contracts
from vicp.core.cost_tracker import CostTracker
from vicp.core.db import Store
from vicp.core.events import EventLog
from vicp.core.export_bundle import build_bundle
from vicp.core.paste_video import PasteVideoPlan, estimate_cost, plan_from_reference
from vicp.core.provider_contracts import cheapest, get_contract, list_contracts, to_dict

_ARABIC = "\u0645\u0631\u062d\u0628\u0627"
_LATIN_CPS = {ord(c) for c in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"}
_ARABIC_CPS = {ord(c) for c in _ARABIC}
_VALID_LOUDNORM = '{"input_i": "-14.0", "input_tp": "-0.05", "input_lra": "5.0"}'


# -------------------------------------------------------------------------------------- audio_analysis


def _completed(stderr: str = "", stdout: str = "") -> SimpleNamespace:
    return SimpleNamespace(stderr=stderr, stdout=stdout, returncode=0)


def _install_audio_fakes(
    monkeypatch: pytest.MonkeyPatch,
    *,
    loudnorm_stderr: str = _VALID_LOUDNORM,
    silence_stderr: str = "",
    ffprobe_stdout: str = '{"format": {"duration": "2.0"}}',
    ffprobe_path: str | None = "/fake/ffprobe",
    loudnorm_exc: BaseException | None = None,
    silence_exc: BaseException | None = None,
) -> None:
    def _which(name: str) -> str | None:
        if name == "ffmpeg":
            return "/fake/ffmpeg"
        if name == "ffprobe":
            return ffprobe_path
        return None

    def _run(args: object, **_kwargs: object) -> SimpleNamespace:
        parts = [str(a) for a in args]
        if any("loudnorm=" in part for part in parts):
            if loudnorm_exc is not None:
                raise loudnorm_exc
            return _completed(stderr=loudnorm_stderr)
        silence_hit = any(
            "silencedetect=" in part or "silencedetect " in part or ("silencedetect" in part and "noise=" in part)
            for part in parts
        )
        if silence_hit:
            if silence_exc is not None:
                raise silence_exc
            return _completed(stderr=silence_stderr)
        return _completed(stdout=ffprobe_stdout)

    monkeypatch.setattr(audio_analysis_mod.shutil, "which", _which)
    monkeypatch.setattr(audio_analysis_mod.subprocess, "run", _run)


def test_audio_analysis_missing_and_no_ffmpeg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    missing = analyze_audio(tmp_path / "nope.wav")
    assert missing.ok is False
    assert missing.errors == ["file not found"]

    dummy = tmp_path / "a.wav"
    dummy.write_bytes(b"not audio")
    monkeypatch.setattr(audio_analysis_mod.shutil, "which", lambda _name: None)
    result = analyze_audio(dummy)
    assert result.ok is False
    assert result.errors == ["ffmpeg not found"]


def test_audio_analysis_loudnorm_oserror_and_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dummy = tmp_path / "a.wav"
    dummy.write_bytes(b"x")

    _install_audio_fakes(monkeypatch, loudnorm_exc=OSError("loudnorm boom"))
    result = analyze_audio(dummy)
    assert result.ok is False
    assert result.errors == ["loudnorm boom"]

    _install_audio_fakes(monkeypatch, loudnorm_exc=subprocess.TimeoutExpired(cmd="ffmpeg", timeout=3))
    timed_out = analyze_audio(dummy)
    assert timed_out.ok is False
    assert timed_out.errors and "timed out" in timed_out.errors[0]

    _install_audio_fakes(monkeypatch, loudnorm_stderr="ffmpeg version banner without json")
    no_output = analyze_audio(dummy)
    assert no_output.lufs is None
    assert no_output.errors == ["loudnorm output missing"]


def test_audio_analysis_bad_loudnorm_and_bad_silence_lines(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dummy = tmp_path / "a.wav"
    dummy.write_bytes(b"x")
    silence_stderr = "\n".join(
        [
            "[silencedetect @ 0x1] silence_start: not-a-number",
            "[silencedetect @ 0x1] silence_start:",
            "silence_start: 0.5",
            "silence_end: bogus",
            "silence_end:",
            "silence_end: 1.5",
            "silence_end: 9.9",
        ]
    )
    _install_audio_fakes(
        monkeypatch,
        loudnorm_stderr='{"input_i": "loud", "input_tp": "-1.0", "input_lra": "5.0"}',
        silence_stderr=silence_stderr,
    )
    result = analyze_audio(dummy)
    assert result.errors == ["could not parse loudnorm output"]
    assert result.lufs is None
    assert result.silence_ratio == 0.5


def test_audio_analysis_no_ffprobe_skips_duration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dummy = tmp_path / "a.wav"
    dummy.write_bytes(b"x")
    _install_audio_fakes(
        monkeypatch,
        silence_stderr="silence_start: 0.0\nsilence_end: 1.0\n",
        ffprobe_path=None,
    )
    result = analyze_audio(dummy)
    assert result.errors == []
    assert result.lufs == -14.0
    assert result.clipping is True
    assert result.silence_ratio == 0.0


def test_audio_analysis_ffprobe_unparsable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dummy = tmp_path / "a.wav"
    dummy.write_bytes(b"x")
    _install_audio_fakes(
        monkeypatch,
        silence_stderr="silence_start: 0.0\nsilence_end: 1.0\n",
        ffprobe_stdout="this is not json",
    )
    result = analyze_audio(dummy)
    assert result.errors == []
    assert result.silence_ratio == 0.0


def test_audio_analysis_silence_stage_oserror(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dummy = tmp_path / "a.wav"
    dummy.write_bytes(b"x")
    _install_audio_fakes(monkeypatch, silence_exc=OSError("silence boom"))
    result = analyze_audio(dummy)
    assert result.lufs == -14.0
    assert result.errors == ["silence boom"]
    assert result.silence_ratio == 0.0


def test_audio_analysis_real_tone_and_silence(media: dict[str, Path]) -> None:
    tone = analyze_audio(media["tone"])
    assert tone.ok is True
    assert tone.errors == []
    assert tone.lufs is not None
    assert tone.silence_ratio == 0.0

    silence = analyze_audio(media["silence"])
    assert silence.errors == []
    assert silence.silence_ratio == 1.0


# -------------------------------------------------------------------------------------- beats


def _write_wav(path: Path, frames: bytes, *, rate: int = 8000, channels: int = 1, sampwidth: int = 2) -> Path:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(sampwidth)
        w.setframerate(rate)
        w.writeframes(frames)
    return path


def _click_frames(
    *, rate: int = 8000, duration_s: float = 2.0, bursts_s: tuple[float, ...], burst_s: float = 0.01
) -> bytes:
    total = int(rate * duration_s)
    samples = [0] * total
    burst_len = max(1, int(rate * burst_s))
    for burst in bursts_s:
        start = int(burst * rate)
        for i in range(start, min(total, start + burst_len)):
            samples[i] = 30000
    return struct.pack(f"<{total}h", *samples)


def test_beats_click_train_detects_tempo(tmp_path: Path) -> None:
    path = _write_wav(
        tmp_path / "clicks.wav",
        _click_frames(bursts_s=(0.25, 0.75, 1.25, 1.75)),
    )
    grid = detect_beats(path)
    assert 110.0 < grid.bpm < 130.0
    assert len(grid.beats_s) >= 4
    assert grid.confidence > 0.9


def test_beats_single_click_has_no_tempo(tmp_path: Path) -> None:
    path = _write_wav(tmp_path / "one.wav", _click_frames(duration_s=1.0, bursts_s=(0.5,)))
    grid = detect_beats(path)
    assert grid.bpm == 0.0
    assert len(grid.beats_s) == 1
    assert grid.confidence == 0.0


def test_beats_corrupt_empty_and_too_short(tmp_path: Path) -> None:
    assert detect_beats(tmp_path / "missing.wav") == beats_mod.BeatGrid(bpm=0.0, beats_s=[], confidence=0.0)

    steady = _write_wav(tmp_path / "steady.wav", b"\x00\x00" * 8000)
    assert detect_beats(steady) == beats_mod.BeatGrid(bpm=0.0, beats_s=[], confidence=0.0)

    corrupt = tmp_path / "corrupt.wav"
    corrupt.write_bytes(b"this is not a riff wav file")
    assert detect_beats(corrupt) == beats_mod.BeatGrid(bpm=0.0, beats_s=[], confidence=0.0)

    empty = _write_wav(tmp_path / "empty.wav", b"")
    assert detect_beats(empty).bpm == 0.0
    assert detect_beats(empty).beats_s == []

    clicks = _write_wav(tmp_path / "clicks.wav", _click_frames(bursts_s=(0.25, 0.75)))
    too_coarse = detect_beats(clicks, hop_s=1.0)
    assert too_coarse.bpm == 0.0
    assert too_coarse.beats_s == []

    assert nearest_beat([], 1.23) == 1.23
    assert nearest_beat([2.0, 1.0], 1.4) == 1.0


def test_beats_read_wav_widths_and_stereo(tmp_path: Path) -> None:
    path32 = _write_wav(
        tmp_path / "w32.wav",
        struct.pack("<4i", 2147483647, -2147483648, 0, 1073741824),
        sampwidth=4,
    )
    data, rate = beats_mod._read_wav(path32)
    assert rate == 8000
    assert list(data) == pytest.approx([1.0, -1.0, 0.0, 0.5])

    path8 = _write_wav(tmp_path / "w8.wav", bytes([0, 128, 255]), sampwidth=1)
    data, _rate = beats_mod._read_wav(path8)
    assert list(data) == pytest.approx([-1.0, 0.0, 0.9921875])

    stereo = _write_wav(
        tmp_path / "stereo.wav",
        struct.pack("<4h", 16384, -16384, 32767, 0),
        channels=2,
    )
    data, _rate = beats_mod._read_wav(stereo)
    assert list(data) == pytest.approx([0.0, 0.49998474])


# -------------------------------------------------------------------------------------- clip_retrieval


def test_clip_candidate_normalizes_weird_values() -> None:
    none_tags = ClipCandidate(clip_id="n", tags=None)
    assert none_tags.tags == []

    weird = ClipCandidate(clip_id="w", tags=123, score="bad", relevance=None)
    assert weird.tags == ["123"]
    assert weird.score == 0.0
    assert weird.relevance == 0.0

    nested = ClipCandidate(clip_id="x", tags=[["Action", None], ("DRAMA",), {"Dance"}])
    assert set(nested.tags) == {"action", "drama", "dance"}

    cord = ClipCandidate(clip_id="s", tags="Action, Drama  dance")
    assert cord.tags == ["action", "drama", "dance"]


def test_retrieval_result_aliases_and_sequence_protocol() -> None:
    c1 = ClipCandidate(clip_id="a", tags=["action"])
    c2 = ClipCandidate(clip_id="b", tags=["drama"])
    result = RetrievalResult(ranked=[c1, c2], query="action", total=2)
    assert result.results is result.ranked
    assert result.clips is result.ranked
    assert result.candidates is result.ranked
    assert len(result) == 2
    assert list(result) == [c1, c2]
    assert result[0] is c1
    assert result[-1] is c2
    assert result[0:1] == [c1]


def test_rank_clips_empty_query_none_and_result_inputs() -> None:
    low = ClipCandidate(clip_id="low", tags=["action"], score=0.1)
    high = ClipCandidate(clip_id="high", tags=["drama"], score=0.9)

    by_score = rank_clips([low, high], "")
    assert [c.clip_id for c in by_score.ranked] == ["high", "low"]
    assert by_score.metadata["query_tags"] == []
    assert by_score.metadata["top_overlap"] == 0

    empty = rank_clips(None, "action")
    assert empty.ranked == []
    assert empty.total == 0
    assert "top_score" not in empty.metadata
    assert "top_overlap" not in empty.metadata

    as_list_query = rank_clips(empty, ["action", "scene"])
    assert as_list_query.metadata["query"] == "action scene"
    assert as_list_query.metadata["query_tags"] == ["action", "scene"]
    assert as_list_query.query == str(["action", "scene"])

    wrapped = RetrievalResult(ranked=[low, high])
    reranked = rank_clips(wrapped, "action")
    assert reranked.ranked[0].clip_id == "low"

    from_gen = rank_clips((c for c in [low, high]), "drama")
    assert from_gen.ranked[0].clip_id == "high"
    assert from_gen.total == 2


def test_rank_clips_tie_breaking() -> None:
    a = ClipCandidate(clip_id="b", tags=["action"], score=0.5, relevance=0.1)
    b = ClipCandidate(clip_id="a", tags=["action"], score=0.5, relevance=0.9)
    c = ClipCandidate(clip_id="c", tags=["action"], score=0.5, relevance=0.9)
    result = rank_clips([a, b, c], "action")
    assert [x.clip_id for x in result.ranked] == ["a", "c", "b"]


def test_top_k_guards_and_caps() -> None:
    cands = [ClipCandidate(clip_id=str(i)) for i in range(3)]
    result = RetrievalResult(ranked=cands)
    assert top_k(cands, None) == []
    assert top_k(cands, "bad") == []
    assert top_k(cands, object()) == []
    assert top_k(cands, 0) == []
    assert top_k(cands, -2) == []
    assert top_k(None, 3) == []
    assert top_k(result, 99) == cands
    assert top_k(tuple(cands), 2) == cands[:2]
    assert top_k(cands, 1) == cands[:1]


# -------------------------------------------------------------------------------------- composition_validator


def test_validate_composition_branch_coverage() -> None:
    valid = validate_composition(
        {
            "width": 1920,
            "height": 1080,
            "fps": 30,
            "layers": [{"start": 0, "end": 10}],
            "audio": [{"gain_db": 3}],
        }
    )
    assert valid.ok is True
    assert valid.issues == []

    layers_not_list = validate_composition({"width": 1, "height": 2, "fps": 30, "layers": "nope"})
    assert layers_not_list.ok is False
    assert [(i.severity, i.message, i.location) for i in layers_not_list.issues] == [
        ("error", "layers must be a list", "layers")
    ]

    mixed = validate_composition(
        {
            "layers": [
                "not-a-dict",
                {},
                {"start": 5, "end": 3},
                {"start": "soon", "end": 1},
            ],
            "audio": "not-a-list",
        }
    )
    assert mixed.ok is False
    messages = [i.message for i in mixed.issues]
    assert "missing width/height" in messages
    assert "missing fps; defaulting to 30" in messages
    assert "layer 0 not a dict" in messages
    assert "layer 1 missing start/end" in messages
    assert "layer 2 end <= start" in messages
    assert not any("layer 3" in m for m in messages)

    loud = validate_composition(
        {
            "width": 10,
            "height": 10,
            "fps": 24,
            "layers": [],
            "audio": [{"gain_db": 7}, "skip-me", {"gain_db": "loud"}, {"gain_db": 6}],
        }
    )
    assert loud.ok is True
    assert [(i.severity, i.message, i.location) for i in loud.issues] == [
        ("warning", "audio 0 gain 7dB high", "audio[0]")
    ]


# -------------------------------------------------------------------------------------- avatar & character


def test_avatar_validate_error_branches_and_bundle() -> None:
    assert Avatar(id="a1", provider="heygen").validate() == []
    bad_avatar = Avatar(id="", provider="")
    assert bad_avatar.validate() == ["missing avatar id", "missing provider"]

    bad_plan = LipSyncPlan(avatar_id="", audio_asset="", start_f=5, end_f=5)
    assert bad_plan.validate() == [
        "missing avatar_id",
        "missing audio_asset",
        "end_f must be greater than start_f",
    ]

    bundle = build_avatar_bundle([AvatarScene(avatar=bad_avatar, lip_sync=bad_plan)])
    assert bundle["ok"] is False
    assert bundle["errors"] == [
        "scene 0 avatar: missing avatar id",
        "scene 0 avatar: missing provider",
        "scene 0 lip_sync: missing avatar_id",
        "scene 0 lip_sync: missing audio_asset",
        "scene 0 lip_sync: end_f must be greater than start_f",
    ]
    assert estimate_duration_s(bad_plan) == 0.0
    good_plan = LipSyncPlan(avatar_id="a1", audio_asset="vo.wav", start_f=10, end_f=40)
    assert good_plan.validate() == []
    assert estimate_duration_s(good_plan, fps=30) == 1.0


def test_character_validate_error_branches_and_bundle() -> None:
    bad_design = CharacterDesign(id="", name="", height_px=0)
    assert bad_design.validate() == [
        "missing id",
        "missing name",
        "height_px must be positive",
    ]

    empty_rig = RigPlan(character_id="c1", parts=[])
    assert empty_rig.validate() == ["rig has no parts"]

    orphan = RigPlan(character_id="c1", parts=[RigPart("arm", parent="missing")])
    assert orphan.validate() == ["part arm: unknown parent missing"]

    library = PoseLibrary(character_id="c1", poses=[Pose("idle")])
    assert library.get("idle") is not None
    assert library.get("wave") is None

    bad_action = ActionTimeline(character_id="c1", actions=[Action("jump", 10, 10)])
    assert bad_action.validate() == ["action jump: end_f <= start_f"]

    assert CharacterQA(character_id="c1", verdict="maybe").validate() == ["invalid verdict"]
    assert CharacterQA(character_id="c1", verdict="pass").validate() == []

    design = CharacterDesign(id="c1", name="Hero")
    rig = RigPlan(character_id="c1", parts=[RigPart("root")])
    mismatched_poses = PoseLibrary(character_id="someone-else", poses=[Pose("idle")])
    timeline = ActionTimeline(character_id="c1", actions=[Action("idle", 0, 10)])
    bundle = build_character_bundle(design, rig, mismatched_poses, timeline)
    assert bundle["ok"] is False
    assert bundle["errors"] == ["pose library character_id mismatch"]

    matching = build_character_bundle(design, rig, PoseLibrary(character_id="c1", poses=[Pose("idle")]), timeline)
    assert matching["ok"] is True
    assert matching["errors"] == []


# -------------------------------------------------------------------------------------- cache


@pytest.fixture
def unbound_cache() -> Iterator[None]:
    cache_mod.bind_store(None)
    cache_mod.clear_memory()
    cache_mod.reset_stats()
    yield
    cache_mod.clear_memory()
    cache_mod.bind_store(None)
    cache_mod.reset_stats()


def test_cache_invalidate_without_store(unbound_cache: None) -> None:
    assert unbound_cache is None
    cache_mod.invalidate("missing:once")
    cache_mod.invalidate("missing:twice")
    assert cache_mod._get_store() is None

    calls = 0

    @cached(namespace="pure-cluster-nostore")
    def val(x: int) -> int:
        nonlocal calls
        calls += 1
        return x + 1

    assert val(1) == 2
    assert val.cache_clear() == 0
    assert val(1) == 2 and calls == 2
    val.invalidate(1)
    assert val(1) == 2 and calls == 3
    assert val(1) == 2 and calls == 3
    cache_mod.clear_memory("pure-cluster-nostore:")
    assert cache_mod.stats()["memory_size"] == 0


def test_cache_is_jsonable_failure_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    assert cache_mod._is_jsonable(object()) is False
    assert cache_mod._is_jsonable((1, 2)) is False
    assert cache_mod._is_jsonable({"x": object()}) is False
    assert cache_mod._is_jsonable({"x": (1, 2)}) is False
    assert cache_mod._is_jsonable({"x": 1}) is True

    def _bad_loads(_raw: str) -> object:
        raise ValueError("bad json")

    monkeypatch.setattr(cache_mod.json, "loads", _bad_loads)
    assert cache_mod._is_jsonable({"x": 1}) is False


def test_cache_negative_ttl_rejected(unbound_cache: None) -> None:
    assert unbound_cache is None
    with pytest.raises(ValueError, match="ttl_s must be non-negative"):
        cached(ttl_s=-1.0)


def test_cache_memory_tier_expiry(unbound_cache: None, monkeypatch: pytest.MonkeyPatch) -> None:
    assert unbound_cache is None
    now = [1000.0]
    monkeypatch.setattr(cache_mod.time, "time", lambda: now[0])
    calls = 0

    @cached(ttl_s=10, namespace="pure-cluster-memory-expiry")
    def val(x: int) -> int:
        nonlocal calls
        calls += 1
        return calls

    assert val(1) == 1
    assert val(1) == 1
    assert calls == 1
    now[0] += 11.0
    assert val(1) == 2
    assert calls == 2


def test_cache_non_jsonable_result_stays_in_memory(unbound_cache: None) -> None:
    assert unbound_cache is None
    calls = 0

    @cached(namespace="pure-cluster-nonjson")
    def with_tuple(n: int) -> dict[str, object]:
        nonlocal calls
        calls += 1
        return {"items": (n, n + 1)}

    first = with_tuple(1)
    assert with_tuple(1) is first
    assert calls == 1
    cache_mod.clear_memory()
    with_tuple(1)
    assert calls == 2


def test_cache_memory_eviction_caps_at_max(unbound_cache: None) -> None:
    assert unbound_cache is None
    calls = 0

    @cached(namespace="pure-cluster-evict")
    def ident(n: int) -> int:
        nonlocal calls
        calls += 1
        return n

    for i in range(300):
        assert ident(i) == i
    assert calls == 300
    assert cache_mod.stats()["memory_size"] == 256
    assert ident(299) == 299
    assert calls == 300
    assert ident(0) == 0
    assert calls == 301


def test_cache_clear_and_invalidate_with_closed_store(tmp_path: Path) -> None:
    store = Store(tmp_path / "cache.db")
    cache_mod.bind_store(store)
    cache_mod.clear_memory()
    other = Store(tmp_path / "other.db")
    try:
        calls = 0

        @cached(namespace="pure-cluster-closed")
        def val(x: int) -> int:
            nonlocal calls
            calls += 1
            return x * 3

        assert val(2) == 6
        key = val.make_key(2)
        assert store.cache_get(key) == (True, 6)
        cache_mod.clear_memory()
        assert val(2) == 6 and calls == 1
        cache_mod.unbind_store(other)
        assert cache_mod._get_store() is store
        other.close()
        store.close()
        assert val.cache_clear() == 0
        cache_mod.invalidate(key)
    finally:
        cache_mod.unbind_store(store)
        cache_mod.clear_memory()


# -------------------------------------------------------------------------------------- fonts


class _FakeTTFont:
    CMAPS: ClassVar[dict[str, set[int]]] = {}

    def __init__(self, path: object, fontNumber: int = 0, lazy: bool = True) -> None:
        self._name = Path(str(path)).name.lower()

    def __enter__(self) -> _FakeTTFont:
        return self

    def __exit__(self, *exc: object) -> bool:
        return False

    def getBestCmap(self) -> dict[int, int]:
        return dict.fromkeys(self.CMAPS.get(self._name, set()), 0)


@pytest.fixture
def fake_fonts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, Path]]:
    sys_dir = tmp_path / "sysfonts"
    sys_dir.mkdir()
    paths: dict[str, Path] = {}
    for name in ("latin.ttf", "mixed.ttf", "a.ttf", "b.ttf"):
        p = sys_dir / name
        p.write_bytes(b"fake-font")
        paths[name] = p
    (sys_dir / "notes.txt").write_text("not a font", encoding="utf-8")
    _FakeTTFont.CMAPS = {
        "latin.ttf": set(_LATIN_CPS),
        "mixed.ttf": set(_LATIN_CPS | _ARABIC_CPS),
        "a.ttf": set(_LATIN_CPS),
        "b.ttf": set(_LATIN_CPS),
    }
    monkeypatch.setattr(fonts_mod, "_user_fonts_dir", lambda: None)
    monkeypatch.setattr(fonts_mod, "font_dirs", lambda _s, _e, _h: [sys_dir])
    monkeypatch.setattr(fonts_mod, "TTFont", _FakeTTFont)
    fonts_mod.refresh_fonts()
    yield paths
    fonts_mod.refresh_fonts()


def test_font_dirs_windows_darwin_and_snap(tmp_path: Path) -> None:
    home = tmp_path / "home"
    windows = fonts_mod.font_dirs("Windows", {"WINDIR": r"D:\Win", "LOCALAPPDATA": r"D:\Local"}, home)
    assert [str(p) for p in windows] == [
        str(Path(r"D:\Win") / "Fonts"),
        str(Path(r"D:\Local") / "Microsoft" / "Windows" / "Fonts"),
    ]

    defaults = fonts_mod.font_dirs("Windows", {}, home)
    assert defaults[0].name == "Fonts"
    assert "Windows" in str(defaults[0])
    assert defaults[1] == home / "AppData" / "Local" / "Microsoft" / "Windows" / "Fonts"

    darwin = fonts_mod.font_dirs("Darwin", {}, home)
    assert darwin == [Path("/System/Library/Fonts"), Path("/Library/Fonts"), home / "Library" / "Fonts"]

    linux = fonts_mod.font_dirs("Linux", {"SNAP": "/snap/myapp"}, home)
    assert linux[-1] == Path("/snap/myapp/usr/share/fonts")
    assert fonts_mod.font_dirs("Linux", {}, home)[-1] == home / ".local" / "share" / "fonts"

    user_dir = tmp_path / "userfonts"
    fonts_mod.set_user_fonts_dir(user_dir)
    try:
        assert fonts_mod._user_fonts_dir() == user_dir
    finally:
        fonts_mod.set_user_fonts_dir(None)


def test_user_fonts_dir_settings_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(fonts_mod._STATE, "user_fonts_dir", None)

    def _boom() -> object:
        raise RuntimeError("settings unavailable")

    monkeypatch.setattr(config_mod, "Settings", _boom)
    assert fonts_mod._user_fonts_dir() is None


def test_font_index_skips_non_font_files(fake_fonts: dict[str, Path]) -> None:
    index = fonts_mod.font_index()
    assert index["latin.ttf"] == fake_fonts["latin.ttf"]
    assert "notes.txt" not in index
    assert all(name.endswith(fonts_mod.FONT_EXTS) for name in index)


def test_font_scan_and_extensionless_preferred(fake_fonts: dict[str, Path]) -> None:
    assert fonts_mod._scan_fonts("Hello") == fake_fonts["a.ttf"]
    assert fonts_mod.find_font("Hello", preferred="latin") == fake_fonts["latin.ttf"]
    assert fonts_mod.find_font("Hello", preferred="missing-face") == fake_fonts["a.ttf"]
    mixed_text = f"Hello {_ARABIC}"
    assert fonts_mod.find_font(mixed_text, preferred="latin.ttf") == fake_fonts["mixed.ttf"]
    assert fonts_mod.covers(fake_fonts["latin.ttf"], "Hello")
    assert fonts_mod.covers_letters(fake_fonts["mixed.ttf"], mixed_text)
    assert fonts_mod.covers_all(fake_fonts["mixed.ttf"], "Hello")
    assert fonts_mod.coverage(fake_fonts["mixed.ttf"], mixed_text, "text") is True
    assert fonts_mod.coverage(fake_fonts["mixed.ttf"], mixed_text, "letters") is True
    assert fonts_mod.has_rtl(_ARABIC) is True
    assert fonts_mod.has_rtl("Hello") is False
    assert fonts_mod.find_shared_font(["Hello"]) == fonts_mod.find_font("Hello")


def test_font_find_via_known_name(fake_fonts: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    known_dir = tmp_path / "knownfonts"
    known_dir.mkdir()
    known = known_dir / "DejaVuSans-Bold.ttf"
    known.write_bytes(b"fake-font")
    _FakeTTFont.CMAPS = {"dejavusans-bold.ttf": set(_LATIN_CPS)}
    monkeypatch.setattr(fonts_mod, "font_dirs", lambda _s, _e, _h: [known_dir])
    fonts_mod.refresh_fonts()
    assert fonts_mod.find_font("Hello") == known


def test_font_find_none_when_nothing_covers(
    fake_fonts: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    only_latin = tmp_path / "latinonly"
    only_latin.mkdir()
    (only_latin / "latin.ttf").write_bytes(b"fake-font")
    monkeypatch.setattr(fonts_mod, "font_dirs", lambda _s, _e, _h: [only_latin])
    fonts_mod.refresh_fonts()
    with caplog.at_level(logging.WARNING, logger="vicp"):
        assert fonts_mod.find_font(_ARABIC) is None
    assert "no installed font covers" in caplog.text


def test_font_coverage_unreadable_font(tmp_path: Path) -> None:
    fonts_mod.refresh_fonts()
    bogus = tmp_path / "bogus.ttf"
    bogus.write_bytes(b"not a real font file")
    assert fonts_mod._coverage(bogus, "Hello") == (0, 5)
    assert fonts_mod.coverage(bogus, "Hello!", "all") is False
    assert fonts_mod.coverage(bogus, "Hello", "letters") is False
    assert fonts_mod.coverage(bogus, "!!!", "letters") is True
    fonts_mod.refresh_fonts()


# -------------------------------------------------------------------------------------- gpu


def _fake_torch(
    *,
    cuda_available: bool,
    mps_available: bool | None,
    name: str = "Fake GPU",
    total_memory: int = 24 * 1024**3,
) -> types.ModuleType:
    torch_mod = types.ModuleType("torch")
    torch_mod.__version__ = "2.0.0-fake"
    cuda_ns = SimpleNamespace(
        is_available=lambda: cuda_available,
        get_device_properties=lambda _idx: SimpleNamespace(total_memory=total_memory),
        get_device_name=lambda _idx: name,
    )
    if mps_available is None:
        backends_ns = SimpleNamespace()
    else:
        backends_ns = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps_available))
    torch_mod.cuda = cuda_ns
    torch_mod.backends = backends_ns
    return torch_mod


def _patch_torch_presence(monkeypatch: pytest.MonkeyPatch, present: bool) -> None:
    if present:
        monkeypatch.setattr(gpu_mod.importlib.util, "find_spec", lambda _name, *_a, **_k: object())
    else:
        monkeypatch.setattr(gpu_mod.importlib.util, "find_spec", lambda _name, *_a, **_k: None)


def _patch_nvidia_smi(monkeypatch: pytest.MonkeyPatch, *, path: str | None, run: object) -> None:
    monkeypatch.setattr(gpu_mod.shutil, "which", lambda name: path if name == "nvidia-smi" else None)
    monkeypatch.setattr(gpu_mod.subprocess, "run", run)


def test_gpu_cuda_branch(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_torch_presence(monkeypatch, True)
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(cuda_available=True, mps_available=False))
    info = gpu_mod.detect_gpu()
    assert info.available is True
    assert info.backend == "cuda"
    assert info.name == "Fake GPU"
    assert info.vram_gb == 24.0
    assert info.torch_version == "2.0.0-fake"
    models = gpu_mod.runnable_models(info)
    assert "ltx-video" in [m.model for m in models]
    assert "hunyuan-video" in [m.model for m in models]
    assert "sd-xl" in [m.model for m in models]
    assert gpu_mod.runnable_models(gpu_mod.GpuInfo(available=False)) == []
    summary = gpu_mod.summary(info)
    assert summary["available"] is True
    assert "ltx-video" in summary["runnable_models"]
    assert gpu_mod.summary(gpu_mod.GpuInfo(available=False))["runnable_models"] == []


def test_gpu_mps_branch(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_torch_presence(monkeypatch, True)
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(cuda_available=False, mps_available=True))
    info = gpu_mod.detect_gpu()
    assert info.available is True
    assert info.backend == "mps"
    assert info.name == "Apple MPS"
    assert info.torch_version == "2.0.0-fake"


def test_gpu_torch_present_but_no_device(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_torch_presence(monkeypatch, True)
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(cuda_available=False, mps_available=None))
    _patch_nvidia_smi(monkeypatch, path=None, run=lambda *_a, **_k: _completed())
    info = gpu_mod.detect_gpu()
    assert info.available is False
    assert info.backend == "none"


def test_gpu_torch_probe_exception_falls_through(monkeypatch: pytest.MonkeyPatch) -> None:
    def _raise() -> bool:
        raise RuntimeError("cuda exploded")

    _patch_torch_presence(monkeypatch, True)
    fake = _fake_torch(cuda_available=False, mps_available=False)
    fake.cuda.is_available = _raise
    monkeypatch.setitem(sys.modules, "torch", fake)
    _patch_nvidia_smi(monkeypatch, path=None, run=lambda *_a, **_k: _completed())
    info = gpu_mod.detect_gpu()
    assert info.available is False


def test_gpu_nvidia_smi_success(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_torch_presence(monkeypatch, False)
    _patch_nvidia_smi(
        monkeypatch,
        path="/usr/bin/nvidia-smi",
        run=lambda *_a, **_k: SimpleNamespace(stdout="NVIDIA GeForce RTX 4090, 24564\n", stderr="", returncode=0),
    )
    info = gpu_mod.detect_gpu()
    assert info.available is True
    assert info.backend == "cuda"
    assert info.name == "NVIDIA GeForce RTX 4090"
    assert info.vram_gb == 23.99


def test_gpu_nvidia_smi_unparsable_outputs(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_torch_presence(monkeypatch, False)
    for stdout in ("", "mystery line without comma\n", "GPU, not-a-number\n"):
        _patch_nvidia_smi(
            monkeypatch,
            path="/usr/bin/nvidia-smi",
            run=lambda *_a, _s=stdout, **_k: SimpleNamespace(stdout=_s, stderr="", returncode=0),
        )
        assert gpu_mod.detect_gpu().available is False


def test_gpu_nvidia_smi_run_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_torch_presence(monkeypatch, False)

    def _boom(*_a: object, **_k: object) -> object:
        raise OSError("smi missing")

    _patch_nvidia_smi(monkeypatch, path="/usr/bin/nvidia-smi", run=_boom)
    assert gpu_mod.detect_gpu().available is False

    def _timeout(*_a: object, **_k: object) -> object:
        raise subprocess.TimeoutExpired(cmd="nvidia-smi", timeout=10)

    _patch_nvidia_smi(monkeypatch, path="/usr/bin/nvidia-smi", run=_timeout)
    assert gpu_mod.detect_gpu().available is False


def test_gpu_absent_everywhere(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_torch_presence(monkeypatch, False)
    _patch_nvidia_smi(monkeypatch, path=None, run=lambda *_a, **_k: _completed())
    info = gpu_mod.detect_gpu()
    assert info.available is False
    assert info.backend == "none"
    assert info.vram_gb == 0.0


# -------------------------------------------------------------------------------------- small modules


def test_compose_dispatcher_lock_no_handler_and_available() -> None:
    from vicp.core.compose_dispatcher import ComposeDispatcher, RenderRuntime, RuntimeSwapError

    dispatcher = ComposeDispatcher()
    dispatcher.register(RenderRuntime.FFMPEG, lambda payload: {"ok": True, "echo": payload})
    dispatcher.register(RenderRuntime.REMOTION, lambda payload: {"ok": True})
    assert dispatcher.available() == ["ffmpeg", "remotion"]
    assert ComposeDispatcher().available() == []

    unlocked = ComposeDispatcher()
    assert unlocked.dispatch(RenderRuntime.HYPERFRAMES, {}) == {
        "ok": False,
        "error": "no handler for hyperframes",
    }

    dispatcher.lock(RenderRuntime.FFMPEG)
    dispatcher.lock(RenderRuntime.FFMPEG)
    assert dispatcher.dispatch(RenderRuntime.FFMPEG, {"x": 1}) == {"ok": True, "echo": {"x": 1}}
    with pytest.raises(RuntimeSwapError, match="runtime locked"):
        dispatcher.lock(RenderRuntime.REMOTION)
    with pytest.raises(RuntimeSwapError, match="runtime locked"):
        dispatcher.dispatch(RenderRuntime.REMOTION, {})


def test_color_grade_no_ffmpeg_and_subprocess_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lut = tmp_path / "grade.cube"
    lut.write_text("LUT_3D_SIZE 2\n", encoding="utf-8")

    monkeypatch.setattr(color_grade_mod.shutil, "which", lambda _name: None)
    assert apply_lut(tmp_path / "in.mp4", lut, tmp_path / "out.mp4") == {
        "ok": False,
        "error": "ffmpeg not found",
    }

    monkeypatch.setattr(color_grade_mod.shutil, "which", lambda _name: "/fake/ffmpeg")
    assert apply_lut(tmp_path / "in.mp4", tmp_path / "missing.cube", tmp_path / "out.mp4") == {
        "ok": False,
        "error": f"lut not found: {tmp_path / 'missing.cube'}",
    }
    monkeypatch.setattr(
        color_grade_mod.subprocess,
        "run",
        lambda *_a, **_k: SimpleNamespace(returncode=0, stderr="graded"),
    )
    assert apply_lut(tmp_path / "in.mp4", lut, tmp_path / "out.mp4") == {
        "ok": True,
        "returncode": 0,
        "stderr": "graded",
    }

    def _boom(*_a: object, **_k: object) -> object:
        raise OSError("grade boom")

    monkeypatch.setattr(color_grade_mod.subprocess, "run", _boom)
    assert apply_lut(tmp_path / "in.mp4", lut, tmp_path / "out.mp4") == {
        "ok": False,
        "error": "grade boom",
    }

    def _timeout(*_a: object, **_k: object) -> object:
        raise subprocess.TimeoutExpired(cmd="ffmpeg", timeout=5)

    monkeypatch.setattr(color_grade_mod.subprocess, "run", _timeout)
    timed = apply_lut(tmp_path / "in.mp4", lut, tmp_path / "out.mp4")
    assert timed["ok"] is False
    assert "timed out" in timed["error"]


def test_audio_enhance_without_denoise_and_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audio_enhance_mod.shutil, "which", lambda _name: None)
    assert enhance("/in.wav", "/out.wav") == {"ok": False, "error": "ffmpeg not found"}
    captured: list[list[str]] = []

    def _run(args: object, **_kwargs: object) -> SimpleNamespace:
        captured.append([str(a) for a in args])
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(audio_enhance_mod.shutil, "which", lambda _name: "/fake/ffmpeg")
    monkeypatch.setattr(audio_enhance_mod.subprocess, "run", _run)
    result = enhance("/in.wav", "/out.wav", denoise=False, normalize_lufs=-14.0)
    assert result == {"ok": True, "returncode": 0}
    flat = " ".join(captured[0])
    assert "loudnorm=I=-14.0:TP=-1.5:LRA=11" in flat
    assert "afftdn" not in flat

    def _boom(*_a: object, **_k: object) -> object:
        raise OSError("enhance boom")

    monkeypatch.setattr(audio_enhance_mod.subprocess, "run", _boom)
    assert enhance("/in.wav", "/out.wav") == {"ok": False, "error": "enhance boom"}


def test_audio_mixer_empty_and_fade_out() -> None:
    assert MixPlan().ffmpeg_filter() == ""
    plan = MixPlan(tracks=[Track(path="a.wav", fade_out_s=1.5)])
    rendered = plan.ffmpeg_filter()
    assert "afade=t=out:st=0:d=1.5" in rendered
    assert "amix=inputs=1" in rendered

    full = MixPlan(
        tracks=[Track(path="a.wav", gain_db=2.0, fade_in_s=0.5, fade_out_s=1.5), Track(path="b.wav")],
        output="full.wav",
    )
    full_filter = full.ffmpeg_filter()
    assert "afade=t=in:st=0:d=0.5" in full_filter
    assert "afade=t=out:st=0:d=1.5" in full_filter
    assert "volume=2.0dB" in full_filter
    assert full.to_dict()["output"] == "full.wav"


def test_contract_tests_dependencies_failure() -> None:
    result = check_tool_contract(
        name="tool",
        has_execute=True,
        input_schema={},
        output_schema={},
        dependencies_ok=False,
    )
    assert result.ok is False
    assert result.failures == ["dependencies not available"]
    assert result.checks == ["name", "execute", "input_schema", "output_schema", "dependencies"]

    results = run_contracts(
        [{"name": "t", "has_execute": True, "input_schema": {}, "output_schema": {}, "dependencies_ok": False}]
    )
    assert results[0].ok is False
    assert "dependencies not available" in results[0].failures

    all_bad = check_tool_contract(
        name="",
        has_execute=False,
        input_schema=None,
        output_schema=None,
        dependencies_ok=False,
    )
    assert all_bad.ok is False
    assert all_bad.failures == [
        "missing name",
        "missing execute",
        "missing input schema",
        "missing output schema",
        "dependencies not available",
    ]

    good = check_tool_contract(name="t", has_execute=True, input_schema={}, output_schema={}, dependencies_ok=True)
    assert good.ok is True
    assert good.failures == []


def test_cost_tracker_reserve_denied_and_persist_without_path(tmp_path: Path) -> None:
    tracker = CostTracker(cap_usd=1.0, mode=BudgetMode.CAP, approval_threshold=0.5)
    entry = tracker.estimate("gen", 0.2)
    assert tracker.reserve(entry, 5.0) is False
    assert entry.reserved == 0.0

    no_path = CostTracker(cap_usd=10.0)
    no_path.persist()

    with_path = CostTracker(cap_usd=10.0, log_path=tmp_path / "nested" / "costs.json")
    entry2 = with_path.estimate("gen", 0.25)
    assert with_path.needs_approval(0.5) is True
    assert with_path.needs_approval(0.49) is False
    assert with_path.reserve(entry2, 0.25) is True
    with_path.reconcile(entry2, 0.2)
    assert entry2.actual == 0.2
    assert with_path.total_spent() == 0.2
    assert with_path.over_cap() is False
    with_path.persist()
    assert (tmp_path / "nested" / "costs.json").exists()


def test_events_existing_file_and_corrupt_read(tmp_path: Path) -> None:
    fresh = EventLog(tmp_path / "fresh" / "events.json")
    assert fresh.read() == []
    assert (tmp_path / "fresh" / "events.json").read_text(encoding="utf-8") == "[]"

    path = tmp_path / "events.json"
    path.write_text('[{"kind": "boot", "payload": {}, "timestamp": 1.0}]', encoding="utf-8")
    log = EventLog(path)
    assert log.read() == [{"kind": "boot", "payload": {}, "timestamp": 1.0}]
    assert log.since(0.5) == [{"kind": "boot", "payload": {}, "timestamp": 1.0}]
    assert log.since(2.0) == []

    path.write_text("{not json", encoding="utf-8")
    assert log.read() == []

    path.write_text('{"kind": "not-a-list"}', encoding="utf-8")
    assert log.read() == []

    emitted = log.emit("hello", {"n": 1})
    assert emitted.kind == "hello"
    assert log.read()[0]["kind"] == "hello"

    path.unlink()
    assert log.read() == []


def test_export_bundle_missing_source_and_no_manifest(tmp_path: Path) -> None:
    existing = tmp_path / "keep.txt"
    existing.write_text("data", encoding="utf-8")
    out = tmp_path / "bundle"
    result = build_bundle(out, [tmp_path / "missing.txt", existing], manifest=None)
    assert result == out
    assert (out / "keep.txt").read_text(encoding="utf-8") == "data"
    assert not (out / "manifest.json").exists()

    with_manifest = build_bundle(tmp_path / "bundle2", [existing], manifest={"name": "demo"})
    assert (with_manifest / "manifest.json").exists()


def test_paste_video_duplicate_changes_and_cost_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    def _concepts(_analysis: object, _topic: str, *, llm: object = None) -> list[dict[str, object]]:
        return [
            {"keeps": ["pacing", "hook"], "changes": ["topic", "visuals"]},
            {"keeps": ["pacing", "tone"], "changes": ["topic", "angle"]},
            {"keeps": ["hook"], "changes": ["visuals"]},
        ]

    monkeypatch.setattr(paste_video_mod, "propose_concepts", _concepts)
    plan = plan_from_reference({"path": "ref.mp4", "look": "noir"}, "topic", 20.0)
    assert plan.keeps == ["pacing", "hook", "tone"]
    assert plan.changes == ["topic", "visuals", "angle"]
    assert plan.look == "noir"
    assert plan.cost_usd == 0.2
    assert estimate_cost(plan, 0.1) == 2.0

    bare = PasteVideoPlan(keeps=["a", "b", "c"])
    assert estimate_cost(bare, 0.5) == 1.5

    zero_target = PasteVideoPlan(keeps=["only"])
    zero_target.__dict__["_target_duration_s"] = 0.0
    assert estimate_cost(zero_target, 2.0) == 2.0


def test_provider_contracts_cheapest_unknown_capability() -> None:
    assert cheapest("no-such-capability") is None
    assert cheapest("") is None
    assert "fal" in list_contracts()
    fal = get_contract("fal")
    assert fal is not None
    assert fal.provider == "fal"
    stock = cheapest("stock")
    assert stock is not None
    assert stock.provider in {"pexels", "nasa"}
    as_dict = to_dict(fal)
    assert as_dict["provider"] == "fal"
    assert as_dict["models"]


def test_approval_gate_can_complete_and_enforce() -> None:
    denied = can_complete({"status": "completed", "approved": False}, human_gate=True)
    assert denied.allowed is False
    assert denied.reason == "gated stage cannot complete without approval"
    assert can_complete({"status": "completed", "approved": True}, human_gate=True).allowed is True
    assert can_complete({"status": "completed"}, human_gate=False).allowed is True
    assert can_complete({"status": "running"}, human_gate=True).allowed is True
    assert enforce({"status": "completed", "approved": False}, human_gate=True).allowed is False
    assert enforce_approval({"status": "running"}, human_gate=True).allowed is True


def test_audio_analysis_librosa_missing_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util

    from vicp.core import audio_analysis as aa

    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
    with pytest.raises(ImportError, match="librosa is required"):
        aa.tempo_and_beats(tmp_path / "x.wav")


def test_audio_analysis_loudnorm_output_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dummy = tmp_path / "a.wav"
    dummy.write_bytes(b"x")

    def _which(name: str) -> str | None:
        return "/fake/ffmpeg" if name == "ffmpeg" else "/fake/ffprobe"

    def _run(args: object, **_kwargs: object) -> SimpleNamespace:
        parts = [str(a) for a in args]
        if any("loudnorm=" in part for part in parts):
            return _completed(stderr="prefix {not valid json} suffix")
        if any("silencedetect=" in part or ("silencedetect" in part and "noise=" in part) for part in parts):
            return _completed(stderr="")
        return _completed(stdout='{"format": {"duration": "2.0"}}')

    import vicp.core.audio_analysis as aa

    monkeypatch.setattr(aa.shutil, "which", _which)
    monkeypatch.setattr(aa.subprocess, "run", _run)
    result = aa.analyze_audio(dummy)
    assert result.lufs is None
    assert result.errors == ["loudnorm output missing"]


def test_audio_analysis_silence_no_matching_ends(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dummy = tmp_path / "a.wav"
    dummy.write_bytes(b"x")

    def _which(name: str) -> str | None:
        return "/fake/ffmpeg" if name == "ffmpeg" else "/fake/ffprobe"

    def _run(args: object, **_kwargs: object) -> SimpleNamespace:
        parts = [str(a) for a in args]
        if any("loudnorm=" in part for part in parts):
            return _completed(stderr='{"input_i": "-14.0", "input_tp": "-0.05", "input_lra": "5.0"}')
        if any("silencedetect=" in part or ("silencedetect" in part and "noise=" in part) for part in parts):
            return _completed(stderr="silence_start: 0.0\nsilence_start: 1.0")
        return _completed(stdout='{"format": {"duration": "2.0"}}')

    import vicp.core.audio_analysis as aa

    monkeypatch.setattr(aa.shutil, "which", _which)
    monkeypatch.setattr(aa.subprocess, "run", _run)
    result = aa.analyze_audio(dummy)
    assert result.silence_ratio == 0.0


def test_math_text_requires_matplotlib(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util

    from vicp.core import math_text as mt

    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
    with pytest.raises(ImportError, match="matplotlib is required"):
        mt.render_math("x")


def test_math_text_no_resize_when_font_size_zero(tmp_path: Path) -> None:
    from vicp.core import math_text as mt

    img = mt.render_math("x", font_size_px=0)
    assert img.size[0] > 0


def test_shot_recipes_helpers() -> None:
    from vicp.core import shot_recipes as sr

    assert sr.categories()
    assert sr.get("basic-3d-scene") is not None
    assert sr.get("does-not-exist") is None
    assert len(sr.search("")) == len(sr.RECIPES)
    assert len(sr.search("zoom")) > 0
