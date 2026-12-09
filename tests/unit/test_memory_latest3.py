"""Memory/leak tests for further modules no other ``test_memory*.py`` covers.

Same style as ``test_memory_last.py``: a warm-up call so module imports and shared
caches are not counted as growth, then ``tracemalloc`` over a repeated loop, plus a
weakref where retention is the risk. Bounds are deliberately generous (whole
mebibytes, never absolute allocation counts) - these tests catch leaks and
unbounded growth, they do not measure exact allocations.

Each API was grepped across every ``test_memory*.py`` first. The suggested
``replay_run.build_replay`` (``test_memory_recent.py``), ``backlot_board.to_dict``
(``test_memory_final.py``), ``film_html.film_to_timeline`` (``test_memory_latest.py``)
and ``waveform.to_svg`` (``test_memory_core_extra.py``) APIs are already covered by
another memory test, so they are left out. What remains here:
``media.audio`` (synthesized SFX and effects), ``qa_integration.run_checks``,
``audio_analysis`` (loudness windows and track sampling), ``storyboard_gate``
approval round-trips, ``avatar`` bundle validation, ``paste_video`` reference
plans - and two modules that only have partial coverage elsewhere:
``stage_skills.load_skills`` (``test_memory_final.py`` covers parse/render/validate)
and ``previewer.seek`` (``test_memory_newest.py`` covers the LRU frame cache).
"""

from __future__ import annotations

import gc
import tracemalloc
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from numpy.typing import NDArray

MIB = 1024 * 1024

SKILL_TEXT = """# Research

## Instructions
Read the source material before writing.

## Tools
- stock_search
- transcript

## Success Criteria
- Facts checked against two sources
"""


class _FakeCompositor:
    """Minimal compositor stand-in: the previewer only reads ``tl.duration_f`` and ``frame``."""

    def __init__(self, duration_f: int) -> None:
        self.tl = SimpleNamespace(duration_f=duration_f)

    def frame(self, f: int) -> NDArray[np.uint8]:
        return np.full((4, 4, 3), f % 256, np.uint8)


def test_media_audio_sfx_and_effects_do_not_grow_memory() -> None:
    from vicp.core.media.audio import Fade, Gain, Peak, Sfx, click, ding, fade, gain, kick, normalize, pop, whoosh

    whoosh(Sfx(duration_s=0.05, seed=3))  # warm-up: filters and synthesis

    tracemalloc.start()
    for index in range(500):
        params = Sfx(duration_s=0.02 + (index % 5) / 100, seed=index % 11)
        blips = (whoosh(params), pop(params), click(params), kick(params), ding(params))
        shaped = fade(gain(blips[0], Gain(db=-3.0 + index % 6)), Fade(in_s=0.005, out_s=0.005))
        loud = normalize(shaped, Peak(peak_db=-1.0 - index % 3))
        assert all(blip.ndim == 2 and blip.shape[1] == 2 for blip in blips)
        assert loud.ndim == 2 and loud.shape[1] == 2
    _, peak = tracemalloc.get_traced_memory()
    del blips, shaped, loud
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 20 * MIB
    assert current < 5 * MIB


def test_qa_integration_run_checks_does_not_grow_memory() -> None:
    from vicp.core.qa_integration import QACheck, check_python_version, run_checks, to_dict

    warm = run_checks([QACheck("warm", True, "warm-up"), QACheck("bad", False, "boom", "error")])
    assert warm.passed is False and warm.errors == ["boom"]

    # Nothing at module level may keep a report alive once the caller drops it.
    probe = run_checks([QACheck("probe", True, "probe")])
    report_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(2000):
        checks = [
            QACheck("ok", True, f"ok {index}"),
            QACheck("warn", index % 2 == 0, f"warn {index}", "warning"),
            QACheck("err", index % 3 != 0, f"error {index}", "error"),
        ]
        report = run_checks(checks)
        payload = to_dict(report)
        assert payload["passed"] == (index % 3 != 0)
        assert len(payload["checks"]) == 3
        assert len(payload["warnings"]) == index % 2
        assert check_python_version(3, 10).passed
    _, peak = tracemalloc.get_traced_memory()
    del report, payload, checks
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert report_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_audio_analysis_loudness_and_sampling_do_not_grow_memory() -> None:
    from vicp.core.audio_analysis import per_scene_loudness, short_term_lufs, tracks_at_time

    rate = 800
    warm = np.sin(np.linspace(0, 2 * np.pi, 2 * rate)).astype(np.float32)
    assert short_term_lufs(warm, rate, window_s=1.0)  # warm-up: K-weighting and LUFS

    tracemalloc.start()
    for index in range(500):
        wave = np.sin(np.linspace(0, (index % 7 + 1) * np.pi, rate + index % 64)).astype(np.float32)
        values = short_term_lufs(wave, rate, window_s=1.0)
        scenes = per_scene_loudness(wave, rate, [(0.0, 0.5), (0.5, 2.0)])
        tracks = tracks_at_time([wave, wave.reshape(-1, 1)], (index % 17) / 10, rate)
        assert len(values) >= 1 and all(value <= 0.0 for value in values)
        assert len(scenes) == 2 and all(entry["lufs"] <= 0.0 for entry in scenes)
        assert len(tracks) == 2
    _, peak = tracemalloc.get_traced_memory()
    del wave, values, scenes, tracks
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_stage_skills_load_skills_does_not_grow_memory(tmp_path: Path) -> None:
    from vicp.core.stage_skills import load_skills

    (tmp_path / "research.md").write_text(SKILL_TEXT, encoding="utf-8")
    (tmp_path / "voice.md").write_text(SKILL_TEXT.replace("Research", "Voice"), encoding="utf-8")
    assert [skill.stage for skill in load_skills(str(tmp_path))] == ["research", "voice"]  # warm-up
    assert load_skills(str(tmp_path / "missing")) == []

    tracemalloc.start()
    for _ in range(500):
        skills = load_skills(str(tmp_path))
        assert [skill.stage for skill in skills] == ["research", "voice"]
        assert skills[0].tools == ["stock_search", "transcript"]
    _, peak = tracemalloc.get_traced_memory()
    del skills
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_storyboard_gate_approval_roundtrip_does_not_grow_memory() -> None:
    from vicp.core.storyboard_gate import GateStatus, StoryboardGate, approve, check_approval, reject

    assert not check_approval(StoryboardGate("warm-up"))

    # Nothing at module level may keep a gate alive once the caller drops it.
    probe = StoryboardGate("probe")
    gate_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(2000):
        gate = StoryboardGate(f"scene-{index % 5}", takes=[f"take-{index}"], prompts=[f"prompt {index}"])
        assert not check_approval(gate)
        approved = approve(gate, by=f"user-{index % 3}")
        assert check_approval(approved) and approved.approved_by == f"user-{index % 3}"
        rejected = reject(approved, reason=f"reason {index}")
        assert rejected.status is GateStatus.REJECTED
        assert rejected.rejected_reason == f"reason {index}"
        assert not check_approval(rejected)
    _, peak = tracemalloc.get_traced_memory()
    del gate, approved, rejected
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert gate_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_avatar_bundle_and_duration_do_not_grow_memory() -> None:
    from vicp.core.avatar import Avatar, AvatarScene, LipSyncPlan, build_avatar_bundle, estimate_duration_s

    avatar = Avatar(id="avatar-0", provider="heygen", voice_id="voice-0")
    plan = LipSyncPlan(avatar_id="avatar-0", audio_asset="voice.wav", start_f=0, end_f=30)
    assert build_avatar_bundle([AvatarScene(avatar=avatar, lip_sync=plan)])["ok"] is True  # warm-up

    tracemalloc.start()
    for index in range(2000):
        speaker = Avatar(id=f"avatar-{index % 4}", provider=("heygen", "kling")[index % 2])
        lip = LipSyncPlan(
            avatar_id=speaker.id,
            audio_asset=f"audio-{index}.wav",
            start_f=index % 10,
            end_f=index % 10 + 1 + index % 40,
        )
        bundle = build_avatar_bundle([AvatarScene(avatar=speaker, lip_sync=lip, background=f"bg-{index % 3}")])
        duration = estimate_duration_s(lip)
        assert bundle["ok"] is True and bundle["errors"] == []
        assert duration > 0.0
    _, peak = tracemalloc.get_traced_memory()
    del bundle, speaker, lip
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_paste_video_plan_does_not_grow_memory() -> None:
    from vicp.core.paste_video import estimate_cost, plan_from_reference

    reference = {"style_tags": ["fast-cut", "dialogue-heavy"], "pacing": "fast", "look": "neon"}
    assert plan_from_reference(reference, "memory", 30.0).keeps  # warm-up

    # Nothing at module level may keep a plan alive once the caller drops it.
    probe = plan_from_reference(reference, "probe", 30.0)
    plan_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(2000):
        analysis = {
            "style_tags": [f"tag-{step}" for step in range(index % 4)],
            "pacing": index % 2 == 0,
            "look": f"look-{index % 3}",
        }
        built = plan_from_reference(analysis, f"topic {index % 5}", 15.0 + index % 45)
        cost = estimate_cost(built, 0.01 * (1 + index % 4))
        assert built.keeps and built.changes
        assert cost > 0.0
    _, peak = tracemalloc.get_traced_memory()
    del built, cost, analysis
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert plan_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_previewer_seek_loop_does_not_grow_memory() -> None:
    from typing import cast

    from vicp.core.media.compositor import Compositor
    from vicp.core.previewer import Previewer, PreviewOptions

    compositor = cast(Compositor, _FakeCompositor(200))
    previewer = Previewer(compositor, PreviewOptions(cache_frames=8, prefetch=2))
    assert previewer.seek(0) is not None  # warm-up

    moved = None
    tracemalloc.start()
    for index in range(500):
        frame = previewer.seek(index % 200)
        assert frame is not None
        if index % 50 == 0:
            moved = previewer.next() if index % 100 == 0 else previewer.prev()
            assert moved is not None
    _, peak = tracemalloc.get_traced_memory()
    del frame, moved
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert len(previewer._cache) <= 8
    assert peak < 10 * MIB
    assert current < 5 * MIB
