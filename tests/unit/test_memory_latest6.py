"""Memory/leak tests for further modules no other ``test_memory*.py`` covers.

Same style as ``test_memory_latest5.py``: a warm-up call so module imports and
shared caches are not counted as growth, then ``tracemalloc`` over a repeated
loop, plus a weakref where retention is the risk. Bounds are deliberately
generous (whole mebibytes, never absolute allocation counts) - these tests
catch leaks and unbounded growth, they do not measure exact allocations.

Every API was grepped across all ``test_memory*.py`` (and the older
``test_phase3_memory.py`` / ``test_server_memory.py``) first. Of the suggested
APIs, ``publish_log`` (``test_phase3_memory.py``), ``svg_scene.static_hash``
(``test_memory_latest4.py``), ``editor_commands.validate_registry``
(``test_memory_extra_modules.py``) and ``backlot_board.update_stage``
(``test_memory_final.py``) are already covered by another memory test, so they
are left out. ``media_profiles`` has no module-level ``ffmpeg_output_args``;
it is a :class:`MediaProfile` method, so that method is exercised instead.
What remains here is uncovered: ``film_html`` CSS parsing,
``subtitle_sync`` phrase/lookup helpers beyond ``check_sync``/``parse_vtt``,
``checkpoint`` reads (``superseded``/``can_complete``), the media-profile
ffmpeg args, and the fully uncovered ``contract_tests``, ``style_playbooks``,
``agent_skills``, ``runtime_lock`` and ``video_analysis_brief``.
"""

from __future__ import annotations

import gc
import tracemalloc
import weakref
from pathlib import Path

MIB = 1024 * 1024


def test_film_html_css_parsing_does_not_grow_memory() -> None:
    from vicp.core.film_html import parse_css_rules

    css = ".clip { left: 10%; opacity: 0.5; } #hero, video { width: 640px; transform: translateX(10px); }"
    assert len(parse_css_rules(css)) == 3  # warm-up

    tracemalloc.start()
    for index in range(2000):
        rules = parse_css_rules(
            f".clip-{index} {{ left: {index % 100}px; opacity: 0.{index % 10}; }}\n"
            f"#hero, .a.b {{ width: {100 + index % 500}px;"
            f" transform: translateX({index % 40}px) scale({1 + index % 3}); }}\n"
            "div > span { left: 1px; } @media screen { .x { top: 1px; } }"
        )
        assert len(rules) == 3
        assert rules[0].selector == f".clip-{index}" and rules[0].specificity == (0, 1, 0)
        assert rules[1].specificity == (1, 0, 0) and rules[2].specificity == (0, 2, 0)
        assert rules[1].properties["width"].endswith("px")
        assert all(rule.properties for rule in rules)
    _, peak = tracemalloc.get_traced_memory()
    del rules
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_subtitle_sync_phrase_lookup_does_not_grow_memory() -> None:
    from vicp.core.subtitle_sync import Cue, cue_at, cues_in, subtitle_phrase, to_vtt

    cues = [Cue(0.0, 1.0, "warm up"), Cue(0.8, 2.0, "now")]
    assert subtitle_phrase(cues, 0.5) == "warm up now"  # warm-up

    probe = Cue(0.0, 1.0, "probe")
    cue_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(5000):
        start = index * 0.5
        batch = [
            Cue(start + step * 0.1, start + step * 0.1 + 0.6 + step * 0.05, f"word {step}") for step in range(index % 7)
        ]
        phrase = subtitle_phrase(batch, start, 1.5)
        first = cue_at(batch, start)
        overlapping = cues_in(batch, start, start + 2.0)
        vtt = to_vtt(batch)
        assert phrase == " ".join(f"word {step}" for step in range(index % 7))
        assert (first is None) == (not batch)
        assert len(overlapping) == len(batch)
        assert vtt.startswith("WEBVTT")
    _, peak = tracemalloc.get_traced_memory()
    del batch, phrase, first, overlapping, vtt
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert cue_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_checkpoint_reads_do_not_grow_memory(tmp_path: Path) -> None:
    from vicp.core.checkpoint import Checkpoint, CheckpointPolicy, CheckpointStore, can_complete

    store = CheckpointStore(tmp_path / "checkpoints.json")
    store.advance("script", CheckpointPolicy.GUIDED, creative=True, data={"take": 0})  # warm-up writes
    store.advance("script", CheckpointPolicy.GUIDED, creative=True, data={"take": 1})
    assert len(store.superseded("script")) == 1

    probe = Checkpoint(stage="probe", approved=True)
    checkpoint_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(2000):
        superseded = store.superseded("script")
        current_cp = store.load("script")
        listed = store.list()
        gated = Checkpoint(stage=f"stage-{index}", approved=bool(index % 2))
        assert len(superseded) == 1 and superseded[0].data == {"take": 0}
        assert current_cp is not None and current_cp.stage == "script" and current_cp.data == {"take": 1}
        assert any(cp.stage == "script" for cp in listed)
        assert can_complete(gated, human_gate=True) is bool(index % 2)
        assert can_complete(gated, human_gate=False) is True
    _, peak = tracemalloc.get_traced_memory()
    del superseded, current_cp, listed, gated
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert checkpoint_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_media_profile_ffmpeg_args_do_not_grow_memory() -> None:
    from vicp.core.media_profiles import MediaProfile, get_profile, list_profiles

    names = list_profiles()
    profile = get_profile(names[0])
    assert profile is not None and "-crf" in profile.ffmpeg_output_args()  # warm-up

    probe = MediaProfile("probe", 16, 16, 1, "libx264", "aac", 23, "yuv420p")
    profile_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(5000):
        current_profile = get_profile(names[index % len(names)])
        assert current_profile is not None
        args = current_profile.ffmpeg_output_args()
        custom = MediaProfile(f"custom-{index}", 320, 240, 24, "libx264", "aac", 20 + index % 10, "yuv420p")
        assert args[0] == "-c:v" and "-pix_fmt" in args and args[-1] == current_profile.audio_codec
        assert custom.ffmpeg_output_args()[1] == "libx264"
    _, peak = tracemalloc.get_traced_memory()
    del current_profile, args, custom, profile
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert profile_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_contract_test_checks_do_not_grow_memory() -> None:
    from vicp.core.contract_tests import ContractResult, check_tool_contract, run_contracts

    schema = {"type": "object"}
    assert check_tool_contract(name="tool", has_execute=True, input_schema=schema, output_schema=schema).ok  # warm-up

    probe = ContractResult(ok=True)
    result_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tools = [
        {
            "name": f"tool-{index}",
            "has_execute": index % 3 != 0,
            "input_schema": schema if index % 2 else None,
            "output_schema": schema,
            "dependencies_ok": index % 5 != 0,
        }
        for index in range(8)
    ]

    tracemalloc.start()
    for index in range(5000):
        result = check_tool_contract(name=f"tool-{index}", has_execute=True, input_schema=schema, output_schema=schema)
        results = run_contracts(tools)
        assert (
            result.ok
            and result.failures == []
            and result.checks
            == [
                "name",
                "execute",
                "input_schema",
                "output_schema",
                "dependencies",
            ]
        )
        assert len(results) == len(tools)
        assert results[0].ok is False
        assert results[1].ok is True
        assert run_contracts([]) == []
    _, peak = tracemalloc.get_traced_memory()
    del result, results
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert result_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_style_playbook_loading_does_not_grow_memory(tmp_path: Path) -> None:
    from vicp.core.style_playbooks import StylePlaybook, list_playbooks, load_playbook

    (tmp_path / "bold.yaml").write_text(
        "name: bold\ntypography: {scale: 1.2}\ncolors: {ink: '#111'}\n", encoding="utf-8"
    )
    (tmp_path / "calm.yml").write_text("typography: {scale: 0.9}\n", encoding="utf-8")
    assert load_playbook(tmp_path / "bold.yaml").name == "bold"  # warm-up

    probe = StylePlaybook(name="probe")
    playbook_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for _ in range(2000):
        names = list_playbooks(tmp_path)
        loaded = load_playbook(tmp_path / "bold.yaml")
        missing = load_playbook(tmp_path / "missing.yaml")
        assert names == ["bold", "calm"]
        assert loaded.typography["scale"] == 1.2 and loaded.colors["ink"] == "#111"
        assert missing.name == "missing" and missing.typography == {}
    _, peak = tracemalloc.get_traced_memory()
    del names, loaded, missing
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert playbook_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_agent_skill_registry_queries_do_not_grow_memory() -> None:
    from vicp.core.agent_skills import (
        AgentSkill,
        list_all,
        register_skill,
        skills_for_capability,
        skills_for_provider,
        to_dict,
    )

    provider = "memory-test-provider"
    register_skill("video_gen", provider, "warm up", "/skills/warm.md")  # warm-up
    assert len(skills_for_provider(provider)) == 1

    probe = AgentSkill("probe", provider, "probe", "/skills/probe.md")
    skill_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(5000):
        skill = register_skill("video_gen", provider, f"gen {index}", f"/skills/{index}.md")
        provider_skills = skills_for_provider(provider)
        capability = skills_for_capability("video_gen", provider)
        everything = list_all()
        data = to_dict(skill)
        assert len(provider_skills) == 1  # the same (provider, name) key is replaced every time
        assert capability == provider_skills
        assert provider_skills[0] in everything
        assert data["name"] == "video_gen" and data["path"] == f"/skills/{index}.md"
        assert skills_for_capability("unserved-capability", provider) == []
    _, peak = tracemalloc.get_traced_memory()
    del skill, provider_skills, capability, everything, data
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert skill_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_runtime_lock_store_roundtrip_does_not_grow_memory(tmp_path: Path) -> None:
    from vicp.core.runtime_lock import RuntimeLock, RuntimeLockStore

    store = RuntimeLockStore(tmp_path / "runtime.json")
    store.lock("local", by="warm")  # warm-up

    probe = RuntimeLock(runtime="probe", locked_at=0.0, locked_by="test")
    lock_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(2000):
        locked = store.lock(("local", "cloud")[index % 2], by=f"user-{index % 3}")
        current_lock = store.get()
        allowed_same, _ = store.swap_attempted(locked.runtime)
        allowed_other, reason = store.swap_attempted("other-runtime")
        assert current_lock == locked
        assert store.is_locked()
        assert allowed_same is True
        assert allowed_other is False and "cannot swap" in reason
        if index % 4 == 3:
            store.unlock()
            assert store.get() is None
            assert store.swap_attempted("anything") == (True, "no runtime locked; swap allowed")
    _, peak = tracemalloc.get_traced_memory()
    del locked, current_lock, allowed_same, allowed_other, reason
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert lock_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_video_analysis_brief_does_not_grow_memory() -> None:
    from vicp.core.video_analysis_brief import VideoAnalysisBrief, enrich_brief

    brief = enrich_brief("missing.mp4", transcript_cues=[(0.0, 1.5, "hello world")], scenes=[(0.0, 2.0)])
    assert brief["probed"] is False  # warm-up

    probe = VideoAnalysisBrief(path="probe.mp4")
    brief_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(2000):
        cues = [(step * 1.0, step * 1.0 + 0.8, f"word {step}") for step in range(index % 6)]
        scenes = [(step * 2.0, step * 2.0 + 1.5) for step in range(index % 4)]
        data = enrich_brief(
            f"missing-{index}.mp4", transcript_cues=cues, scenes=scenes, style_tags=["tutorial", " fast ", "tutorial"]
        )
        assert data["probed"] is False
        assert data["word_count"] == 2 * (index % 6)
        assert data["pacing"]["scene_count"] == index % 4
        assert data["style_tags"] == ["tutorial", "fast"]
        assert data["keyframes"] == [] and data["summary"].endswith(".")
    _, peak = tracemalloc.get_traced_memory()
    del cues, scenes, data, brief
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert brief_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB
