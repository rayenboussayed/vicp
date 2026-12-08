"""Memory smoke tests for more core modules: bounded state, no retained payloads.

Same style as ``test_memory_core_extra.py`` and ``test_phase3_memory.py``: a warm-up
call so module imports and shared caches are not counted as growth, then
``tracemalloc`` over a repeated loop, plus a weakref where retention is the risk.
Bounds are deliberately generous (whole mebibytes, never absolute allocation
counts) - these tests catch leaks and unbounded growth, they do not measure
exact allocations.

Modules already exercised by the other memory files are skipped on purpose:
``qc.slideshow_risk_score`` lives in ``test_memory_modules.py``, and
``render_queue`` is the module the "scissors" queue name refers to
(``vicp/core/render_queue.py``).
"""

from __future__ import annotations

import gc
import tracemalloc
import weakref

MIB = 1024 * 1024


def _srt_stamp(total_s: float) -> str:
    hours = int(total_s // 3600)
    minutes = int((total_s % 3600) // 60)
    seconds = int(total_s % 60)
    millis = round((total_s - int(total_s)) * 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def test_transcript_parse_and_format_does_not_grow_memory() -> None:
    from vicp.core.transcript import parse_transcript, to_srt, to_words

    srt = "\n\n".join(
        f"{i + 1}\n{_srt_stamp(i * 2.0)} --> {_srt_stamp(i * 2.0 + 1.5)}\nline {i} says a handful of words here"
        for i in range(100)
    )
    cues = parse_transcript(srt)
    assert len(cues) == 100
    to_srt(cues)  # warm-up: regex cache and formatting helpers

    tracemalloc.start()
    for _ in range(2000):
        parsed = parse_transcript(srt)
        to_srt(parsed)
        to_words(parsed)
    _, peak = tracemalloc.get_traced_memory()
    del parsed
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 5 * MIB
    assert current < 5 * MIB


def test_video_tags_scene_builds_do_not_grow_memory() -> None:
    from vicp.core.video_tags import build_scene, tags_from_frame, to_dict

    pixels = [(i % 256, (i * 3) % 256, (i * 7) % 256) for i in range(256)]
    frames = []
    prev = None
    for i in range(100):
        prev = tags_from_frame(pixels[i:] + pixels[:i], i / 30.0, prev)
        frames.append(prev)
    to_dict(build_scene(0.0, 100 / 30.0, frames))  # warm-up

    tracemalloc.start()
    for _ in range(2000):
        built = build_scene(0.0, 100 / 30.0, frames)
        to_dict(built)
    _, peak = tracemalloc.get_traced_memory()
    del built
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 10 * MIB


def test_scoring_does_not_grow_memory() -> None:
    from vicp.core.scoring import ScoreWeights, explain, rank_providers, score_provider

    dims = {
        "task_fit": 0.9,
        "output_quality": 0.8,
        "control": 0.7,
        "reliability": 0.6,
        "cost_efficiency": 0.5,
        "latency": 0.4,
        "continuity": 0.3,
    }
    weights = ScoreWeights()
    score_provider("provider", dims, weights)  # warm-up

    tracemalloc.start()
    for i in range(2000):
        score = score_provider(f"provider-{i % 7}", dims, weights)
        explain(score)
        rank_providers([score])
    _, peak = tracemalloc.get_traced_memory()
    del score
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 5 * MIB
    assert current < 5 * MIB


def test_selectors_do_not_grow_memory() -> None:
    from vicp.core.selectors import find_fallback, select

    available = ["veo", "kling", "sora"]
    select("video", available)  # warm-up

    tracemalloc.start()
    for _ in range(2000):
        select("video", available, user_pref="kling")
        find_fallback("video", "veo", available)
    _, peak = tracemalloc.get_traced_memory()
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 5 * MIB
    assert current < 5 * MIB


def test_budget_modes_do_not_grow_memory() -> None:
    from vicp.core.budget_modes import decide, is_over_budget, mode_from_str

    mode = mode_from_str("cap")
    decide(mode, 5.0, 10.0, 1.0)  # warm-up

    tracemalloc.start()
    for i in range(2000):
        decision = decide(mode, i % 10, 10.0, 0.5)
        is_over_budget(i % 20, 10.0)
    _, peak = tracemalloc.get_traced_memory()
    del decision
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 5 * MIB
    assert current < 5 * MIB


def test_delivery_promise_classify_does_not_grow_memory() -> None:
    from vicp.core.delivery_promise import classify_promise, validate_promise

    promise = classify_promise(has_source_media=True, has_avatar=True)
    validate_promise(promise, motion_ratio=0.9, has_source=True, has_avatar=True)  # warm-up

    tracemalloc.start()
    for i in range(2000):
        classified = classify_promise(
            has_source_media=bool(i % 2),
            data_heavy=i % 3 == 0,
            teacher_led=i % 5 == 0,
        )
        validate_promise(classified, motion_ratio=0.8, has_source=True)
    _, peak = tracemalloc.get_traced_memory()
    del classified
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 5 * MIB
    assert current < 5 * MIB


def test_color_match_stats_do_not_grow_memory() -> None:
    from vicp.core.color_match import ffmpeg_colorbalance, match_gains, stats_from_pixels, summarize

    pixels = [((i * 37) % 256, (i * 91) % 256, (i * 13) % 256) for i in range(10_000)]
    ref = stats_from_pixels(pixels[::-1])
    match_gains(stats_from_pixels(pixels), ref)  # warm-up

    tracemalloc.start()
    for _ in range(1000):
        gains = match_gains(stats_from_pixels(pixels), ref)
        ffmpeg_colorbalance(gains)
        summarize(gains)
    _, peak = tracemalloc.get_traced_memory()
    del gains
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 10 * MIB


def test_render_queue_planning_does_not_grow_memory() -> None:
    from vicp.core.render_queue import plan_queue

    jobs = [
        {
            "id": f"job-{i}",
            "timeline_path": f"/tmp/timeline-{i}.json",
            "output_path": f"/tmp/output-{i}.mp4",
            "start_f": i,
            "end_f": i + 100,
            "profile": "youtube_1080p",
        }
        for i in range(20)
    ]
    plan_queue(jobs).summary()  # warm-up

    tracemalloc.start()
    for _ in range(2000):
        planned = plan_queue(jobs)
        planned.summary()
    _, peak = tracemalloc.get_traced_memory()
    del planned
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 10 * MIB


def test_render_queue_instances_are_collectable() -> None:
    from vicp.core.render_queue import plan_queue

    jobs = [{"id": f"job-{i}"} for i in range(20)]
    refs = []
    for _ in range(500):
        queue = plan_queue(jobs)
        refs.append(weakref.ref(queue))
    del queue
    gc.collect()

    # No module-level cache may hold on to a planned queue.
    assert [ref for ref in refs if ref() is not None] == []


def test_loudness_profiles_do_not_grow_memory() -> None:
    from vicp.core.loudness import get_profile, list_profiles, loudnorm_filter, validate_profile

    profile = get_profile("youtube")
    assert profile is not None
    loudnorm_filter(profile)  # warm-up

    tracemalloc.start()
    for _ in range(2000):
        found = get_profile("youtube")
        assert found is not None
        loudnorm_filter(found)
        validate_profile(found)
        list_profiles()
    _, peak = tracemalloc.get_traced_memory()
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 5 * MIB
    assert current < 5 * MIB
