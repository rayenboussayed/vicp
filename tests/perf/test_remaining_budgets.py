"""Performance budgets for modules not yet covered by perf tests.

Budgets are generous upper bounds, not targets: each one leaves a wide margin over what the code
costs on a modest CPU-only machine, so it only fails when a change makes the work pathologically
slower (an accidental O(n^2) loop, a per-call re-parse, a regex compiled inside the loop). Every
measurement is the best of a few runs, so a noisy neighbour on a shared box cannot fail the suite.

Coverage check before writing: ``caption_edit`` had perf tests for ``split``/``merge`` only (SRT
I/O was untested), ``shot_list`` only through its HTTP endpoint, ``profile_list``/``env_keys`` only
through their endpoints, and ``shot_validator``, ``transition_planner``, ``script_check`` and
``palette_match`` had no perf coverage at all. Every API below is present in this codebase, so
nothing was dropped: ``caption_edit.to_srt``/``from_srt``, ``shot_list.parse_shot_list``/
``to_markdown``, ``shot_validator.validate_shot_list``, ``transition_planner.plan_transitions``,
``script_check.check_script``, ``palette_match.distance``, ``env_keys.parse_env``/``dump_env`` and
``profile_list.get_profile``.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import pytest


def best_of(n: int, fn: Callable[[], Any]) -> float:
    """Return the fastest of ``n`` runs of ``fn``, in seconds (same helper as tests/perf/test_budgets.py)."""
    times: list[float] = []
    for _ in range(n):
        began = time.perf_counter()
        fn()
        times.append(time.perf_counter() - began)
    return min(times)


@pytest.mark.perf
def test_caption_edit_srt_roundtrip_100_cues_1000_calls_budget() -> None:
    from vicp.core.caption_edit import from_srt, to_srt
    from vicp.core.subtitle_sync import Cue

    cues = [Cue(2.0 * index, 2.0 * index + 1.5, f"line {index} spoken here") for index in range(100)]

    def work() -> None:
        for _ in range(1000):
            parsed = from_srt(to_srt(cues))
            assert len(parsed) == 100
            assert parsed[0].start_s == 0.0 and parsed[-1].end_s == 199.5

    assert best_of(3, work) < 1.0


SHOT_LIST_TEXT = "\n".join(
    f"{index + 1}. shot number {index} of the scene (dur: {index % 5 + 1}.5s) [camera-{index % 3}]"
    for index in range(20)
)


@pytest.mark.perf
def test_shot_list_parse_and_markdown_1000_calls_budget() -> None:
    from vicp.core.shot_list import parse_shot_list, to_markdown

    def work() -> None:
        for _ in range(1000):
            shots = parse_shot_list(SHOT_LIST_TEXT)
            assert len(shots) == 20
            assert shots[0].index == 1 and shots[0].duration_s == 1.5 and shots[0].camera == "camera-0"
            assert len(parse_shot_list(to_markdown(shots))) == 20

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_shot_validator_validate_shot_list_20_shots_1000_calls_budget() -> None:
    from vicp.core.shot_validator import validate_shot_list

    shots: list[dict[str, Any]] = [
        {"description": f"shot {index}", "shot_type": "medium", "duration_s": 2.5, "start": index, "end": index + 2}
        for index in range(20)
    ]

    def work() -> None:
        for _ in range(1000):
            report = validate_shot_list(shots)
            assert report["ok"] is True and report["count"] == 20 and report["errors"] == []

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_transition_planner_plan_transitions_10_shots_1000_calls_budget() -> None:
    from vicp.core.transition_planner import plan_transitions, validate_choices

    shots: list[dict[str, Any]] = [
        {"description": f"shot {index}", "tags": ["a"] if index % 2 == 0 else ["b"]} for index in range(10)
    ]

    def work() -> None:
        for _ in range(1000):
            choices = plan_transitions(shots)
            assert len(choices) == 9
            assert choices[0].transition == "whip_pan"
            assert validate_choices(choices) == []

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_script_check_check_script_20_lines_1000_calls_budget() -> None:
    from vicp.core.script_check import check_script

    lines = ["Why do engines never sleep?"]
    lines += [f"line {index} explains one more detail about the machine." for index in range(19)]
    lines.append("Subscribe for more.")

    def work() -> None:
        for _ in range(1000):
            report = check_script(lines)
            assert report.has_hook is True
            assert report.word_count > 0 and report.reading_time_s > 0.0
            assert "missing CTA keywords" not in report.issues

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_palette_match_distance_5_colors_5000_calls_budget() -> None:
    from vicp.core.palette_match import distance

    a = [(10, 20, 30), (200, 100, 50), (0, 255, 128), (90, 90, 90), (255, 255, 255)]
    b = [(12, 22, 32), (198, 102, 48), (2, 250, 130), (88, 92, 94), (250, 250, 250)]

    def work() -> None:
        for _ in range(5000):
            value = distance(a, b)
            assert 0.0 <= value < 100.0

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_env_keys_parse_and_dump_2000_calls_budget() -> None:
    from vicp.core.env_keys import dump_env, parse_env

    env = {
        "VICP_TOKEN": "secret-token-value",
        "VICP_BIND": "127.0.0.1",
        "VICP_PORT": "4000",
        "VICP_GRAPHICS_BACKEND": "pillow",
        "VICP_LOG_LEVEL": "info",
    }
    text = "# vicp settings\n" + dump_env(env) + "QUOTED='a b'\n"

    def work() -> None:
        for _ in range(2000):
            parsed = parse_env(text)
            assert parsed["VICP_PORT"] == "4000" and parsed["QUOTED"] == "a b"
            assert parse_env(dump_env(env)) == env

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_profile_list_get_profile_5000_calls_budget() -> None:
    from vicp.core.profile_list import get_profile

    names = ["youtube_1080p", "youtube_shorts", "instagram_reels", "tiktok", "linkedin"]

    def work() -> None:
        for index in range(5000):
            profile = get_profile(names[index % len(names)])
            assert profile is not None and profile.width > 0 and profile.height > 0
        assert get_profile("does-not-exist") is None

    assert best_of(3, work) < 1.0
