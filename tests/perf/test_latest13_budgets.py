"""Performance budgets for the newest modules, thirteenth round.

Budgets are generous upper bounds, not targets: each one leaves a wide margin over what the code
costs on a modest CPU-only machine, so it only fails when a change makes the work pathologically
slower (an accidental O(n^2) loop, a per-call re-parse, a regex compiled inside the loop, a
whole-file read per call). Every measurement is the best of a few runs, so a noisy neighbour on a
shared box cannot fail the suite.

Coverage check before writing (grep over ``tests/perf`` for each name): seven of the eight
requested APIs exist; ``path_utils`` is nowhere in the repository, so the brief's fallback
``log.redact_url`` is budgeted instead. Already budgeted and pinned again here as requested:
``checkpoint.CheckpointStore.advance`` in ``test_batch_budgets.py``/``test_newest_budgets.py``,
``job_events.JobEventLog.append``/``read`` in ``test_latest10_budgets.py``/``test_latest12_budgets.py``,
``film_html.parse_css_rules`` in ``test_latest5_budgets.py``/``test_latest6_budgets.py``,
``rig_player.RigPlayer.frame`` in ``test_latest9_budgets.py``/``test_latest10_budgets.py`` and
``stock_sources.sources_for`` in ``test_more_core_budgets.py``. Budgeted for the first time:
``checkpoint.CheckpointStore.superseded``, ``log.redact_url``, the Backlot decisions rail
(``server.web.backlot.decisions_endpoint`` over ``decision_log.DecisionLog``) and
``media.captions.to_ass``.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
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
def test_checkpoint_advance_and_superseded_500_calls_budget(tmp_path: Path) -> None:
    from vicp.core.checkpoint import CheckpointPolicy, CheckpointStore

    store = CheckpointStore(tmp_path / "checkpoints.json")

    def work() -> None:
        # A clean store keeps every run identical (and the archive at exactly 500 entries).
        store.clear()
        for take in range(500):
            store.advance("script", CheckpointPolicy.GUIDED, creative=False, data={"take": take})
        archived = store.superseded("script")
        # The first advance had no previous checkpoint to archive, so the 500th take is still current.
        assert len(archived) == 499
        assert [cp.data["take"] for cp in archived] == list(range(499))
        current = store.load("script")
        assert current is not None and current.data == {"take": 499}

    assert best_of(3, work) < 2.0


@pytest.mark.perf
def test_job_events_append_and_read_2000_events_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    from vicp.core.job_events import JobEventLog, event

    # fsync is the OS durability cost of the appends, not the code path under test.
    monkeypatch.setattr(os, "fsync", lambda fd: None)
    log = JobEventLog(tmp_path / "events" / "job.jsonl")
    items = [
        event("job-1", "progress", progress=(index % 100) / 100.0, message=f"step {index}", at=float(index))
        for index in range(2000)
    ]

    def work() -> None:
        log.clear()
        for item in items:
            log.append(item)
        batch = log.read(limit=2500)
        assert len(batch) == 2000
        assert batch[0].message == "step 0" and batch[-1].message == "step 1999"

    assert best_of(3, work) < 2.0


@pytest.mark.perf
def test_log_redact_url_5000_calls_budget() -> None:
    from vicp.core.log import redact_url

    urls = [
        "https://example.com/watch?v=abcd1234&token=secret-token-value",
        "https://api.example.com/jobs/42?key=k-123&sig=abcdef&page=2",
        "https://cdn.example.com/clip.mp4?auth=bearer-xyz&quality=high&note=" + "x" * 60,
        "https://example.com/plain/path",
        "http://user:pass@example.com/x?password=hunter2&pass=p2&secret=s3",
    ]

    def work() -> None:
        for index in range(5000):
            redacted = redact_url(urls[index % len(urls)])
            assert "secret-token-value" not in redacted or index % len(urls) != 0

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_backlot_decisions_read_5000_calls_budget(tmp_path: Path) -> None:
    from vicp.server.web.backlot import decisions_endpoint

    root = tmp_path / "project"
    root.mkdir()
    decisions = [
        {
            "stage": f"stage-{index % 5}",
            "choice": f"choice-{index}",
            "alternatives": [f"alt-{index}-a", f"alt-{index}-b"],
            "confidence": 0.5 + (index % 5) / 10.0,
            "reasoning": f"because of reason {index}",
            "timestamp": 1_700_000_000.0 + index,
        }
        for index in range(20)
    ]
    (root / "decisions.json").write_text(json.dumps(decisions), encoding="utf-8")

    def work() -> None:
        for _ in range(5000):
            items = decisions_endpoint(str(root), limit=10)
            assert len(items) == 10
            assert items[0]["choice"] == "choice-19" and items[-1]["choice"] == "choice-10"

    assert best_of(3, work) < 2.0


@pytest.mark.perf
def test_media_captions_to_ass_1000_calls_budget() -> None:
    from vicp.core.media.captions import to_ass
    from vicp.core.schemas import Word

    words = [Word(w=f"word{index}", start=index * 0.4, end=index * 0.4 + 0.3) for index in range(60)]

    def work() -> None:
        for _ in range(1000):
            ass = to_ass(words, 1080, 1920)
            assert ass.startswith("[Script Info]")
            assert ass.count("Dialogue:") == 60
            assert "{\\c&H33CCFF&}word0" in ass

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_film_html_parse_css_rules_1000_calls_budget() -> None:
    from vicp.core.film_html import parse_css_rules

    css = "\n".join(
        [
            ".clip { left: 10%; top: 20px; width: 640px; height: 360px; opacity: 1; }",
            "#hero { transform: translate(50%, 25%) rotate(45deg) scale(1.5); --clip-length: 120; }",
            "video, .clip.text { display: none; animation: drift 2s ease-in-out; }",
            ".card:hover { left: 0; }",
            "@keyframes drift { from { opacity: 0; } to { opacity: 1; } }",
            "/* a comment */ .late { width: 10px; }",
        ]
    )

    def work() -> None:
        for _ in range(1000):
            rules = parse_css_rules(css)
            # .card:hover (pseudo-class) and @keyframes are skipped, as documented.
            assert len(rules) == 5
            assert rules[0].selector == ".clip"
            assert rules[-1].selector == ".late"

    assert best_of(3, work) < 1.0


@pytest.mark.perf
def test_rig_player_frame_200_calls_budget() -> None:
    from vicp.core.action_timeline import Action, ActionTimeline
    from vicp.core.pose_library import Pose, PoseLibrary
    from vicp.core.rig_plan import RigPart, RigPlan
    from vicp.core.rig_player import RigPlayer

    parts = [
        RigPart(name="root", pivot=(0.5, 0.9)),
        RigPart(name="torso", pivot=(0.5, 0.6), parent="root"),
        RigPart(name="head", pivot=(0.5, 0.35), parent="torso"),
        RigPart(name="arm_l", pivot=(0.35, 0.55), parent="torso"),
        RigPart(name="arm_r", pivot=(0.65, 0.55), parent="torso"),
        RigPart(name="leg_l", pivot=(0.4, 0.95), parent="root"),
        RigPart(name="leg_r", pivot=(0.6, 0.95), parent="root"),
    ]
    poses = PoseLibrary(
        character_id="c1",
        poses=[
            Pose(
                name=f"pose-{index}",
                joints={part.name: (part.pivot[0] + 0.01 * index, part.pivot[1] - 0.01 * index) for part in parts},
            )
            for index in range(5)
        ],
    )
    actions = ActionTimeline(
        character_id="c1",
        actions=[Action(f"pose-{index % 5}", index * 10, index * 10 + 10) for index in range(50)],
        fps=30,
    )
    rig = RigPlan(character_id="c1", parts=parts, views=["front"])
    player = RigPlayer(rig, poses, actions, width=1080, height=1920)

    def work() -> None:
        for call in range(200):
            index = (call * 7) % 500
            frame = player.frame(index)
            assert frame.index == index
            assert frame.poses["head"] == f"pose-{index // 10 % 5}"
            assert len(frame.svg.children) == 7

    assert best_of(3, work) < 2.0


@pytest.mark.perf
def test_stock_sources_sources_for_5000_calls_budget() -> None:
    from vicp.core.stock_sources import StockSource, sources_for

    kinds = ["video", "image", "audio", "bogus"]

    def work() -> None:
        for index in range(5000):
            kind = kinds[index % len(kinds)]
            found = sources_for(kind)
            assert all(isinstance(source, StockSource) and kind in source.media_types for source in found)

    assert best_of(3, work) < 1.0
