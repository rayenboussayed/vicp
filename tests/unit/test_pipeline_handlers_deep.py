"""Deep stage-handler behaviour: real core calls behind the clip-factory and documentary-montage stages.

Each test builds a ``Checkpoint`` the way the pipeline runner carries data between
stages and asserts the produced data, plus the robustness contract: a handler
never raises, even on an empty checkpoint.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from vicp.core.pipelines.checkpoint import Checkpoint
from vicp.core.pipelines.handlers import (
    CLIP_FACTORY_HANDLERS,
    DOCUMENTARY_MONTAGE_HANDLERS,
    clip_caption_handler,
    clip_compose_handler,
    clip_cut_handler,
    clip_ingest_handler,
    clip_rank_handler,
    documentary_montage_compose_handler,
    documentary_montage_corpus_handler,
    documentary_montage_grade_handler,
    documentary_montage_search_handler,
    documentary_montage_select_handler,
)
from vicp.core.pipelines.manifest import load_manifest
from vicp.core.pipelines.runner import StageResult

Handler = Callable[[Checkpoint], StageResult]

ROOT = Path(__file__).resolve().parents[2]

# handler -> the data key its stage must leave on the checkpoint
HANDLERS_WITH_KEYS: list[tuple[Handler, str]] = [
    (clip_ingest_handler, "ingest"),
    (clip_rank_handler, "rank"),
    (clip_cut_handler, "cut"),
    (clip_caption_handler, "caption"),
    (clip_compose_handler, "compose"),
    (documentary_montage_corpus_handler, "corpus"),
    (documentary_montage_search_handler, "search"),
    (documentary_montage_select_handler, "select"),
    (documentary_montage_grade_handler, "grade"),
    (documentary_montage_compose_handler, "compose"),
]


# --- CLIP_FACTORY ---


def test_clip_ingest_defaults_for_missing_source() -> None:
    cp = Checkpoint(stage="ingest", data={"source": "does-not-exist.mp4"})
    res = clip_ingest_handler(cp)
    assert res.ok and res.stage == "ingest"
    assert cp.data["ingest"] == {
        "source": "does-not-exist.mp4",
        "duration_s": 120.0,
        "scenes": 12,
        "cues": 0,
    }


def test_clip_ingest_reads_transcript_cues() -> None:
    srt = "1\n00:00:00,000 --> 00:00:02,000\nhello world\n\n2\n00:00:02,500 --> 00:00:04,000\nbye now\n"
    cp = Checkpoint(stage="ingest", data={"transcript": srt})
    res = clip_ingest_handler(cp)
    assert res.ok
    assert cp.data["ingest"]["cues"] == 2
    assert cp.data["ingest"]["source"] == "source.mp4"


def test_clip_ingest_probes_real_media(media: dict[str, Path]) -> None:
    cp = Checkpoint(stage="ingest", data={"source": str(media["clip"])})
    res = clip_ingest_handler(cp)
    assert res.ok
    ingest = cp.data["ingest"]
    assert ingest["duration_s"] == pytest.approx(1.0, abs=0.3)
    assert ingest["scenes"] >= 1


def test_clip_rank_orders_candidates_by_topic_overlap() -> None:
    cp = Checkpoint(
        stage="rank",
        data={
            "topic": "salt",
            "candidates": [
                {"id": "b", "tags": ["pepper"], "score": 0.5},
                {"id": "a", "tags": ["salt", "mineral"], "score": 0.3},
            ],
        },
    )
    res = clip_rank_handler(cp)
    assert res.ok
    rank = cp.data["rank"]
    assert rank["query"] == "salt"
    assert rank["total"] == 2 and rank["returned"] == 2
    assert [c["id"] for c in rank["candidates"]] == ["a", "b"]


def test_clip_rank_limits_and_builds_from_ingest_scenes() -> None:
    cp = Checkpoint(stage="rank", data={"topic": "salt", "ingest": {"scenes": 3}, "max_clips": 2})
    res = clip_rank_handler(cp)
    assert res.ok
    rank = cp.data["rank"]
    assert rank["returned"] == 2
    assert all(c["source"] for c in rank["candidates"])
    assert all(c["url"] for c in rank["candidates"])


def test_clip_cut_snaps_boundaries_to_beats() -> None:
    cp = Checkpoint(
        stage="cut",
        data={
            "rank": {"candidates": [{"id": "0"}, {"id": "1"}]},
            "ingest": {"duration_s": 90.0},
            "clip_length_s": 10.0,
            "beat_grid": {"beats_s": [0.0, 10.1, 20.0, 30.2, 40.0, 50.1, 60.0, 70.2, 80.0, 90.1]},
        },
    )
    res = clip_cut_handler(cp)
    assert res.ok
    cut = cp.data["cut"]
    assert [c["start"] for c in cut["clips"]] == [0.0, 45.0]
    assert cut["clips"][0]["end"] == 10.1  # 10.0 snapped to the 10.1 beat
    assert cut["snapped"] is True and cut["beats_used"] >= 1
    assert all(c["start"] < c["end"] for c in cut["clips"])


def test_clip_cut_without_rank_is_empty() -> None:
    cp = Checkpoint(stage="cut")
    res = clip_cut_handler(cp)
    assert res.ok
    assert cp.data["cut"] == {"clips": [], "snapped": False, "beats_used": 0, "off_beat": []}


def test_clip_caption_picks_platform_style_and_checks_sync() -> None:
    cp = Checkpoint(
        stage="caption",
        data={
            "platform": "tiktok",
            "cut": {"clips": [{"id": "0"}]},
            "width": 1080,
            "height": 1920,
            "cues": [
                {"start": 0.0, "end": 2.0, "text": "hello"},
                {"start": 1.0, "end": 3.0, "text": "overlap"},
            ],
        },
    )
    res = clip_caption_handler(cp)
    assert res.ok
    caption = cp.data["caption"]
    assert caption["style"] == "tiktok"
    assert caption["ass_header"].startswith("Style: tiktok,")
    assert caption["clips"] == [{"id": "0", "captions": "auto", "style": "tiktok", "max_words": 3}]
    assert caption["sync"]["ok"] is False
    assert caption["sync"]["overlaps"] == [(0, 1)]
    assert "clean" in caption["available"]


def test_clip_caption_falls_back_to_clean() -> None:
    cp = Checkpoint(stage="caption", data={"caption_style": "no-such-style"})
    res = clip_caption_handler(cp)
    assert res.ok
    assert cp.data["caption"]["style"] == "clean"
    assert cp.data["caption"]["sync"] is None
    assert cp.data["caption"]["clips"] == []


def test_clip_compose_uses_platform_loudness_and_risk() -> None:
    cp = Checkpoint(stage="compose", data={"platform": "tiktok", "cut": {"clips": [{"id": "7"}]}})
    res = clip_compose_handler(cp)
    assert res.ok
    compose = cp.data["compose"]
    assert compose["outputs"] == ["clip_7.mp4"]
    assert compose["qc"] == "passed"
    assert compose["loudness"]["profile"] == "tiktok"
    assert compose["loudness"]["target_lufs"] == -14.0
    assert compose["loudness"]["filter"] == "loudnorm=I=-14:TP=-1:LRA=11"
    assert compose["loudness"]["errors"] == []
    assert 0.0 <= compose["slideshow_risk"] <= 1.0


def test_clip_compose_beat_grid_lowers_slideshow_risk() -> None:
    plain = Checkpoint(stage="compose", data={"cut": {"clips": [{"id": "0"}]}})
    beaty = Checkpoint(
        stage="compose",
        data={"cut": {"clips": [{"id": "0"}]}, "beat_grid": {"beats_s": [0.0, 1.0, 2.0]}},
    )
    clip_compose_handler(plain)
    clip_compose_handler(beaty)
    assert beaty.data["compose"]["slideshow_risk"] < plain.data["compose"]["slideshow_risk"]


# --- DOCUMENTARY_MONTAGE ---


def test_documentary_corpus_indexes_supplied_clips() -> None:
    cp = Checkpoint(
        stage="corpus",
        data={
            "topic": "salt",
            "corpus_clips": [
                {"source": "nasa", "url": "https://example.test/1.mp4", "tags": ["salt", "ocean"]},
                {"source": "pexels", "url": "https://example.test/2.mp4", "tags": ["salt"]},
            ],
        },
    )
    res = documentary_montage_corpus_handler(cp)
    assert res.ok
    corpus = cp.data["corpus"]
    assert corpus["clips"] == 2
    assert corpus["sources"] == ["nasa", "pexels"]
    assert "https://example.test/1.mp4" in corpus["index"]


def test_documentary_corpus_plans_from_topic() -> None:
    cp = Checkpoint(stage="corpus", data={"topic": "volcano"})
    res = documentary_montage_corpus_handler(cp)
    assert res.ok
    corpus = cp.data["corpus"]
    assert corpus["clips"] > 0
    assert "nasa" in corpus["sources"]


def test_documentary_search_finds_corpus_matches_then_selects() -> None:
    corpus_cp = Checkpoint(
        stage="corpus",
        data={
            "topic": "ocean",
            "corpus_clips": [
                {"source": "nasa", "url": "https://example.test/ocean.mp4", "tags": ["ocean", "water"]},
                {"source": "pexels", "url": "https://example.test/city.mp4", "tags": ["city"]},
            ],
        },
    )
    documentary_montage_corpus_handler(corpus_cp)
    search_cp = Checkpoint(stage="search", data={**corpus_cp.data, "topic": "ocean"})
    res = documentary_montage_search_handler(search_cp)
    assert res.ok
    search = search_cp.data["search"]
    assert search["hits"] == 1
    assert search["matches"] == [
        {"source": "nasa", "url": "https://example.test/ocean.mp4", "tags": ["ocean", "water"]}
    ]
    assert search["urls"] and search["sources"]

    select_cp = Checkpoint(stage="select", data={**search_cp.data})
    res = documentary_montage_select_handler(select_cp)
    assert res.ok
    selects = select_cp.data["select"]
    assert len(selects) == 1
    assert selects[0]["id"] == "0" and selects[0]["source"] == "nasa"


def test_documentary_search_without_corpus_plans_queries() -> None:
    cp = Checkpoint(stage="search", data={"topic": "volcano"})
    res = documentary_montage_search_handler(cp)
    assert res.ok
    search = cp.data["search"]
    assert search["matches"] == []
    assert search["hits"] == len(search["urls"]) > 0
    assert all(url.startswith("https://") for url in search["urls"])


def test_documentary_select_ranks_planned_urls() -> None:
    cp = Checkpoint(
        stage="select",
        data={
            "topic": "volcano",
            "max_selects": 1,
            "search": {"matches": [], "urls": ["https://a", "https://b"], "sources": ["nasa", "pexels"]},
        },
    )
    res = documentary_montage_select_handler(cp)
    assert res.ok
    selects = cp.data["select"]
    assert len(selects) == 1
    assert selects[0]["url"] == "https://a" and selects[0]["source"] == "nasa"


def test_documentary_grade_matches_color_stats() -> None:
    cp = Checkpoint(
        stage="grade",
        data={
            "source_stats": {"mean_r": 100, "mean_g": 100, "mean_b": 100, "mean_luma": 100, "std_luma": 10},
            "reference_stats": {"mean_r": 120, "mean_g": 90, "mean_b": 90, "mean_luma": 100, "std_luma": 10},
        },
    )
    res = documentary_montage_grade_handler(cp)
    assert res.ok
    grade = cp.data["grade"]
    assert grade["look"] == "filmic" and grade["lut"] == "doc.ctf"
    assert grade["match"]["r"] == pytest.approx(1.2)
    assert grade["match"]["g"] == pytest.approx(0.9)
    assert grade["filter"].startswith("colorbalance=rs=")
    assert "color match" in grade["summary"]


def test_documentary_grade_defaults_to_neutral_match() -> None:
    cp = Checkpoint(stage="grade", data={"grade_look": "archival"})
    res = documentary_montage_grade_handler(cp)
    assert res.ok
    grade = cp.data["grade"]
    assert grade["look"] == "archival" and grade["lut"] == "sepia.ctf"
    assert grade["match"] is None and grade["filter"] == ""


def test_documentary_compose_beat_plan_and_loudness() -> None:
    cp = Checkpoint(
        stage="compose",
        data={
            "platform": "youtube",
            "select": [{"id": "0"}, {"id": "1"}],
            "duration_s": 8.0,
            "beat_grid": {"beats_s": [0.5, 2.5, 4.5, 6.5]},
        },
    )
    res = documentary_montage_compose_handler(cp)
    assert res.ok
    compose = cp.data["compose"]
    assert compose["output"] == "doc_montage.mp4" and compose["qc"] == "passed"
    assert compose["clips"] == 2
    assert compose["loudness"]["profile"] == "youtube"
    assert compose["loudness"]["filter"] == "loudnorm=I=-14:TP=-1:LRA=11"
    assert compose["shot_plan_s"] == [0.5, 2.0, 2.0, 2.0, 1.5]
    assert compose["slideshow_risk"] <= 0.5


# --- registries, manifests and the robustness contract ---


def test_handler_registries_cover_manifest_stages() -> None:
    clip = load_manifest(ROOT / "pipeline_defs" / "clip_factory.yaml")
    doc = load_manifest(ROOT / "pipeline_defs" / "documentary_montage.yaml")
    assert [s.name for s in clip.stages] == list(CLIP_FACTORY_HANDLERS)
    assert [s.name for s in doc.stages] == list(DOCUMENTARY_MONTAGE_HANDLERS)


@pytest.mark.parametrize(
    ("handler", "key"),
    HANDLERS_WITH_KEYS,
    ids=[handler.__name__ for handler, _ in HANDLERS_WITH_KEYS],
)
def test_handlers_are_robust_on_an_empty_checkpoint(handler: Handler, key: str) -> None:
    res = handler(Checkpoint(stage="empty"))
    assert isinstance(res, StageResult)
    assert res.data is not None
    assert key in res.data


def test_handlers_accept_garbage_inputs() -> None:
    garbage: dict[str, Any] = {
        "source": 42,
        "topic": None,
        "ingest": "not-a-dict",
        "rank": [1, 2],
        "cut": None,
        "candidates": "nope",
        "corpus_clips": [None, 3, {"tags": "a b"}],
        "search": "nope",
        "select": {"id": 1},
        "beat_grid": [0.0],
        "source_stats": {"mean_r": "x"},
        "reference_stats": 7,
        "cues": [None, {"start": "x", "end": None}],
        "duration_s": "long",
        "max_clips": "many",
        "width": 0,
        "height": -5,
    }
    for handler, key in HANDLERS_WITH_KEYS:
        res = handler(Checkpoint(stage="garbage", data=dict(garbage)))
        assert isinstance(res, StageResult), handler.__name__
        assert res.data is not None and key in res.data, handler.__name__
