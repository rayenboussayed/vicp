"""Tests for render contract, reference, corpus."""

from __future__ import annotations

from vicp.core.corpus import Corpus, CorpusClip
from vicp.core.reference import propose_concepts
from vicp.core.render import RenderJob, SceneMarker


def test_render_job() -> None:
    class R:
        def frame(self, t: float) -> str:
            return f"<svg t={t}>"

    job = RenderJob(width=1920, height=1080, fps=30, duration=2.0, renderer=R())
    assert job.frame_count() == 60
    assert job.time_at(30) == 1.0
    assert job.scenes == []


def test_scene_marker() -> None:
    m = SceneMarker(name="intro", start=0.0, end=2.0)
    assert m.kind == "scene"


def test_corpus_search() -> None:
    c = Corpus(clips=[CorpusClip(source="pexels", url="u", tags=["rain", "city"])])
    assert len(c.search("rain")) == 1
    assert c.size() == 1


def test_reference_propose() -> None:
    cs = propose_concepts({"duration_s": 42.0, "style_tags": ["talking-head"]}, 3)
    assert len(cs) == 3
    assert all({"name", "angle", "why"} <= set(c) for c in cs)
