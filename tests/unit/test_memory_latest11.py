"""Memory/leak tests for further modules no other ``test_memory*.py`` covers.

Same style as ``test_memory_latest10.py``: a warm-up call so module imports and
shared caches are not counted as growth, then ``tracemalloc`` over a repeated
loop, plus a weakref where retention is the risk. Bounds are deliberately
generous (whole mebibytes, never absolute allocation counts) - these tests
catch leaks and unbounded growth, they do not measure exact allocations.

Every API was grepped across all ``test_memory*.py`` (and the older
``test_phase3_memory.py`` / ``test_server_memory.py``) first. Several suggested
APIs were already covered and are left out: ``interchange.to_fcpxml``
(``test_memory_current.py``, ``test_memory_latest_modules.py``),
``scene_graph.plan_scenes`` (``test_memory_newest.py``,
``test_memory_latest_modules.py``), ``checkpoint.advance`` and
``agent_skills.register_skill`` (``test_memory_latest6.py``),
``media_dir.embed_markup`` (``test_memory_latest_modules.py``) and
``rig_player.frames`` (``test_memory_latest9.py``). ``register_plugin_skills``
does not exist in ``agent_skills`` at all. What remains here is uncovered:
``media.blend``, ``gpu``, ``local_gpu``, ``budget``, ``audit`` and
``self_review``, plus ``film_html.parse_css_keyframes`` (the module's other
parsers are covered, this one is not).
"""

from __future__ import annotations

import gc
import tracemalloc
import weakref
from pathlib import Path

import pytest

MIB = 1024 * 1024


def test_blend_images_does_not_grow_memory() -> None:
    from PIL import Image

    from vicp.core.media.blend import BLEND_MODES, apply_blend, blend_images

    base = Image.new("RGBA", (96, 64), (200, 120, 40, 255))
    top = Image.new("RGBA", (48, 32), (10, 250, 90, 160))
    modes = sorted(BLEND_MODES)
    assert blend_images(base, top, "multiply").size == base.size  # warm-up

    tracemalloc.start()
    for index in range(500):
        mode = modes[index % len(modes)]
        blended = blend_images(base, top, mode, (index % 11) / 10)
        assert blended.size == base.size
        assert blend_images(base, top, "normal", 0.0).size == base.size
        if index % 50 == 0:
            assert apply_blend(base, top, "multiply", 0.5).size == base.size
            with pytest.raises(ValueError):
                blend_images(base, top, "hologram")
    _, peak = tracemalloc.get_traced_memory()
    del blended
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 16 * MIB
    assert current < 8 * MIB


def test_parse_css_keyframes_does_not_grow_memory() -> None:
    from vicp.core.film_html import parse_css_keyframes

    css = (
        "@keyframes fade { from { opacity: 0 } 50%, 75% { opacity: .5; left: 10px } to { opacity: 1 } }\n"
        "@keyframes slide { 0% { left: 0 } 120% { left: 9px } }\n"
        "@keyframes broken { nope { left: 1px } }\n"
    )
    assert parse_css_keyframes(css)["fade"][0] == (0.0, {"opacity": "0"})  # warm-up

    tracemalloc.start()
    for _ in range(2000):
        parsed = parse_css_keyframes(css)
        assert list(parsed) == ["fade", "slide"]
        assert parsed["fade"] == [
            (0.0, {"opacity": "0"}),
            (50.0, {"left": "10px", "opacity": ".5"}),
            (75.0, {"left": "10px", "opacity": ".5"}),
            (100.0, {"opacity": "1"}),
        ]
        assert parsed["slide"][-1][0] == 100.0
    _, peak = tracemalloc.get_traced_memory()
    del parsed
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_gpu_planning_does_not_grow_memory() -> None:
    from vicp.core.gpu import GpuInfo, runnable_models, summary

    info = GpuInfo(available=True, backend="cuda", name="Test GPU", vram_gb=16.0)
    assert [m.model for m in runnable_models(info)]  # warm-up

    probe = GpuInfo(available=False)
    probe_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(2000):
        local = GpuInfo(available=bool(index % 2), vram_gb=float(index % 32))
        models = runnable_models(local)
        assert isinstance(models, list)
        report = summary(info)
        assert report["available"] is True
        assert report["runnable_models"]
    _, peak = tracemalloc.get_traced_memory()
    del models, report
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert probe_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_local_gpu_gate_does_not_grow_memory() -> None:
    from vicp.core.local_gpu import GpuGate, describe, evaluate, from_env, to_dict

    env = {"VIDEO_GEN_LOCAL_ENABLED": "1", "VICP_GPU_DEVICE": "cuda:0", "VICP_GPU_VRAM_GB": "24"}
    assert from_env(env).enabled  # warm-up

    probe = GpuGate(False, None, "probe", None)
    gate_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(1000):
        gate = evaluate(True, "cuda:0", 24.0 + index % 8, min_vram_gb=12.0)
        assert gate.enabled and gate.reason == ""
        view = to_dict(from_env(env if index % 2 else {"VIDEO_GEN_LOCAL_ENABLED": "no"}))
        assert isinstance(view["enabled"], bool)
        assert describe(gate).startswith("local GPU generation")
        if index % 100 == 0:
            assert evaluate(False, None, None).reason == "local GPU generation is disabled"
            assert from_env({"VICP_GPU_VRAM_GB": "lots"}).vram_gb is None
    _, peak = tracemalloc.get_traced_memory()
    del gate, view
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert gate_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_budget_governance_does_not_grow_memory() -> None:
    from vicp.core.budget import Budget, BudgetMode

    warm = Budget(cap_usd=1.0, mode=BudgetMode.CAP)
    assert warm.reserve(0.25) and warm.estimate(0.1) == 0.1  # warm-up

    tracemalloc.start()
    for index in range(500):
        budget = Budget(cap_usd=1.0, mode=BudgetMode.CAP)
        assert budget.reserve(0.5)
        assert budget.estimate(index / 7) == round(index / 7, 4)
        assert not budget.reserve(0.75)
        budget.reconcile(0.5, 0.25)
        assert budget.spent_usd == 0.25 and budget.reserved_usd == 0.0
        assert budget.over_cap() is False
        loose = Budget(mode=BudgetMode.OBSERVE)
        assert loose.reserve(99.0) and loose.reserved_usd == 99.0
    _, peak = tracemalloc.get_traced_memory()
    del budget, loose
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_decision_log_roundtrip_does_not_grow_memory(tmp_path: Path) -> None:
    from vicp.core.audit import Decision, DecisionLog

    log = DecisionLog(tmp_path / "decisions.json")
    log.record(Decision(kind="style", chosen="noir"))  # warm-up writes
    assert log.all()[0].chosen == "noir"

    probe = Decision(kind="probe", chosen="x")
    decision_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(100):
        decision = Decision(kind=f"kind-{index % 5}", chosen=f"choice-{index}", alternatives=["a", "b"], confidence=0.5)
        log.record(decision)
        assert log.by_kind("style")[0].chosen == "noir"
        assert len(log.all()) == index + 2
    _, peak = tracemalloc.get_traced_memory()
    del decision
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert decision_ref() is None
    assert peak < 16 * MIB
    assert current < 8 * MIB


def test_self_review_missing_file_does_not_grow_memory(tmp_path: Path) -> None:
    from vicp.core.self_review import SelfReviewReport, self_review

    missing = tmp_path / "missing.mp4"
    assert self_review(missing).ok is False  # warm-up

    probe = SelfReviewReport(ok=True)
    report_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for _ in range(50):
        report = self_review(missing, has_subtitles=True)
        assert report.ok is False
        assert report.issues == ["ffprobe failed"]
        assert report.ffprobe == {}
    _, peak = tracemalloc.get_traced_memory()
    del report
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert report_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB
