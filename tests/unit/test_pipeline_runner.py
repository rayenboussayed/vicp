"""PipelineRunner: missing/exploding handlers, provider selection and budget stops."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from vicp.core.budget import Budget, BudgetMode
from vicp.core.pipelines import Checkpoint, CheckpointStore, PipelineManifest, PipelineRunner, Stage, StageResult
from vicp.core.pipelines import runner as runner_mod
from vicp.core.providers import ProviderSpec


def _ok_handler(calls: list[str], data: dict[str, object] | None = None) -> Callable[[Checkpoint], StageResult]:
    def handler(cp: Checkpoint) -> StageResult:
        calls.append(cp.stage)
        return StageResult(stage=cp.stage, ok=True, message="done", data=dict(data or {"ran": cp.stage}))

    return handler


def _manifest(*stage_names: str) -> PipelineManifest:
    return PipelineManifest(name="p", stages=[Stage(name=n) for n in stage_names])


def _spec(name: str, cost: float) -> ProviderSpec:
    return ProviderSpec(name=name, capabilities={name}, quality=0.9, cost_per_unit=cost, latency_ms=10)


# --- missing handler -------------------------------------------------------------------------


def test_missing_handler_for_first_stage_stops(tmp_path: Path) -> None:
    calls: list[str] = []
    runner = PipelineRunner(_manifest("s1", "s2"), CheckpointStore(tmp_path))
    results = runner.run({})
    assert calls == []
    assert results == [StageResult(stage="s1", ok=False, message="no handler")]
    assert runner.store.load("s1") is None


def test_missing_handler_mid_pipeline_keeps_prior_results(tmp_path: Path) -> None:
    calls: list[str] = []
    store = CheckpointStore(tmp_path)
    runner = PipelineRunner(_manifest("s1", "s2", "s3"), store)
    handler = _ok_handler(calls)
    results = runner.run({"s1": handler, "s3": handler})
    assert calls == ["s1"]
    assert [(r.stage, r.ok, r.message) for r in results] == [("s1", True, "done"), ("s2", False, "no handler")]
    saved = store.load("s1")
    assert saved is not None and saved.status == "completed"
    assert store.load("s2") is None


# --- handler exception -> failed StageResult --------------------------------------------------


def test_handler_exception_becomes_failed_result_and_checkpoint(tmp_path: Path) -> None:
    calls: list[str] = []

    def boom(cp: Checkpoint) -> StageResult:
        calls.append(cp.stage)
        raise RuntimeError("stage exploded")

    store = CheckpointStore(tmp_path)
    runner = PipelineRunner(_manifest("s1", "s2"), store)
    results = runner.run({"s1": boom, "s2": _ok_handler(calls)})
    assert calls == ["s1"]
    assert results == [StageResult(stage="s1", ok=False, message="stage exploded")]
    saved = store.load("s1")
    assert saved is not None and saved.status == "failed"


def test_handler_exception_reconciles_reserved_budget_to_zero_spend(tmp_path: Path) -> None:
    def boom(cp: Checkpoint) -> StageResult:
        raise ValueError("kaput")

    budget = Budget(cap_usd=10.0, mode=BudgetMode.CAP)
    runner = PipelineRunner(
        _manifest("s1"), CheckpointStore(tmp_path), budget=budget, providers={"s1": [_spec("prov", 0.5)]}
    )
    results = runner.run({"s1": boom})
    assert results[0].ok is False
    assert results[0].message == "kaput"
    # The runner reports the exception without crediting the chosen provider.
    assert results[0].provider is None
    assert budget.reserved_usd == 0.0
    assert budget.spent_usd == 0.0
    saved = runner.store.load("s1")
    assert saved is not None and saved.status == "failed"


def test_handler_exception_after_gate_keeps_auto_approval(tmp_path: Path) -> None:
    def boom(cp: Checkpoint) -> StageResult:
        raise RuntimeError("after gate")

    manifest = PipelineManifest(name="p", stages=[Stage(name="gate1", human_gate=True)])
    store = CheckpointStore(tmp_path)
    results = PipelineRunner(manifest, store).run({"gate1": boom}, stop_on_gate=False)
    assert results[0].ok is False and results[0].message == "after gate"
    saved = store.load("gate1")
    assert saved is not None
    assert saved.status == "failed"
    assert saved.approved is True
    assert saved.approved_by == "auto-policy"


def test_handler_returning_not_ok_fails_checkpoint_without_exception_path(tmp_path: Path) -> None:
    def not_ok(cp: Checkpoint) -> StageResult:
        return StageResult(stage=cp.stage, ok=False, message="declined", data={"why": "nope"})

    calls: list[str] = []
    store = CheckpointStore(tmp_path)
    budget = Budget(cap_usd=10.0, mode=BudgetMode.CAP)
    runner = PipelineRunner(_manifest("s1", "s2"), store, budget=budget, providers={"s1": [_spec("prov", 0.5)]})
    results = runner.run({"s1": not_ok, "s2": _ok_handler(calls)})
    assert calls == []
    assert results[0].ok is False and results[0].message == "declined"
    assert results[0].provider == "prov"
    saved = store.load("s1")
    assert saved is not None and saved.status == "failed"
    # Reconciled with actual spend 0 on a not-ok result.
    assert budget.reserved_usd == 0.0 and budget.spent_usd == 0.0


# --- provider selection / budget stops --------------------------------------------------------


def test_no_eligible_provider_stops_before_handler(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # select_provider only returns None for an empty eligible set, which the
    # runner's `if cands:` guard precludes with real candidates; patch it to
    # exercise the documented "no eligible provider" stop.
    monkeypatch.setattr(runner_mod, "select_provider", lambda _stage, _cands: None)
    calls: list[str] = []
    store = CheckpointStore(tmp_path)
    runner = PipelineRunner(_manifest("s1"), store, providers={"s1": [_spec("prov", 0.5)]})
    results = runner.run({"s1": _ok_handler(calls)})
    assert calls == []
    assert results == [StageResult(stage="s1", ok=False, message="no eligible provider")]
    assert store.load("s1") is None


def test_budget_exhausted_stops_before_handler(tmp_path: Path) -> None:
    calls: list[str] = []
    budget = Budget(cap_usd=0.1, mode=BudgetMode.CAP)
    runner = PipelineRunner(
        _manifest("s1"), CheckpointStore(tmp_path), budget=budget, providers={"s1": [_spec("pricey", 1.0)]}
    )
    results = runner.run({"s1": _ok_handler(calls)})
    assert calls == []
    assert results == [StageResult(stage="s1", ok=False, message="budget exhausted")]
    assert budget.reserved_usd == 0.0 and budget.spent_usd == 0.0


def test_budget_exhausted_on_later_stage_after_earlier_spend(tmp_path: Path) -> None:
    calls: list[str] = []
    budget = Budget(cap_usd=1.0, mode=BudgetMode.CAP)
    runner = PipelineRunner(
        _manifest("s1", "s2"),
        CheckpointStore(tmp_path),
        budget=budget,
        providers={"s1": [_spec("p1", 0.6)], "s2": [_spec("p2", 0.6)]},
    )
    handler = _ok_handler(calls)
    results = runner.run({"s1": handler, "s2": handler})
    assert calls == ["s1"]
    assert [(r.stage, r.ok) for r in results] == [("s1", True), ("s2", False)]
    assert results[1].message == "budget exhausted"
    assert budget.spent_usd == 0.6
    assert budget.reserved_usd == 0.0
    saved = runner.store.load("s1")
    assert saved is not None and saved.status == "completed"


def test_provider_success_records_provider_and_spends(tmp_path: Path) -> None:
    budget = Budget(cap_usd=10.0, mode=BudgetMode.CAP)
    store = CheckpointStore(tmp_path)
    runner = PipelineRunner(_manifest("s1"), store, budget=budget, providers={"s1": [_spec("prov", 0.5)]})
    calls: list[str] = []
    results = runner.run({"s1": _ok_handler(calls, {"ran": "s1"})})
    assert calls == ["s1"]
    assert results[0].ok is True and results[0].provider == "prov"
    # StageResult.data is the handler's payload; the checkpoint gains "provider".
    assert results[0].data == {"ran": "s1"}
    saved = store.load("s1")
    assert saved is not None
    assert saved.data == {"ran": "s1", "provider": "prov"}
    assert budget.spent_usd == 0.5 and budget.reserved_usd == 0.0


def test_no_providers_configured_runs_without_budget(tmp_path: Path) -> None:
    calls: list[str] = []
    runner = PipelineRunner(_manifest("s1"), CheckpointStore(tmp_path))
    results = runner.run({"s1": _ok_handler(calls)})
    assert results[0].ok is True and results[0].provider is None
    assert runner.budget.spent_usd == 0.0


# --- misc runner behaviour ---------------------------------------------------------------------


def test_empty_manifest_runs_nothing(tmp_path: Path) -> None:
    calls: list[str] = []
    runner = PipelineRunner(PipelineManifest(name="empty"), CheckpointStore(tmp_path))
    assert runner.run({"s1": _ok_handler(calls)}) == []
    assert calls == []


def test_stage_data_carried_forward_to_later_handler(tmp_path: Path) -> None:
    seen: list[dict[str, object] | None] = []

    def first(cp: Checkpoint) -> StageResult:
        return StageResult(stage=cp.stage, ok=True, data={"token": 42})

    def second(cp: Checkpoint) -> StageResult:
        seen.append(cp.data)
        return StageResult(stage=cp.stage, ok=True, data={"done": True})

    runner = PipelineRunner(_manifest("s1", "s2"), CheckpointStore(tmp_path))
    results = runner.run({"s1": first, "s2": second})
    assert [r.ok for r in results] == [True, True]
    assert seen == [{"token": 42}]


def test_preapproved_gated_stage_runs_with_stop_on_gate(tmp_path: Path) -> None:
    # Complements test_pipeline_gates (approve -> resume is covered there via
    # store.approve); here the checkpoint is approved before the runner sees it.
    manifest = PipelineManifest(name="p", stages=[Stage(name="gate1", human_gate=True)])
    store = CheckpointStore(tmp_path)
    store.save(Checkpoint(stage="gate1", status="pending", human_gate=True, approved=True, approved_by="bob"))
    calls: list[str] = []
    results = PipelineRunner(manifest, store).run({"gate1": _ok_handler(calls)}, stop_on_gate=True)
    assert calls == ["gate1"]
    assert results[0].ok is True


def test_stage_result_defaults() -> None:
    result = StageResult(stage="s1", ok=True)
    assert result.message == ""
    assert result.data is None
    assert result.provider is None
