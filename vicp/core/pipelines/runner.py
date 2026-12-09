"""Stage execution runner for a pipeline manifest with gates.

Supports scored provider selection (7 dims) and budget reserve/reconcile per stage, plus schema
validation of each stage's artifacts before its checkpoint write (automatic when a stage declares
an ``artifact``; the caller can force it on or off).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from vicp.core.artifact_schema import schema_for
from vicp.core.budget import Budget
from vicp.core.pipelines.checkpoint import Checkpoint, CheckpointStore
from vicp.core.pipelines.manifest import PipelineManifest, Stage
from vicp.core.providers import ProviderSpec, select_provider


@dataclass
class StageResult:
    stage: str
    ok: bool
    message: str = ""
    data: dict[str, Any] | None = None
    provider: str | None = None
    errors: list[str] = field(default_factory=list)
    validated: bool = False  # artifact validation ran for this stage


class PipelineRunner:
    def __init__(
        self,
        manifest: PipelineManifest,
        store: CheckpointStore,
        *,
        budget: Budget | None = None,
        providers: dict[str, list[ProviderSpec]] | None = None,
        validate_artifacts: bool | None = None,
    ) -> None:
        """Create a runner.

        Args:
            manifest: Pipeline definition to execute.
            store: Checkpoint store for stage state.
            budget: Optional budget shared across stages.
            providers: Candidate providers per stage name.
            validate_artifacts: Artifact validation switch. ``None`` (the default) validates
                automatically when the manifest sets ``validate_artifacts: true`` or when any stage
                declares an ``artifact``; ``True`` forces validation on; ``False`` disables it even
                for a manifest that asks for it.
        """
        self.manifest = manifest
        self.store = store
        self.budget = budget or Budget()
        self.providers = providers or {}
        if validate_artifacts is None:
            validate_artifacts = manifest.validate_artifacts or any(stage.artifact for stage in manifest.stages)
        self.validate_artifacts = validate_artifacts

    def run(
        self,
        handlers: dict[str, Callable[[Checkpoint], StageResult]],
        *,
        stop_on_gate: bool = True,
    ) -> list[StageResult]:
        results: list[StageResult] = []
        carried: dict[str, Any] = {}
        for stage in self.manifest.stages:
            cp = self.store.load(stage.name) or Checkpoint(stage=stage.name)
            # Carry data forward so later stages see earlier outputs.
            if carried:
                cp.data = {**carried, **(cp.data or {})}
            handler = handlers.get(stage.name)
            if handler is None:
                results.append(StageResult(stage=stage.name, ok=False, message="no handler"))
                break
            # scored provider selection + budget enforcement
            chosen_provider: str | None = None
            cands = self.providers.get(stage.name, [])
            if cands:
                score = select_provider(stage.name, cands)
                if score is None:
                    results.append(StageResult(stage=stage.name, ok=False, message="no eligible provider"))
                    break
                chosen_provider = score.provider
                cand = next(c for c in cands if c.name == chosen_provider)
                if not self.budget.reserve(cand.cost_per_unit):
                    results.append(StageResult(stage=stage.name, ok=False, message="budget exhausted"))
                    break
            cp.status = "running"
            self.store.save(cp)
            try:
                res = handler(cp)
            except Exception as exc:
                cp.status = "failed"
                self.store.save(cp)
                if chosen_provider and cands:
                    cand = next(c for c in cands if c.name == chosen_provider)
                    self.budget.reconcile(cand.cost_per_unit, 0.0)
                results.append(StageResult(stage=stage.name, ok=False, message=str(exc)))
                break
            cp.status = "completed" if res.ok else "failed"
            cp.data = res.data or {}
            if chosen_provider:
                cp.data = {**(cp.data or {}), "provider": chosen_provider}
            validated = self.validate_artifacts and res.ok
            errors = self._validate_stage(stage, cp.data) if validated else []
            if errors:
                if chosen_provider and cands:
                    cand = next(c for c in cands if c.name == chosen_provider)
                    self.budget.reconcile(cand.cost_per_unit, 0.0)
                results.append(
                    StageResult(
                        stage=stage.name,
                        ok=False,
                        message="artifact validation failed: " + "; ".join(errors),
                        data=cp.data,
                        provider=chosen_provider,
                        errors=errors,
                        validated=True,
                    )
                )
                break
            self.store.save(cp)
            if chosen_provider and cands:
                cand = next(c for c in cands if c.name == chosen_provider)
                self.budget.reconcile(cand.cost_per_unit, cand.cost_per_unit if res.ok else 0.0)
            carried = {**(cp.data or {})}
            results.append(
                StageResult(
                    stage=stage.name,
                    ok=res.ok,
                    message=res.message,
                    data=res.data,
                    provider=chosen_provider,
                    validated=validated,
                )
            )
            if stage.human_gate and stop_on_gate and not cp.approved:
                cp.status = "awaiting_approval"
                self.store.save(cp)
                break
            if not res.ok:
                break
        return results

    def _validate_stage(self, stage: Stage, data: dict[str, Any]) -> list[str]:
        """Validate a stage's declared outputs against their artifact schemas.

        Every key in ``stage.produces`` must be present in *data*.  Each produced value is validated
        against ``stage.artifact`` when declared, else against the schema named after the key; a stage
        that declares no produces validates its whole data against ``stage.artifact``.

        Args:
            stage: Manifest stage being checkpointed.
            data: Stage data about to be persisted.

        Returns:
            One message per missing key, unknown schema or schema error.
        """
        errors = [f"missing produced key: {key}" for key in stage.produces if key not in data]
        if stage.artifact and schema_for(stage.artifact) is None:
            return [*errors, f"unknown artifact schema: {stage.artifact}"]
        if stage.produces:
            targets = [(key, data[key]) for key in stage.produces if key in data]
        elif stage.artifact:
            targets = [(stage.name, data)]
        else:
            targets = []
        for key, value in targets:
            schema = schema_for(stage.artifact or key)
            if schema is None:
                continue
            if not isinstance(value, dict):
                errors.append(f"produced {key!r} is not a mapping for schema {schema.name!r}")
                continue
            errors.extend(f"{key}: {error}" for error in schema.validate(value))
        return errors
