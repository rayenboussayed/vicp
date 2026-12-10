"""Checkpoint state (JSON) with approval gates and archived superseded checkpoints."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from vicp.core.approval_gate import enforce

_log = logging.getLogger("vicp.pipelines.checkpoint")

_STAGE_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_KNOWN_STATUSES = frozenset({"pending", "running", "awaiting_approval", "awaiting_human", "completed", "failed"})


def _validate_stage_name(stage: str) -> None:
    if not _STAGE_NAME_RE.fullmatch(stage):
        raise ValueError(f"invalid stage name: {stage!r}")


def _validate_status(status: object) -> None:
    if not isinstance(status, str) or status not in _KNOWN_STATUSES:
        raise ValueError(f"invalid checkpoint status: {status!r}")


@dataclass
class Checkpoint:
    stage: str
    status: str = "pending"  # pending | running | awaiting_approval | awaiting_human | completed | failed
    approved: bool = False
    approved_by: str | None = None
    approved_at: float | None = None
    data: dict[str, Any] = field(default_factory=dict)
    decision_log: list[dict[str, Any]] = field(default_factory=list)
    cost_usd: float = 0.0
    timestamp: float = field(default_factory=time.time)
    # Persisted so save() can enforce the gate without needing the manifest.
    human_gate: bool = False


class CheckpointStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        archive = self.root / "archive"
        archive.mkdir(parents=True, exist_ok=True)
        # A pre-planted archive symlink must not redirect superseded
        # checkpoints outside the store.
        resolved = archive.resolve()
        if resolved.parent != self.root:
            raise ValueError("checkpoint archive escapes store root")
        self._archive = resolved

    def _path(self, stage: str) -> Path:
        _validate_stage_name(stage)
        root = self.root.resolve()
        path = (root / f"{stage}.json").resolve()
        # Confine to the root even if a checkpoint file is a symlink escaping it.
        if path.parent != root:
            raise ValueError(f"checkpoint path escapes store root: {stage!r}")
        return path

    def save(self, cp: Checkpoint) -> Path:
        _validate_stage_name(cp.stage)
        _validate_status(cp.status)
        payload_data = asdict(cp)
        decision = enforce(payload_data, human_gate=bool(getattr(cp, "human_gate", False)))
        if not decision.allowed:
            raise ValueError(decision.reason or "gated stage cannot complete without approval")
        p = self._path(cp.stage)
        payload = json.dumps(payload_data, indent=2, default=str)
        fd, tmp_name = tempfile.mkstemp(dir=p.parent, prefix=f".{cp.stage}.", suffix=".tmp")
        tmp = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            # Archive the superseded checkpoint by hardlink (copy fallback),
            # NOT by rename: the live file stays in place until the replace
            # below succeeds, so a failed save never strands the last good
            # checkpoint in the archive.
            if p.exists():
                archived = self._archive / f"{cp.stage}.{time.time_ns()}.json"
                try:
                    os.link(p, archived)
                except OSError:
                    shutil.copy2(p, archived)
            tmp.replace(p)
            dir_fd = os.open(p.parent, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            tmp.unlink(missing_ok=True)
            raise
        _log.info("checkpoint_saved stage=%s status=%s", cp.stage, cp.status)
        return p

    def load(self, stage: str) -> Checkpoint | None:
        p = self._path(stage)
        if not p.exists():
            return None
        parsed: Any = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError(f"checkpoint for {stage!r} must be a JSON object")
        known_fields = {f.name for f in fields(Checkpoint)}
        # Tolerate keys written by other versions instead of crashing on them.
        raw: dict[str, Any] = {str(key): value for key, value in parsed.items() if key in known_fields}
        raw.setdefault("stage", stage)
        if raw["stage"] != stage:
            raise ValueError(f"checkpoint stage mismatch: file {stage!r} contains {raw['stage']!r}")
        _validate_status(raw.get("status", "pending"))
        cp = Checkpoint(**raw)
        _validate_stage_name(cp.stage)
        return cp

    def approve(self, stage: str, by: str = "user") -> Checkpoint | None:
        cp = self.load(stage)
        if cp is None:
            return None
        cp.approved = True
        cp.approved_by = by
        cp.approved_at = time.time()
        # Approval is consent to run, not proof the handler ran; only an
        # already-completed checkpoint stays completed, an awaiting one
        # becomes pending so the runner executes it next.
        if cp.status in {"awaiting_approval", "awaiting_human"}:
            cp.status = "pending"
        self.save(cp)
        return cp

    def list_stages(self) -> list[str]:
        return sorted(p.stem for p in self.root.glob("*.json"))
