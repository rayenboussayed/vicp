"""Persistence for local AI model overrides (dashboard)."""

from __future__ import annotations

import json
from pathlib import Path

from vicp.core.local_ai import LocalAI


class LocalAIStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_text("{}", encoding="utf-8")

    def read(self) -> dict[str, str]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def set(self, capability: str, model_id: str) -> None:
        data = self.read()
        data[capability] = model_id
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def clear(self, capability: str) -> None:
        data = self.read()
        data.pop(capability, None)
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def build(self, tier: str | None = None) -> LocalAI:
        return LocalAI(overrides=self.read(), tier=tier)
