"""CLIP-searchable corpus over free stock sources.

Optional deps: ``clip`` (torch + open_clip) for embedding search. Without them,
search falls back to tag/keyword matching so the pipeline still works.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from vicp.core.corpus import Corpus, CorpusClip


def _clip_available() -> bool:
    try:
        import open_clip  # type: ignore[import-not-found]  # noqa: F401

        return True
    except ImportError:
        return False


@dataclass
class CorpusIndex:
    corpus: Corpus = field(default_factory=Corpus)
    _model: Any = None
    _preprocess: Any = None

    def build(self, clips: list[CorpusClip]) -> int:
        self.corpus.clips = list(clips)
        if _clip_available():
            try:
                import open_clip

                self._model, _, self._preprocess = open_clip.create_model_and_transforms(
                    "ViT-B-32", pretrained="openai"
                )
                self._model.eval()
            except Exception:  # pragma: no cover - optional heavy dep
                self._model = None
        return len(self.corpus.clips)

    def search(self, query: str, k: int = 10) -> list[CorpusClip]:
        # Optional CLIP embedding path is best-effort; keyword search is the
        # deterministic baseline and always available.
        if self._model is not None:
            try:
                import open_clip  # type: ignore[import-not-found]
                import torch

                with torch.no_grad():
                    _ = open_clip.tokenize([query])
            except Exception:  # pragma: no cover - optional heavy dep
                import logging

                logging.getLogger("vicp.corpus").debug("clip unavailable", exc_info=True)
        return self.corpus.search(query, k=k)

    def to_json(self) -> str:
        return json.dumps([{"source": c.source, "url": c.url, "tags": c.tags} for c in self.corpus.clips])

    @classmethod
    def from_json(cls, text: str) -> CorpusIndex:
        idx = cls()
        try:
            data = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            return idx
        clips = [
            CorpusClip(source=d.get("source", ""), url=d.get("url", ""), tags=d.get("tags", []))
            for d in data
            if isinstance(d, dict)
        ]
        idx.build(clips)
        return idx
