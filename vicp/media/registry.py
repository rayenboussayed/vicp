"""A tiny registry pattern shared by video effects, audio effects and sound effects.

Each entry is a plain function whose parameter named ``p`` is annotated with a pydantic model. That one
model validates the AI's input, documents the entry (its JSON schema is published by the catalog tool) and
gives the function typed, defaulted values.
"""

from __future__ import annotations

import difflib
import inspect
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, get_type_hints

from pydantic import BaseModel


@dataclass(frozen=True, slots=True)
class Entry:
    name: str
    params: type[BaseModel]
    fn: Callable[..., Any]
    doc: str
    engine: str


class Registry:
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self.entries: dict[str, Entry] = {}

    def register(self, engine: str = "numpy") -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
            params = get_type_hints(fn)["p"]
            self.entries[fn.__name__] = Entry(fn.__name__, params, fn, inspect.getdoc(fn) or "", engine)
            return fn

        return deco

    def parse(self, name: str, params: dict[str, Any]) -> tuple[Entry, BaseModel]:
        """Look up an entry and validate its parameters; unknown names get a did-you-mean hint."""
        entry = self.entries.get(name)
        if entry is None:
            close = difflib.get_close_matches(name, self.entries, n=3)
            hint = f" Did you mean {', '.join(close)}?" if close else ""
            raise ValueError(f"unknown {self.kind} {name!r}.{hint}")
        return entry, entry.params.model_validate(params)

    def describe(self) -> list[dict[str, Any]]:
        return [
            {"name": e.name, "doc": e.doc, "engine": e.engine, "params": e.params.model_json_schema()}
            for e in self.entries.values()
        ]
