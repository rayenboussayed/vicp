"""Project scaffolding (fframes #51/#52): create and list ready-to-run video projects.

``create_project`` writes a project folder with ``project.json`` (the marker the
dashboard library reads), a ``media/`` drop folder, an empty ``film.html`` stage and
a README; ``list_projects`` scans a root for those projects. Reuses the shared
Timeline/film.html helpers and the library scanner instead of its own formats.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from vicp import __version__
from vicp.core.film_html import timeline_to_film_html
from vicp.core.library_view import scan_library, sort_by_recent, to_dict
from vicp.core.pipelines.manifest import PipelineManifest, load_manifest
from vicp.core.project_scan import scan_project
from vicp.core.schemas import Timeline

DEFAULT_PIPELINE = "talking_head"
DEFAULT_FPS = 30
DEFAULT_DURATION_S = 10
PORTRAIT = (1080, 1920)
LANDSCAPE = (1920, 1080)
# Platform profiles that only make sense on a vertical feed (and the opposite).
_VERTICAL_PROFILES = frozenset({"youtube_shorts", "instagram_reels", "tiktok"})
_LANDSCAPE_PROFILES = frozenset({"youtube_1080p", "cinematic"})


class ScaffoldError(Exception):
    """A user-facing scaffolding problem: the CLI prints it and exits 2."""


@dataclass(frozen=True)
class ScaffoldedProject:
    """A project written by :func:`create_project`."""

    path: Path
    name: str
    pipeline: str
    width: int
    height: int
    files: tuple[Path, ...]


def pipeline_defs_dir() -> Path:
    """The ``pipeline_defs`` manifest directory of this checkout."""
    return Path(__file__).resolve().parents[2] / "pipeline_defs"


def available_pipelines() -> list[str]:
    """Names of the pipeline manifests found on disk, sorted."""
    root = pipeline_defs_dir()
    return sorted(p.stem for p in root.glob("*.yaml")) if root.is_dir() else []


def load_pipeline(name: str) -> PipelineManifest:
    """Load the manifest for ``name``; raise :class:`ScaffoldError` when it does not exist."""
    path = pipeline_defs_dir() / f"{name}.yaml"
    if not path.is_file():
        names = ", ".join(available_pipelines()) or "none"
        raise ScaffoldError(f"unknown pipeline {name!r} (available: {names})")
    return load_manifest(path)


def frame_size(manifest: PipelineManifest | None, pipeline: str) -> tuple[int, int]:
    """Canvas ``(width, height)`` for a pipeline, taking the manifest's platforms as a hint.

    A manifest whose profiles are all vertical (Shorts, Reels, TikTok) gets a
    portrait stage; ``talking_head`` defaults to portrait as well, every other
    pipeline to landscape 1080p.
    """
    profiles = set(manifest.platform_profiles) if manifest is not None else set()
    if profiles & _VERTICAL_PROFILES and not profiles & _LANDSCAPE_PROFILES:
        return PORTRAIT
    return PORTRAIT if pipeline == DEFAULT_PIPELINE else LANDSCAPE


def _write(path: Path, text: str) -> Path:
    """Write ``text`` to ``path`` (creating parents) and return the path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _readme(name: str, pipeline: str, width: int, height: int, path: Path) -> str:
    """The project README: layout, then how to serve it and run the pipeline over the API."""
    return f"""# {name}

A vicp video project (pipeline: `{pipeline}`, canvas {width}x{height}).

## Layout

| Path | What it is |
| --- | --- |
| `film.html` | The film: one stage, a `<section>` per track, clips as media elements; open it in a browser. |
| `project.json` | Metadata (`name`, `pipeline`, `version`, `status`) read by `vicp projects` and the library. |
| `media/` | Source footage, audio and images go here (kept in git by `.gitkeep`). |
| `checkpoints/` | Created by the pipeline runner: one JSON checkpoint per stage as the run advances. |

## Run the server

```bash
export VICP_TOKEN=$(vicp token)     # or reuse your own token
vicp serve --host 127.0.0.1 --port 8765
```

The dashboard is at <http://127.0.0.1:8765/> and the MCP endpoint is served by the same app.

## Run the pipeline over the API

From the vicp checkout, so `pipeline_defs/` resolves:

```bash
curl -s http://127.0.0.1:8765/api/pipeline/list \\
  -H "Authorization: Bearer $VICP_TOKEN"

curl -s -X POST http://127.0.0.1:8765/api/pipeline/run \\
  -H "Authorization: Bearer $VICP_TOKEN" \\
  -H "Content-Type: application/json" \\
  -d '{{
        "manifest_path": "pipeline_defs/{pipeline}.yaml",
        "project_dir": "{path}",
        "topic": "your topic",
        "pipeline": "{pipeline}"
      }}'
```

`project_dir` is the checkpoint store root, so this project's folder collects the run state.
`approve_gates` defaults to `true`; set it to `false` to stop at every human gate. The endpoint
runs with a 10 USD budget in `CAP` mode.

## List projects

```bash
vicp projects .        # this project, with status and updated time
vicp projects ~/videos # every project under a root
```
"""


def create_project(
    directory: str | Path, *, pipeline: str = DEFAULT_PIPELINE, force: bool = False
) -> ScaffoldedProject:
    """Create a ready-to-run vicp project in ``directory``.

    Writes ``project.json``, ``film.html`` (an empty Timeline stage sized for the
    pipeline), ``README.md`` and ``media/.gitkeep``. A non-empty directory is
    refused unless ``force`` is set; with ``force`` only the scaffold files are
    replaced, other files are kept.

    Raises:
        ScaffoldError: the path is a file, the directory is non-empty, or the pipeline is unknown.
    """
    path = Path(directory).expanduser().resolve()
    if path.exists() and not path.is_dir():
        raise ScaffoldError(f"not a directory: {path}")
    if path.is_dir() and any(path.iterdir()) and not force:
        raise ScaffoldError(f"refusing to overwrite non-empty directory: {path} (use --force)")
    manifest = load_pipeline(pipeline)
    width, height = frame_size(manifest, pipeline)
    name = path.name or "project"
    timeline = Timeline(fps=DEFAULT_FPS, width=width, height=height, duration_f=DEFAULT_FPS * DEFAULT_DURATION_S)
    meta = {
        "name": name,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "pipeline": pipeline,
        "version": __version__,
        "status": "created",
    }
    files = (
        _write(path / "project.json", json.dumps(meta, indent=2) + "\n"),
        _write(path / "film.html", timeline_to_film_html(timeline, title=name)),
        _write(path / "README.md", _readme(name, pipeline, width, height, path)),
        _write(path / "media" / ".gitkeep", ""),
    )
    return ScaffoldedProject(path=path, name=name, pipeline=pipeline, width=width, height=height, files=files)


def list_projects(root: str | Path = ".") -> list[dict[str, Any]]:
    """Projects under ``root``, most recently updated first, each with its file count."""
    entries = sort_by_recent(scan_library(str(root)))
    rows = to_dict(entries)
    for row, entry in zip(rows, entries, strict=True):
        row["files"] = len(scan_project(entry.path).files)
    return rows
