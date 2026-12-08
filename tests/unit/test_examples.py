"""Examples gallery: each script's main() writes its expected files into an out dir."""

from __future__ import annotations

import importlib.util
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"

# Example name -> files it writes into the out dir.
EXPECTED: dict[str, list[str]] = {
    "text_card": ["text_card.svg", "text_card.png"],
    "kinetic_type": [f"frame_{frame:02d}.svg" for frame in range(8)],
    "spectrum": ["spectrum.svg"],
    "film_roundtrip": ["film.html"],
    "waveform": ["waveform.png"],
    "scene_plan": ["scene_plan.json", "scene_contact_sheet.png"],
    "audio_map": ["ffmpeg_filter.txt", "mix.wav"],
    "lottie_frame": [f"lottie_{frame:02d}.svg" for frame in range(8)],
    "preview_frames": ["preview_strip.png"],
}


def _load(name: str) -> ModuleType:
    """Import ``examples/<name>.py`` by path under a private module name."""
    spec = importlib.util.spec_from_file_location(f"examples_{name}", EXAMPLES / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_example_writes_its_outputs(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)  # an example must not depend on the repo as cwd
    main: Callable[[Path | None], None] = _load(name).main
    out_dir = tmp_path / "out"
    main(out_dir)
    for filename in EXPECTED[name]:
        written = out_dir / filename
        assert written.is_file(), f"{name} did not write {filename}"
        assert written.stat().st_size > 0, f"{name} wrote an empty {filename}"
