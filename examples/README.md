# Examples

Five small, runnable scripts showing the frame-building pieces of vicp: SVG
scene trees, scene components, keyframe animation, spectrum visualisation,
film.html round-trips and waveform drawing. Each one is plain Python (no MCP
server, no models) and writes its output into `examples/out/`, which is
gitignored.

Run any of them from the repository root:

```bash
python examples/text_card.py
```

Every script exposes `main(out_dir: Path | None = None)`, so you can also send
the output somewhere else:

```bash
python -c "from pathlib import Path; from examples.text_card import main; main(Path('/tmp/demo'))"
```

| Script | What it shows | Output |
| --- | --- | --- |
| `text_card.py` | `scene_components.text_card` builds a title card, `svg_scene.render` serialises it and `svg_raster.rasterize_svg` rasterises the same markup | `text_card.svg`, `text_card.png` |
| `kinetic_type.py` | a `KeyframeTrack` eased with `animate`, read as a seamless loop with `animate_loop`, one SVG per sampled frame | `frame_00.svg` … `frame_07.svg` |
| `spectrum.py` | a synthesised A-major chord through `spectrum_bands`, `frames` and `to_svg` | `spectrum.svg` |
| `film_roundtrip.py` | a `Timeline` exported with `timeline_to_film_html`, summarised with `parse_film_html`, imported back with `film_to_timeline` and validated | `film.html` |
| `waveform.py` | a decaying two-tone signal drawn by `audio_analysis.waveform_png` | `waveform.png` |

The scripts are also exercised by `tests/unit/test_examples.py`, which calls
each `main()` with a temporary out dir.
