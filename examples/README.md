# Examples

Fourteen small, runnable scripts showing the frame-building pieces of vicp:
SVG scene trees, scene components, keyframe animation, spectrum
visualisation, film.html round-trips, waveform drawing, scene planning with
cross-fades, audio mix plans with panning and ducking, Lottie evaluation,
preview scrubbing, caption presets and exports, speech-like audio announces,
beat-synced intros, animated sine-wave explainers and batch-rendered splash
screens. Each one is plain Python (no MCP server, no models) and writes its
output into `examples/out/`, which is gitignored.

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
| `scene_plan.py` | `scene_graph.plan_scenes` lays three overlapping scenes, `get_scene_info` describes the scene under several times and `render_scenes` cross-fades them through a fake compositor | `scene_plan.json`, `scene_contact_sheet.png` |
| `audio_map.py` | a `MixPlan` with pan/width/offset/rate and `duck_under`, printed as an ffmpeg filter graph and mixed in numpy | `ffmpeg_filter.txt`, `mix.wav` |
| `lottie_frame.py` | a tiny inline Lottie document parsed with `parse_lottie` and drawn frame by frame with `render_frame` | `lottie_00.svg` … `lottie_07.svg` |
| `preview_frames.py` | the `Previewer` over a fake compositor with a four-frame LRU: frames walked, revisited for cache hits, stats printed and saved as one strip | `preview_strip.png` |
| `captions.py` | word-highlight captions for two `CaptionStyle` presets, drawn per frame with `CaptionTrack.active`, plus SRT/VTT/ASS exports and every preset's ASS header | `caption_{clean,karaoke}_NN.svg`, `captions.srt`, `captions.vtt`, `captions.ass`, `caption_style_headers.txt` |
| `audio_announce.py` | a speech-like vowel-formant announce written as WAV, then drawn as a waveform and the loudest frame's spectrum bars | `announce.wav`, `announce_waveform.svg`, `announce_spectrum.svg` |
| `intro.py` | a 120 BPM click track, `detect_beats` + `snap_cuts_to_beats`, and a four-second logo intro sampled from keyframe tracks | `intro_click.wav`, `intro_beats.json`, `intro_NN.svg` |
| `signal_lab.py` | a sine wave explained frame by frame: axes growing in, the curve revealed and labels fading in from keyframe tracks | `signal_lab_NN.svg` |
| `splash.py` | three conference splash screens planned with `plan_batch`, partitioned across workers and rendered by `execute` | `splash_1080x1920.svg`, `splash_1920x1080.svg`, `splash_1080x1080.svg`, `splash_plan.json` |

The scripts are also exercised by `tests/unit/test_examples.py`, which calls
each `main()` with a temporary out dir.
