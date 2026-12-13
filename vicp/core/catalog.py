"""What an agent can use, in one place: effects, sounds, transitions, motions, eases, sources, function kinds, and
a style guide distilled from frame-by-frame measurements of fast animated explainer channels."""

from __future__ import annotations

from typing import Any, get_args

from .cache import cached
from .media.audio import AUDIO_FX, SFX
from .media.fx import EFFECTS
from .sandbox import SIGNATURES
from .schemas import Ease, IdleType, MotionType, TextSource, Timeline, TransitionType

TRANSITIONS = {
    "flash": "1-2 frame white (or 'color') flash at a section change; keep at most 3 per second",
    "light_streak": "a bright diagonal band sweeps across and hides the cut (6-10 frames)",
    "wipe": "a solid colour bar sweeps across in 'direction', covering the cut at its midpoint",
    "whip": "directional motion blur and push: a whip pan",
    "glitch": "displaced slices and a channel split, seeded per frame",
    "zoom_punch": "punch-in zoom of the whole frame that settles back",
    "fade_black": "dip to 'color' and back",
    "circle": "iris closes to 'color' and reopens",
    "pixelate": "mosaic in and out",
    "shake": "camera shake that decays",
}
MOTIONS = {
    "pop": "scale from 0 with overshoot (outBack); the standard entrance, about 6 frames",
    "fade": "opacity",
    "slide_left": "travels in from the right",
    "slide_right": "travels in from the left",
    "slide_up": "rises from below",
    "slide_down": "drops from above",
    "zoom_in": "grows from 60% with a fade",
    "zoom_out": "shrinks from 140% with a fade",
    "spin": "one turn while scaling in",
    "drop": "falls and bounces",
    "wipe_left": "revealed from the right edge",
    "wipe_right": "revealed from the left edge (typewriter feel)",
    "wipe_up": "revealed from the bottom",
    "wipe_down": "revealed from the top",
    "blur": "comes into focus from a blur",
}
MOBJECT_ANIMATIONS = {
    "fade_in": "opacity 0 to 1 (Manim FadeIn)",
    "fade_out": "opacity 1 to 0 (Manim FadeOut)",
    "write": "left-to-right reveal like handwriting (Manim Write)",
    "grow_from_center": "scale from 0 around the anchor (Manim GrowFromCenter)",
    "transform": "interpolate scale/rotation/opacity to a target pose (Manim Transform)",
    "flash": "white brightness pulse peaking mid-way (Manim Flash)",
    "wiggle": "decaying rotation/offset oscillation (Manim Wiggle)",
    "indicate": "scale pulse up and back (Manim Indicate)",
    "grow_from_edge": "wipe reveal anchored at one edge (Manim GrowFromEdge)",
    "move_along_path": "offset along a polyline of frame-fraction points (Manim MoveAlongPath)",
    "rotate": "full turn (or target_rotation) over the window (Manim Rotate)",
    "scale_in_place": "scale to target_scale keeping the anchor (Manim ScaleInPlace)",
    "shift": "offset to the last path point (Manim Shift)",
    "show_passing_flash": "narrow brightness band sweeping across (Manim ShowPassingFlash)",
    "spiral_in": "spiral in from the outside while turning (Manim SpiralIn)",
    "shrink_to_center": "scale down to nothing (Manim ShrinkToCenter)",
    "focus_on": "small scale-up pulse with a glow (Manim FocusOn)",
    "unwrite": "right-to-left erase, the reverse of write (Manim Unwrite)",
    "spin_in": "grow from the anchor while spinning into place (Manim SpinIn)",
    "draw_border_then_fill": "outline wipes in first, approximating the later fill fade (Manim DrawBorderThenFill)",
    "blink": "opacity blinks a few times and settles visible (Manim Blink)",
    "broadcast": "expand outward from the anchor while fading (Manim Broadcast)",
    "grow_from_point": "grow from path[0] instead of the anchor, center when omitted (Manim GrowFromPoint)",
    "fade_transform": "crossfade into the target pose, invisible mid-way (Manim FadeTransform)",
    "fade_in_from_point": "fade in while sliding from path[0] into place (Manim FadeInFromPoint)",
    "fade_out_to_point": "fade out while sliding towards path[0] (Manim FadeOutToPoint)",
    "show_creation_then_fade_out": "wipe in, then fade out (Manim ShowCreationThenFadeOut)",
}
IDLES = {
    "float": "slow vertical float",
    "bounce": "springy bounce",
    "wobble": "small rotation wobble",
    "pulse": "breathing scale",
    "drift": "slow wander",
    "shake": "nervous shake (seeded)",
    "spin": "continuous turn",
    "audio": "bounces with the loudness of an audio asset ('audio'): a talking head or sticker that reacts to voice",
}
SOURCES = {
    "image": "an image asset (PNG with alpha for cut-outs)",
    "svg": "an SVG vector asset rasterized through Skia, fitted to a box (needs the graphics extra)",
    "video": "a video asset, with offset, speed, loop, sound",
    "lottie": "a Lottie .json animation asset, with speed and loop (needs the lottie extra)",
    "color": "full-frame solid colour",
    "gradient": "full-frame multi-stop gradient, optionally turning",
    "text": "styled text: outline, glow, pill, wrapping, typewriter reveal, Arabic/Hebrew shaping",
    "shape": (
        "rect, rounded, circle, ellipse, triangle, star, arrow, line, ring, brace, arc, polygon, grid, cross, "
        "annulus, sector, polar_grid, elbow, polygram, polyline, double_arrow"
    ),
    "math": "a rendered math expression (LaTeX/mathtext subset) with colour and size",
    "path": "an arbitrary vector path from absolute SVG path data (Manim VMobject)",
    "pixel_fx": "a procedural pixel-art effect (fire, rain, snow, sparkles, explosion) full-frame",
    "visualizer": "audio-reactive full-frame bars, spectrum or oscilloscope from an audio asset",
    "chart": "a bar chart with zero baseline or a pie chart, with labels (Manim BarChart)",
    "graph": "a node-link diagram on a ring or grid, with optional directed edges (Manim Graph/DiGraph)",
    "code": "a syntax-highlighted code block with line numbers (Manim Code)",
    "angle": "two rays from a vertex with an arc and a degree label (Manim Angle)",
    "number_line": "a horizontal number line with ticks, labels and dot markers (Manim NumberLine)",
    "table": "a grid of text cells with an optional header row or matrix brackets (Manim Table/Matrix)",
    "number": "an animated number from start to end with decimals, prefix and suffix (Manim DecimalNumber)",
    "plot": "a plotted function curve with axes (Manim Axes.plot) from a safe math expression",
    "shader": "a generative SkSL shader (Skia backend) with uniforms and time; flat colour fallback",
    "particles": "drift, rise, snow, burst or sparkle particles over the whole frame",
}
STYLE_GUIDE = """\
Fast animated explainer grammar (measured frame by frame on reference channels):
- Pace: something moves in at least 60% of frames; a big visual change (cut, wipe, punch-in, full-frame title,
  scene swap) every 0.2-0.6 s at the median, never more than 3-5 s without one. A prop popping into a corner is
  not a big change. Check with quality_check: pace.moving_pct, median_event_gap_s, longest_still_s.
- Frame 0 is the poster: open on a composed frame with the title complete, never black or half-typed text.
- Entrances: pop from scale 0 with overshoot over ~6 frames, then an idle (float, bounce); exits faster (~4).
- Transitions: overlay wipes of 6-10 frames (light_streak, wipe, whip, glitch); a 1-2 frame flash only at section
  changes, never more than 3 flashes per second.
- Kinetic titles: 1-4 huge words with outline or glow, each word its own layer popping in on its spoken word.
- Backgrounds are never flat: moving gradients, particles, footage. Never a bullet list or a static code block.
- Subject on screen almost all the time; props pop in for every noun that matters; cards tilt and cast shadows.
- Presenter (a head image or emoji): an accent for 15-35% of the runtime with a reason per appearance; staged as a
  'sticker' (effect sticker + pop + idle audio) so a neck cut reads as deliberate; never above 2x source pixels.
- Sound: continuous voice, a music bed ducked under it (sfx 'pad' or an asset, role 'music'), whooshes on
  transitions, pops on entrances, impacts on reveals; -14 LUFS integrated (the renderer normalises).
- Text sizes: captions and body at least 4.5% of frame height in 16:9, 3.2% in 9:16; kinetic titles at least 6%
  in 9:16; keep vertical videos clear of the bottom 22% and top 10% (platform UI).
- Every motion must mean something (a noun shown, a word stressed, a section turned); no random jitter to cheat
  the pace numbers.
Workflow: session_create, asset_import (or HTTP PUT for big files), tts or your own voice, stt for word timings,
timeline_save, preview_frame on key frames, render, quality_check, contact_sheet, iterate.
"""


def check_timeline(tl: Timeline) -> None:
    """Validate every effect name and its parameters (the schema alone cannot, the registries are open)."""
    for layer in tl.layers:
        for e in layer.effects:
            EFFECTS.parse(e.name, e.params)
    for track in tl.audio:
        for e in track.effects:
            AUDIO_FX.parse(e.name, e.params)


def asset_refs(tl: Timeline) -> set[str]:
    """Every asset a timeline needs, except fonts (a font may also name an installed family)."""
    refs = {track.asset for track in tl.audio}
    for layer in tl.layers:
        if hasattr(layer.source, "asset"):
            refs.add(layer.source.asset)
        if layer.idle and layer.idle.audio:
            refs.add(layer.idle.audio)
    if tl.captions and isinstance(tl.captions.words, str):
        refs.add(tl.captions.words)
    return refs


def font_refs(tl: Timeline) -> set[str]:
    fonts = {layer.source.font for layer in tl.layers if isinstance(layer.source, TextSource) and layer.source.font}
    if tl.captions and tl.captions.font:
        fonts.add(tl.captions.font)
    return {f for f in fonts if f}


@cached(namespace="catalog")
def catalog(section: str = "all") -> dict[str, Any]:
    sections: dict[str, Any] = {
        "effects": EFFECTS.describe(),
        "audio_effects": AUDIO_FX.describe(),
        "sfx": SFX.describe(),
        "transitions": {name: TRANSITIONS[name] for name in get_args(TransitionType)},
        "motions": {name: MOTIONS[name] for name in get_args(MotionType)},
        "idles": {name: IDLES[name] for name in get_args(IdleType)},
        "mobject_animations": MOBJECT_ANIMATIONS,
        "eases": list(get_args(Ease)),
        "ease_specs": {
            "cubic_bezier": {"x1": "0..1", "y1": "any float (overshoot allowed)", "x2": "0..1", "y2": "any float"},
            "spring": {"mass": ">0", "stiffness": ">0", "damping": ">0", "duration_s": "optional, >0"},
        },
        "sources": SOURCES,
        "function_kinds": SIGNATURES,
        "camera": "timeline-level virtual camera: zoom and pan, optionally keyframed (Manim MovingCameraScene)",
        "style": STYLE_GUIDE,
    }
    return sections if section == "all" else {section: sections[section]}
