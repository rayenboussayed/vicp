"""Media layer: compositing, effects, audio, captions, encoding and quality control."""

# Optional Skia backend (importable only when skia is installed).
try:
    from .skia_canvas import SkiaCanvas
    from .skia_canvas import skia_available as _skia_available
except ImportError:  # pragma: no cover - skia not installed
    SkiaCanvas = None  # type: ignore[assignment,misc]

    def _skia_available() -> bool:
        return False
