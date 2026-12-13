# TODO

Active work plan. Shipped history lives in `CHANGELOG.md`, `LESSON.md` and the git log.

## Open gaps

- [ ] Repo-wide 100% branch coverage for optional-dependency paths (skia/torch/clip/lottie) in CI.
  - [ ] Local runs already reach 100% when skia/bpy are importable; CI needs the same system libraries and fonts.

## Blocked / out of scope (documented in docs/feature-parity-matrix.md)

- [~] Manim imperative scene engine (updaters, `always_redraw`): the declarative `Scene` subset is cloned.
- [-] Remotion TS shot compositions: the TS runtime is excluded by the Python-only objective.
- [-] fframes Rust/Skia GPU renderer: replaced by the Python Skia backend by design.
- [-] react-three-rapier: web-only 3D physics for React Three Fiber.
- [-] OTIO `.drt`: no library/format support exists; FCP7 XML and OTIO JSON cover Resolve.
- [-] Host-clock pinning and community sharing (OpenFilm): a web service, not a render feature.

## Notes

- Python 3.13; `.venv` with the dev/stt/nle/blender/graphics/analysis/lottie extras.
- `LD_LIBRARY_PATH=~/.cache/vicp-glibs/usr/lib/x86_64-linux-gnu` for skia/bpy imports. The prefix is
  rebuildable from Debian packages; `/tmp` is not stable in this shared container (see `LESSON.md`).
- Quality order: `ruff check` + `ruff format --check` -> `mypy` -> `vulture` -> `deptry` ->
  `lint-imports` -> `pytest -q --cov -m "not models"` (100% line+branch).
