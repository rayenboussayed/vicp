# Lessons

Durable, transferable lessons from working on vicp.

## 2026-12-22 - Open Pillow CVE with no fix release yet

- **When / trigger:** `pip-audit` flagged `pillow 13.0.0` with `CVE-2026-137940`
  (GHSA-rr9w-vmjp-9cg9: ImageMath `INT32_MIN / -1` hardware exception on mode-I
  images from crafted TIFFs).
- **Why it matters:** a red security gate must be triaged, never silently kept.
- **What to solve:** decide exposure and make the fix land automatically.
- **Investigation:**
  1. `pip index versions pillow`: 13.0.0 is the latest and the advisory lists no
     fix version yet.
  2. `grep ImageMath vicp/`: no matches - the vulnerable API is never called by vicp.
- **Root cause:** a dependency advisory without a patched release.
- **Solution:** keep `pillow>=13.0.0,<14` so the fixed 13.x installs on the next
  bump; re-run `pip-audit` after every dependency update.
- **Verification:** `pip-audit` reports exactly this one finding; OSV API gives the details.
- **Prevention:** dependency bumps always include `pip-audit`, and an unfixed CVE
  is recorded here with its exposure assessment instead of being ignored.
- **Resources:** GHSA-rr9w-vmjp-9cg9 (api.osv.dev).

## 2026-12-20 - Shared-container load turns timing and budget tests red

- **When / trigger:** full gates reaching 100% coverage but failing on the same handful of tests
  whenever other projects build in the shared container (load average 20-260).
- **Why it matters:** each false failure costs a 1-2.5 h gate re-run and tempts weakening a gate;
  telling a real regression from contention needs evidence, not guessing.
- **What to solve:** recognise the class, verify every suspect in isolation at low load, and never
  change the test or the budget to make it pass.
- **Investigation:**
  1. Checked `/proc/loadavg` at failure time: 21-266 while unrelated Rust/Node builds ran.
  2. Ran each failing test alone; all passed once load dropped below ~4 (the perf budget
     passed at load 0.79; the podcast pipeline failed with `ffmpeg timed out`, the precompose
     case with ffprobe's 30 s timeout returning `{}`, the runtime test on its sub-second
     re-read window).
- **Root cause:** throughput budgets and sub-second timing assumptions assume an idle machine.
- **Solution:** isolate-verify; a gate is accepted only with 100% coverage and every failure either
  passing in isolation or fixed for real.
- **Load-sensitive set so far** (re-verify, never suppress):
  `tests/perf/test_budgets.py::test_store_and_hashing_throughput`,
  `tests/integration/test_mcp_phase3_tools.py::test_stt_and_blender_tools_fail_cleanly_without_engines`,
  `tests/integration/test_podcast_pipeline.py::test_podcast_pipeline_runs`,
  `tests/unit/test_precompose.py::test_inspect_media_happy_path_real_clip`,
  `tests/unit/test_service.py::test_runtime_is_shared_through_the_store`,
  `tests/e2e/test_http_server.py` (fixture),
  `tests/e2e/test_core_modules.py::test_render_endpoint_renders_and_downloads`.
- **Prevention:** triage a red gate by load first; keep this list current; a failing test that
  passes in isolation is still re-run inside the next gate.
- **Resources:** gates `covrun224`-`covrun232`.

## 2026-12-19 - Appended test checks landed in the wrong test

- **When / trigger:** the full gate failed in `test_document_tools` with
  `NotFoundError: asset 'tone.wav' not found`, although the targeted run of the
  intended test (`test_tools_end_to_end`) had passed.
- **Why it matters:** checks silently tested nothing (or the wrong fixture), and
  only the slow full gate exposed it - three increments later.
- **What to solve:** append into the right test reliably, and verify with the
  whole file, not one test id.
- **Investigation:**
  1. `grep -n` in the gate log showed the failure came from
     `video_analysis_brief`, a call added in the latest increment.
  2. `grep -n` of the test file showed the call at line 246 inside
     `test_document_tools`, not `test_tools_end_to_end`.
  3. Root cause: the append anchored on a line
     (`assert (await call(c, "document_list", ...))["result"] == []`) that occurs in
     several tests; the first match won, and each later increment anchored on the
     previous increment's misplaced line, so the whole block drifted together.
- **Root cause:** non-unique anchor + targeted runs limited to the intended test.
- **Solution:** moved the block into `test_tools_end_to_end` (which owns the media
  assets) and ran the entire `test_mcp_server.py`.
- **Verification:** `pytest tests/unit/test_mcp_server.py` green; full gate re-run.
- **Prevention:** when appending to a shared test file, make the anchor unique
  (include surrounding context) and run the whole file before the gate. Even a
  "unique" anchor can match the wrong test twice; verify placement
  programmatically (assert the block sits between the intended function
  definitions).
- **Resources:** gate log `covrun230`, `tests/unit/test_mcp_server.py`.
- **Related / supersedes:** none.

## 2026-12-21 - Gate logs belong in `~/.cache`, not `/tmp`

- **When / trigger:** three full coverage gates (`covrun242`, `covrun244`, `covrun246`) were killed by
  container restarts and their logs in `/tmp/opencode` were erased with the filesystem, losing the
  failure summary each time.
- **Why it matters:** a gate costs 10 min-2.5 h; losing its log forces a blind rerun and hides which
  tests failed.
- **What to solve:** keep long-run evidence on a persisted volume.
- **Investigation:** `~/.cache` survives restarts (it is where `vicp-glibs` had to be rebuilt from
  Debian packages before); `/tmp` does not.
- **Root cause:** `/tmp` is container-local and wiped on restart.
- **Solution:** write gate output (and `COVERAGE_FILE`) under `~/.cache/vicp-gate/` and smoke scripts
  under `~/.cache/vicp-smoke/`.
- **Verification:** `covrun247` runs from `~/.cache/vicp-gate/covrun247.txt`.
- **Prevention:** never keep long-run logs or reusable scripts only in `/tmp`.
- **Resources:** `LESSON.md` 2026-12-13 entry.
- **Related / supersedes:** extends the 2026-12-13 `/tmp` volatility lesson.

## 2026-12-13 - Shared container `/tmp` is volatile

- **When / trigger:** a full pytest run vanished mid-flight and `/tmp/opencode`
  (test logs, venvs, extracted shared libraries) was empty; skia/bpy imports
  then failed with missing `libEGL.so.1` / `libSM.so.6`.
- **Why it matters:** a wiped `/tmp` looks like a code regression (six failing
  tests, coverage dropped to 97%) but is an environment artifact; mistaking it
  for one wastes a debugging round.
- **What to solve:** keep reproducible state out of `/tmp` and rebuild it on
  demand instead of trusting it across turns.
- **Investigation:**
  1. `ls /tmp/opencode` showed only fresh directories, and the pytest process
     was gone.
  2. `ldd` on the skia extension reported the missing system libraries.
  3. Extracting the Debian packages into `/tmp/opencode/glibs` restored both
     `import skia` and `import bpy`.
- **Root cause:** another agent session shares this container, and `/tmp`
  cleanup removed the directory between turns.
- **Solution:** re-download the needed Debian packages with a writable apt
  state (`apt-get -o Dir::State::lists=/tmp/opencode/apt/lists ...`) and extract
  them into `/tmp/opencode/glibs`; export `LD_LIBRARY_PATH` for tests.
- **Verification:** `python -c "import skia, bpy"` succeeds after extraction.
- **Prevention:** treat `/tmp` content as disposable, never rely on it across
  turns, and check imports before blaming code.
- **Resources:** `/etc/opencode/AGENTS.md` (DinD and workspace notes).
- **Related / supersedes:** none.

## 2026-12-13 - Rebuildable state belongs in `~/.cache`, not `/tmp`

- **When / trigger:** `/tmp` was wiped a third time mid-run; later a container
  restart left only Liberation fonts, so Arabic/Hebrew text tests failed with
  `no installed font covers ...` and skia tests failed with missing `libEGL`.
- **Why it matters:** each wipe looks like a regression (failures plus a
  coverage drop), and re-downloading libraries every turn burns the loop.
- **What to solve:** keep rebuildable artifacts on a persisted path and make
  the restore a one-liner.
- **Investigation:**
  1. `ls /tmp/opencode` was empty again while the repo was intact.
  2. Re-extracting the Debian packages fixed skia/bpy imports.
  3. Remaining text failures showed `fc-list` with 12 fonts and no Arabic
     coverage; after adding Noto Arabic a mixed-script test failed because
     `find_font` prefers Noto and `NotoSansArabic-Bold` lacks Latin glyphs.
- **Root cause:** `/tmp` is shared and disposable; the recreated image lacked
  the DejaVu font set the tests expect.
- **Solution:** keep the apt lists, downloaded `.deb`s and extracted libraries
  under `~/.cache/vicp-{apt,debs,glibs}`; install DejaVu into
  `~/.local/share/fonts` for the session; export
  `LD_LIBRARY_PATH=~/.cache/vicp-glibs/usr/lib/x86_64-linux-gnu`.
- **Verification:** `import skia, bpy` succeeds and the five affected tests
  pass.
- **Prevention:** before diagnosing test failures, check imports and
  `fc-list` coverage; ask the user to add missing system packages (`fonts-dejavu-core`,
  `fonts-noto-core`) to `PACKAGES` for a permanent fix.
- **Related / supersedes:** supersedes the earlier `/tmp` entry for the
  library location.

## 2026-12-14 - Keep working in a worktree while the suite runs

- **When / trigger:** every full gate takes many minutes, and the loop asks for
  continuous progress meanwhile.
- **Why it matters:** editing `vicp/` while pytest imports modules lazily makes the
  run measure a moving target (half old code, half new), so its result proves nothing.
- **What to solve:** keep making verified progress without poisoning the run.
- **Solution:** `git worktree add ~/.cache/vicp-worktrees/<name> -b <name>`, implement
  and test the chunk there, then merge once the gate reports. Test-file edits in the
  main tree are safe because pytest collects test modules once at start.
- **Prevention:** never edit measured source while a suite is running; use a worktree
  or wait for the summary.

## 2026-12-15 - `model_fields_set` validators break dump round-trips

- **When / trigger:** rejecting an explicit `kind` on grouped animations via
  `"kind" in self.model_fields_set` passed the new unit test, then failed 11
  shot-sequence tests in the full gate (coverage 99.84%).
- **Why it matters:** `model_dump()` always emits every field, so any validator
  keyed on "was this passed explicitly?" fires on reload of perfectly valid
  stored timelines - the failure surfaces far from the change (rescaling,
  timeline reads), not in the validator's own test.
- **What to solve:** reject meaningless input without making stored data unloadable.
- **Investigation:**
  1. The gate log showed the new error inside `compose_sequence` -> `_rescale`,
     which round-trips shots through dump/validate.
  2. The dump of a group always contains `"kind": "fade_in"` (the default), so
     fields-set logic cannot distinguish "caller meant it" from "serializer wrote it".
- **Root cause:** explicitness is not preserved by serialization; only values are.
- **Solution:** compare the value to the default (`kind != "fade_in"`) and raise
  only then - non-default kinds are exactly the ones that would be silently ignored.
- **Verification:** the 22 previously failing tests pass; added a dump/validate
  round-trip assertion next to the rejection test.
- **Prevention:** any "reject if set" validator on a serializable model must be
  tested through `model_validate(model_dump())`, not only through constructors.
- **Resources:** `vicp/core/schemas.py` `MobjectAnimation._check`; gate `covrun172`.
- **Related / supersedes:** none.

## 2026-12-16 - A coverage job needs every optional extra installed

- **When / trigger:** the optional-deps CI job enforced `--cov-fail-under=100` but installed only
  part of the extras; a venv built with exactly the job's extras measured 98.29% (263 missed statements).
- **Why it matters:** a coverage gate that can never pass trains everyone to ignore it, and the gap
  is invisible locally where the full environment is installed.
- **What to solve:** make the job's environment match the gate it enforces.
- **Investigation:**
  1. Created a venv with exactly the job's extra list and ran the same pytest command with coverage.
  2. The per-file report pointed at `blender_worker.py`/`blender.py` (bpy) for ~200 of the misses;
     the rest were ordinary lines (parallel coverage data loss under load) or perf flakes.
  3. Added the `blender` extra plus bpy's system libraries (mirroring the Dockerfile) and reran.
- **Root cause:** the job's extra list lagged behind the code's optional engines; skipped tests leave
  guarded source lines unexecuted, so no amount of retrying can reach 100%.
- **Solution:** install `blender` (and its system libraries) in the optional-deps job.
- **Verification:** the mimic run reported `TOTAL 17926 0 4710 0 100%`; only
  `test_store_and_hashing_throughput` failed at load 20+ (it passes at low load; the budget is 6 s and
  the measured 9.19 s is host contention, not code).
- **Prevention:** when a new optional engine lands, add its extra to the coverage job (or exclude its
  guard with consent); never lower `--cov-fail-under`.
- **Resources:** `.github/workflows/ci.yml`; the mimic log.
- **Related / supersedes:** the 2026-12-13 `/tmp` volatility lesson (reruns were lost to restarts).
