# Testing: the fast tier and the other suites

This file holds the detail behind the tests: what each ctest entry covers, the flags, and the timings.

## The fast tier (`./scripts/check.ps1`)

Run once per batch of changes, when the batch closes. It needs PowerShell 7 (`pwsh`); `build.ps1` also runs in Windows PowerShell 5.1.

- It builds `windows-msvc-debug`, `windows-clang-debug`, and `windows-msvc-release` (any warning fails) and runs ctest, 8 entries at a time (decision 0093). The debug presets run the unit tests, the validation-clean smoke runs in both sync modes, and a check that failures exit instead of opening dialogs. `windows-msvc-release` runs the GPU tests (label `gpu`, twenty-nine entries, `gpu_determinism`, `gpu_layer_lists`, `gpu_confidence`, `gpu_replacement`, `gpu_cache_training`, `gpu_dispersed_caustics`, `gpu_realtime`, and `gpu_motion` among them, and the catch-all `gpu`, plus the scene entries `gpu_sponza`, `gpu_fox`, `gpu_backrooms`, `gpu_metal_room`, `gpu_wood_floor`, `gpu_dark_room`, `gpu_diamond_bay`, and the four `gpu_flicker_*`), once: validation, `VCPT_ASSERT`, and the runners' NaN checks stay on in release. The other tests labeled `assets` (Sponza, Fox cooks, and smoke runs) run under `windows-msvc-debug` only.
- GPU entries declare VRAM and whole-scene costs as ctest resources (decision 0103), so an entry that loads a whole scene goes on the list at the end of `tests/CMakeLists.txt`. A new GPU test goes into an entry by its file or name filter; `./scripts/gpu-test-partition.ps1` checks that every GPU test case runs in exactly one entry.
- It runs clang-format over `src/`, `tools/`, and `tests/`, and clang-tidy (in the background during the tests, on half the cores at idle priority) over the units that differ from `origin/main` or include a changed header (all of them when `.clang-tidy`, `CMakePresets.json`, a `cmake/*.cmake` file, or the top-level CMakeLists.txt changed; a subdirectory's CMakeLists.txt adds the units below it).
- It prints a pass/fail table and exits nonzero on any failure. Full logs go to `out/check/`.

- The GPU tests compile their shaders without debug info. Set `VCPT_SHADER_DEBUG_INFO` for a run whose validation messages should name source lines (the app: `--shader-debug-info`); Slang then takes minutes over the largest shaders.

### Flags

- `-NoWindow` skips the windowed smoke test in a session without a desktop.
- `-AllPresets` adds the clang release and ASan builds, and runs every test (the GPU and asset tests among them) on every preset and clang-tidy on every unit. There each preset runs its GPU tests in a second ctest run, 4 at a time (eight at once tripped the slower builds' hang guards), and `gpu_sponza` and `gpu_backrooms` in a third (beside them the catch-all `gpu` entry tripped its guard in `windows-msvc-debug`). It takes about 85 minutes.
- `-Resume` skips the tests of each preset that passed in an earlier run of the same working tree and test selection (recorded in `out/check/resume.json` by every run), so a stopped or failed `-AllPresets` run can finish across sittings; builds, clang-format, and clang-tidy still run, and the table shows each skipped preset as `kept`.
- `-FullTidy` runs clang-tidy on every unit alone.

### Timings

A typical task's run took about 6.5 minutes when decision 0093 set this split (from 14 to 17.6 when both debug presets ran the GPU tests). With today's GPU entries it takes 14.5 to 16.4 minutes (November 2026): the release GPU run about 14 of them, the debug test runs about 2 minutes and 40 s together (decision 0031: compiled shaders cached in `out/shader-cache`, parallel ctest, asset cooks only when stale). clang-tidy runs alongside on half the cores at idle priority and is now the longest step when many units changed (67 units took about 6 minutes); over every unit it takes about 5.7 minutes alone. Delete `out/shader-cache` if a shader result ever looks stale; the next run rebuilds it.

## Not in the fast tier

- The Mitsuba cross-validation (label `image`, milestones).
- The frame under GPU-assisted validation (label `gpuav`, decision 0179: milestones or on demand, `ctest --preset windows-msvc-release -L gpuav`, about 10 minutes after a shader change).
- The asset readers' fuzzers (`tests/fuzz/fuzz.ps1`).
- The ghosting suite (label `ghosting`, decision 0060: nightly or on demand, `ctest --preset windows-msvc-release -L ghosting`; references cached in `out/ghosting-cache`, 79 minutes cold on 2026-12-02, 14 minutes for all 15 scenarios warm).
