# Benchmark and measurement scripts

Python 3 with NumPy and Pillow (OpenEXR for the scripts that read EXR references). Every script runs the release build (`out/build/windows-msvc-release`) from the repository root and writes under `out/` (or the folder it's given). Each file's docstring is its usage. None of them may run beside `check.ps1`, ctest or a shader edit (they share the shader folder and the GPU).

| Script | What |
| --- | --- |
| `glass_route.py` | Writes a 24 s camera path through the Backrooms' glass room past its landmarks, checked against the mesh, for `--replay-path` |
| `speckle_ab.py` | One camera, several seeds: seed-to-seed luminance and chroma noise, chroma speckles, and bright outliers (blotches); a chroma heat map (decisions 0202 and 0204) |
| `speck_variants.py` | A walk's seed-to-seed specks and noise under switch variants, optionally on one material's pixels (decision 0214, the ceiling grid) |
| `spike_path.py` | A camera path with a frame-time spike (one frame jumping several ahead) and its control, for the corner streak after a hitch |
| `motion_outliers.py` | Bright outliers and noise at chosen frames of replayed routes over several seeds, for blotches in motion (decision 0204) |
| `reduce.py`, `make_paths.py` | `scripts/benchmark.ps1`'s ledger and its routes (M9, decision 0107) |
| `ab_timing.py` | Back-to-back timing of shader variants, patched as text and restored from their bytes (decisions 0109 to 0111) |
| `flag_ab.py` | The same runner alternating an app flag: the denoiser's passes against control passes |
| `frame_ab.py` | Whole frames (every pass summed) with and without app flags: costs that move between passes |
| `ab_images.py` | Whether a shader change keeps the image: HEAD against the working tree, three seeds on both routes (decisions 0110 and 0111) |
| `sweep.py` | Parameter sweeps scored against references |
| `reflection_score.py` | The metal reflections' harness (`scripts/reflection-check.ps1`) |
| `creases.py`, `clumps.py` | The indirect light's crease blobs and clumps |
| `sparkle.py` | Lone bright pixels on the Backrooms route's carpet in motion (decision 0156) |
| `diamond.py` | The brilliant-cut diamond's and its caustic's noise, flicker, light, and error against the reference, still and in a strafe, for any flags (decisions 0240 and 0241) |
| `sign_pitch.py`, `sign_still.py` | The Lead Crystal sign's metal letters in a pure camera rotation (warped back by its homography) and held still with the still accumulations off: per-frame change on the faces and the bevels (decision 0234) |
| `run_key.py` | A folder key for kept frames: the flags and other inputs, the build, the shader sources and the cooked scene, so a kept run is reused only for the same inputs (the sign scripts) |
| `suzanne_highlights.py` | Suzanne's highlights in the metal room through a short strafe: light against the reference and flicker, moving and still, by variant (decisions 0218 and 0223) |
| `wood.py` | The gymnasium's wood floor on a rocking camera: flicker by region, error and detail against a reference (decisions 0164 to 0166) |
| `gltf_mesh.py` | World-space triangles of a glTF scene, for checking a route against the walls |
