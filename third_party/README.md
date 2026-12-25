# Vendored third-party code

Only code that vcpkg can't provide in the form we need lives here. Everything else is in `vcpkg.json`. Each entry records its exact upstream version, so it can be refreshed deliberately.

| Folder | Upstream | Version | License | Why vendored |
| --- | --- | --- | --- | --- |
| `imgui_impl_vulkan/` | [ocornut/imgui](https://github.com/ocornut/imgui) `backends/imgui_impl_vulkan.{h,cpp}` | Tag `v1.92.9b-docking`, which must match vcpkg's `imgui` version | MIT (`LICENSE.txt`) | Built with `IMGUI_IMPL_VULKAN_USE_VOLK`; vcpkg's build conflicts with volk (decision 0003) |
| `flip/` | [NVlabs/flip](https://github.com/NVlabs/flip) `src/cpp/FLIP.h` | Commit `b475eb4bf394ab877c42166c9eb0a84a02cc5b14` (v1.7; the repo has no tags) | BSD-3-Clause (`LICENSE`) | Not in vcpkg. Header-only perceptual image comparison for the test suite (M4) |
| `fastnoise/` | [electronicarts/fastnoise](https://github.com/electronicarts/fastnoise) `noise.zip` (textures only, packed into `data/noise/fast_noise.bin` by `tools/noise/pack_fast.py`) | Commit `2cf53e4bb510d07511fe63a312556d2a2e108c70` (2025-01-06; the repo has no tags) | BSD-3-Clause (`LICENSE.txt`) | Not in vcpkg. FAST spatiotemporal blue noise for ReSTIR DI's sampling (M6 step 11, decision 0045); only the license is vendored, the packed texels live in `data/noise/` |
| `gt7/` | Polyphony Digital's GT7 tone mapping sample, [`gt7_tone_mapping.cpp`](https://blog.selfshadow.com/publications/s2025-shading-course/pdi/supplemental/gt7_tone_mapping.cpp) from the SIGGRAPH 2025 Physically Based Shading course | Version 1.0 (2025-08-10, from the file's history); SHA-256 `94df7e7e310b9423ebb5aaaa29416f376ebbae66e0948fb259f8688314b29822` | MIT (in the file's header, copied to `LICENSE.txt`) | Not in vcpkg. Compiled into the GPU tests, unmodified, as the oracle the Slang port (`shaders/core/ToneMapping.slang`) must match (decision 0059); the engine itself doesn't link it |
| `box3d/` | [erincatto/box3d](https://github.com/erincatto/box3d) `src/`, `include/`, `LICENSE` (no samples, tests, benchmark, docs, extern, or CMake files) | Commit `336263320469e5e9febfe18697ab562488f7e97a` (2026-10-27, after v0.1.0) | MIT (`LICENSE`) | vcpkg's port is v0.1.0, 42 commits behind; collision queries for the player controller (decision 0114) |
| `plex-mono/` | [IBM/plex](https://github.com/IBM/plex) `ibm-plex-mono.zip`: `IBMPlexMono-Regular.ttf`, `IBMPlexMono-SemiBold.ttf`, `LICENSE.txt` | Release `@ibm/plex-mono@2.5.0` (2026-06-11); SHA-256 Regular `7c6fbddca4b700be918f5f6183d9bd4464fa427fe435f0b480d77fe2bb8c5a43`, SemiBold `f04d7c488ddf7d1fa99f2574efc3406ea4cbe17bb1af3a1ab960f84d0c96a172` | SIL OFL 1.1 (`LICENSE.txt`) | Not in vcpkg. The UI's font, Dilithium's choice (decision 0119) |
| `ltc-sheen/` | [tizian/ltc-sheen](https://github.com/tizian/ltc-sheen) `fitting/python/data/ltc_table_sheen_volume.cpp`, `LICENSE`; our wrapper `vcpt_sheen_ltc_table.{h,cpp}` beside them | Commit `92624114a8ffc433389256f79a10332e54ba17f6` (the repo has no tags); SHA-256 table `4f441ead09b7003a27c61591f67808fd78acf3adbc8a0c2896045cc167ce37d8` | Apache-2.0 (`LICENSE`) | Not in vcpkg. The fitted LTC table of Zeltner, Burley and Chiang's sheen (2022), the fit to the SGGX fiber volume that Blender Cycles also renders with, for the sheen lobe (M10 step 5, decision 0192) |

Do not edit these files. Local fixes go in a wrapper, or upstream.

## Code ported into this project's own files

Written anew in Slang or C++ from these sources, each cited in a comment above the function. Their licenses are in `ported/`, and `box3d/LICENSE` and `gt7/LICENSE.txt` cover the last two.

| Source | Copyright | License | Where |
| --- | --- | --- | --- |
| [pbrt-v4](https://github.com/mmp/pbrt-v4) | 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys | Apache-2.0 (`ported/apache-2.0`) | `shaders/bsdf`, `shaders/core`, `shaders/passes`, `src/core/Sobol.*`, `src/scene/LightBvh.*`, `src/scene/AliasTable.*`: BSDF, light sampling, and path tracing functions |
| [Blender Cycles](https://github.com/blender/cycles) | 2011-2022 Blender Foundation | Apache-2.0 (`ported/apache-2.0`) | `shaders/bsdf/Sheen.slang`, and `terminatorOffsetAmount` in `shaders/core/Scene.slang` |
| [Khronos PBR Neutral](https://github.com/KhronosGroup/ToneMapping) | 2024 The Khronos Group Inc. | Apache-2.0 (`ported/apache-2.0`) | `pbrNeutralToneMap` in `shaders/core/ToneMapping.slang` |
| [three.js](https://github.com/mrdoob/three.js) r170's AgX, after [Filament](https://github.com/google/filament)'s (Apache-2.0) | 2010-2024 three.js authors | MIT (`ported/three.js`) | `agxToneMap` in `shaders/core/ToneMapping.slang` |
| [Joe and Kuo's Sobol direction numbers](https://web.maths.unsw.edu.au/~fkuo/sobol/) | 2008 Frances Y. Kuo and Stephen Joe | BSD-3-Clause (`ported/joe-kuo`) | The tables in `src/core/Sobol.cpp` and `shaders/core/Sobol.slang` |
| Box3D's `samples/geometric_mover.cpp` | Erin Catto | MIT (`box3d/LICENSE`) | `src/player/PlayerController.cpp` |
| GT7 tone mapping | 2025 Polyphony Digital Inc. | MIT (`gt7/LICENSE.txt`) | `shaders/core/ToneMapping.slang` |
