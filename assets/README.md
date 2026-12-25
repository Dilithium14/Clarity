# Test assets

The Backrooms, the scene in the release download, was modeled by Dilithium; [backrooms/README.txt](backrooms/README.txt) credits its CC0 parts. Where its source files (`assets/backrooms/export`, the `.blend`) aren't included, the tests that cook them are disabled and the scripts that read them don't run.

Decision 0008 covers where the test scenes come from.

## `generated/` (committed)

Written by `tools/scenes/make_test_scenes.py` (Python standard library only); rerun it after changing the script. Everything here is original to this repository.

- **`cornell_box.gltf`:** the Cornell box at the measured dimensions published by the Cornell Program of Computer Graphics ("Cornell Box Data"), in meters.
  - The camera matches the published one: position (278, 273, −800) mm looking along +z, and a 35 mm lens on a 25 mm film, giving a 39.3° vertical field of view.
  - Wall colors are the common RGB approximations of the measured reflectances, also used by Mitsuba's `cbox` scene.
  - The light's emission is that of Mitsuba's `cbox` scene, (17, 12, 4), in cd/m².
- **Fixtures with known answers,** for unit and GPU tests:
  - `alpha_quad.gltf`: an alpha-masked checker quad.
  - `textured_quad.gltf`: every first-version material input and extension, plus extras.
  - `instancing.gltf`: one mesh used by two nodes, one of them animated with step, linear and cubic-spline channels.
  - `skinned_bar.gltf`: a bar with two joints, bending 90°.

## `external/` (git-ignored, never committed)

Fetched by `scripts/fetch-assets.ps1` from [KhronosGroup/glTF-Sample-Assets](https://github.com/KhronosGroup/glTF-Sample-Assets) at commit `f36bfdabd1031c3cf6689a50570b8cdf3678b49c`. Each file is checked against its git blob hash.

| Asset | Folder | License and credit |
| --- | --- | --- |
| Sponza, the test interior | `external/khronos/Sponza/` | `LicenseRef-CRYENGINE-Agreement`, © Crytek. Original model by Marko Dabrovic (2002), enhanced by Frank Meinl (2010); PBR textures by Alexandre Pestana. May not be redistributed, so it isn't committed. |
| Fox, the skinned character | `external/khronos/Fox/` | Model CC0 1.0 by PixelMannen; rigging and animation CC-BY 4.0 by tomkranis; glTF conversion CC-BY 4.0 by @AsoboStudio and @scurest. |
