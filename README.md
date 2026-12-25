# Clarity Renderer

[![Download](https://img.shields.io/badge/Download-Windows-7C34BC?style=for-the-badge)](https://github.com/Dilithium14/Clarity/releases/latest)
[![Ko-fi](https://img.shields.io/badge/Support_me-Ko--fi-C4302C?style=for-the-badge&logo=kofi&logoColor=white)](https://ko-fi.com/dilithium)

Clarity Renderer (or just Clarity) is a real-time path tracer built with C++, Vulkan, and Slang, tested against a native reference path tracer. Clarity is geared towards interior scenes, and hosts a variety of material features. Clarity supports IOR and Abbe values for glass, as well as thin wall support. Abbe values alongside IOR means real-time dispersion, a standout feature of Clarity that I'm proud of. Mirrors add almost no noise or ghosting of their own, thanks to the predictable and simple math behind bouncing rays off perfectly smooth surfaces. Glass casts caustics, but the clarity (pun intended) of the caustics is being worked on. The more standard features include all the usual stuff (albedo, metallic, roughness, normal maps, emissive maps), but also clear coat, sheen, glass tint, and cutout/partial transparency. The reference path tracer is included here, and was tested against Mitsuba 3. The reference path tracer's accuracy carries over to the real-time path tracer, with only small, measured differences, as it was tested against the reference path tracer extensively. Currently it has not been tested on an AMD or Intel GPU. It uses standard Vulkan throughout, so AMD and Intel should work. If you have an AMD or Intel GPU and are willing, please open an issue if you find anything (more details in the contributing section). I have been working on this project for months, and it's my pleasure to release it under the MIT license to the world for whatever they want to use it for. For a more in-depth view of the features of Clarity, as well as where it's headed, scroll down.

## Gallery:

Screenshots of the Sponza and Backrooms scenes at 2560x1440. All images are taken with the real-time path tracer unless stated otherwise.

![Sponza's courtyard, with colored curtains and banners](https://github.com/user-attachments/assets/b11435e8-d023-41d4-b624-c309f987ffa1)

|Diamond|Calabi-Yau Manifold|
|-|-|
|![A cut diamond with small rainbow glints](https://github.com/user-attachments/assets/96c329fb-5e10-4c48-9ed9-2ed935bd80d9)|![A folded surface of brushed metal](https://github.com/user-attachments/assets/f0a0a17b-1865-43be-ba5c-75f23699daba)|

|Metal|Clear Coat|
|-|-|
|![A mirror sphere, a polished monkey head, and a rough metal cube](https://github.com/user-attachments/assets/5765aa20-1fb4-4ba3-8b6a-f443a6549d82)|![A dark red sphere, monkey head, and cube with a clear coat](https://github.com/user-attachments/assets/1663d3ae-627e-449a-8eea-7d52f44bc801)|

|Glass|The Lobby|
|-|-|
|![A green-tinted glass cube and sphere under a label](https://github.com/user-attachments/assets/c417aa65-e2dc-4ca9-b496-1251b15c3902)|![A wallpapered room lit by ceiling lights](https://github.com/user-attachments/assets/f44e095f-ec78-47b9-a779-ad6b522dc592)|

The same view in real time and from the reference path tracer:

|Real-Time|Reference (1,024 samples per pixel)|
|-|-|
|![A gym with a wood floor and a wall mirror, in real time](https://github.com/user-attachments/assets/0201513b-75a2-41a5-8711-0cbe15a7f59f)|![The same gym from the reference path tracer](https://github.com/user-attachments/assets/acf1fdd4-5b92-4098-812f-f46a5adbee08)|

## AI Disclosure:

I want to be straightforward and upfront, **I used Opus 5.5 and 5.6 (high, xhigh, and max effort) to help me develop Clarity's code.** No generative AI was used, I am strictly against generated visual or auditory assets, however LLMs are now skilled enough to write quality code when extensively reviewed and tested. All AI-assisted code has been reviewed and checked by me thoroughly for logic errors, memory leaks and more with dedicated validation scripts written to ensure code quality. Code that determines game feel (how the players will interact with the game and its mechanics) should be human written in my opinion. However, more structural/technical systems such as renderers and save/load systems can benefit greatly from AI assisted programming.

## Features:

* A reference path tracer that accumulates the exact image, validated against Mitsuba 3 on a set of test scenes.
* A real-time path tracer (tested against reference path tracer):

  * Accurate motion vectors (includes skinned meshes/skeletal animation).
  * ReSTIR DI
  * ReSTIR GI
  * A hash-grid radiance cache for indirect light.
  * Primary surface replacement (mirrors and glass).
  * A denoiser with worldspace reprojection. Temporal reuse is checked against each surface's real position.
  * Post Processing (tone mapping, auto exposure).
* Scene cooking and loading (cooked glTF files).
* Animated scene objects (keyframe animation, mesh skinning).
* Biased features are always toggleable.

## Materials:

* Standard PBR (Albedo, Metallic, Roughness, Normal Map)
* Anisotropy
* Clear Coat
* Sheen
* Glass (absorption, dispersion, caustics, thin wall)
* Alpha-driven cutout/transparency

## Try it Here:

On the [Releases page](https://github.com/Dilithium14/Clarity/releases/latest), download and extract the .zip, and run VulkanClarity.exe. By default, it opens the Backrooms benchmark/testing scene I made in Blender. You need Windows 10 or 11 and a graphics card with hardware ray tracing (NVIDIA RTX, AMD RX 6000 or later, or Intel Arc) with a recent driver. The first launch will take longer because shaders need to compile.

|Input|Action|
|-|-|
|Hold right mouse button|Look around|
|W, A, S, D|Move|
|V|Toggle walk/fly|
|Hold Shift|Sprint (while walking)|
|Hold Ctrl|Crouch (while walking)|
|E, Q|Fly up/down (while flying)|
|F12|Fullscreen|
|Tab|Hide UI|
|Escape|Quit (press twice while walking)|

## Speed/Performance:

Image quality is the main priority, however, a lot has been done to make Clarity run well on most newer mid-tier graphics cards. At 1440p on an RTX 4060 Ti 16 GB, with the camera moving:

|Preset|Backrooms|Sponza|
|-|-|-|
|Balanced (default)|64.1 ms (16 fps)|62.9 ms (16 fps)|
|Performance|42.9 ms (23 fps)|40.0 ms (25 fps)|

Currently glass and mirrors tangibly increase frametime. The long term goal is 30+ fps on the same GPU through image-preserving optimizations.

## Build:

Windows, Visual Studio 2022 17.14 or later with the C++ desktop workload and the "C++ Clang Compiler for Windows" component, PowerShell 7, and a Vulkan 1.4 graphics card with ray queries. The dependencies come from vcpkg pinned as a submodule.

```powershell
git clone --recursive https://github.com/Dilithium14/Clarity
cd Clarity
./scripts/build.ps1 -Preset windows-msvc-release -NoTest
./out/build/windows-msvc-release/src/app/VulkanClarity.exe --help
```

The first configure builds the dependencies, which takes a while. Later ones reuse vcpkg's binary cache. The Backrooms is in the release download: copy its `scenes/backrooms.vcscene` to `out/build/windows-msvc-release/assets/`. A cooked scene works only with the release it came from. Sponza is fetched by `./scripts/fetch-assets.ps1`. Cook it with `./out/build/windows-msvc-release/tools/cooker/vcpt_cooker.exe assets/external/khronos/Sponza/Sponza.gltf out/build/windows-msvc-release/assets/sponza.vcscene`, then open it with `--scene sponza --scene sponza_lights --realtime`. `./scripts/check.ps1` runs the test suite on every compiler it supports. The first run compiles every shader, so some tests can pass their time limit on it, just run it again. A build of your own runs under the Vulkan validation layers whenever the Vulkan SDK is installed, and the download does not. If you want, install it and add the argument `--validation`.

## Roadmap:

Throughout 2027, I plan to release several updates to Clarity, here are my plans in more detail below:

* **An embeddable renderer:** a small C++ API for developers with their own engine. Unity and Unreal connectors are planned as separate products.
* **Clarity Cascades:** a renderer built on forward+ shading, MSAA, and global illumination from radiance cascades. Also measured against the reference path tracer.
* **A learned denoiser** that runs on any vendor's hardware.
* **More light:** sky and sun through windows, punctual lights, volumetric fog, and better caustics.
* **A physical camera:** depth of field, bloom from diffraction, and lens flares from a real lens description.
* **More materials:** iridescence, diffuse transmission, and subsurface scattering.
* **Neural texture compression,** texture streaming, and geometry level of detail.
* **Portals** with seamless transitions.
* **Linux,** HDR displays, and runs on AMD and Intel hardware.
* **60 fps** at native 1440p.
* **A Backrooms game** built on it.

## Where Things Are:

|Path|What|
|-|-|
|[docs/TESTING.md](docs/TESTING.md)|What each test covers|
|`src/`, `shaders/`|The engine, one folder a layer, and its Slang shaders|

`vcpt` stands for Vulkan Clarity Path Tracer.

## Contributing

Issues and forks are welcome! When submitting an issue, I ask that you use the `--validation` argument when running the app. It's not required because running it requires the Vulkan SDK, but it would be greatly appreciated.

## License

Clarity Renderer's code is licensed under MIT. See [LICENSE](LICENSE). The libraries in `third_party/` and the test assets keep their own licenses, listed in [third_party/README.md](third_party/README.md) and [assets/README.md](assets/README.md).

