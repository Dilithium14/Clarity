# Conventions

Naming, formatting, layout and numeric conventions for Vulkan Clarity. `.clang-format` and `.clang-tidy` enforce the mechanical parts. This file covers the rest. Changing a convention needs a decision record.

## Naming (C++)

The project's prefix is `vcpt` (namespaces, CMake targets) and `VCPT_` (macros, in C++ and Slang): Vulkan Clarity Path Tracer (decision 0150). Clarity Cascades' code goes under `vcpt::cascades`.

| Kind | Style | Example |
| --- | --- | --- |
| Namespaces | lower case, one per layer | `vcpt::rhi`, `vcpt::graph` |
| Types (class, struct, enum, alias, concept) | PascalCase | `DeviceContext`, `BufferDesc` |
| Math types (`core/Math.h`) | Slang's names, so shared structs read the same on both sides (decision 0005) | `float3`, `uint2`, `float3x4` |
| Enumerators | PascalCase, always `enum class` | `ResourceUsage::ComputeRead` |
| Functions and methods | camelCase | `createBuffer()`, `frameIndex()` |
| Local variables and parameters | camelCase | `instanceCount` |
| Private and protected members | `m_` + camelCase | `m_device` |
| Public struct fields | camelCase, no prefix | `BufferDesc::size` |
| Constants (`constexpr`, global or static `const`) | `k` + PascalCase | `kFramesInFlight` |
| Template parameters | PascalCase | `template <typename Handle>` |
| Macros (avoid) | `VCPT_` + UPPER_CASE | `VCPT_ASSERT` |
| Files | PascalCase, named after the main type | `DeviceContext.h`, `DeviceContext.cpp` |
| Directories | lower case | `src/rhi/` |

```cpp
namespace vcpt::rhi {

constexpr uint32_t kFramesInFlight = 2;

class DeviceContext {
public:
    std::expected<Buffer, Error> createBuffer(const BufferDesc& desc);
    uint32_t frameIndex() const { return m_frameIndex; }

private:
    VkDevice m_device = VK_NULL_HANDLE;
    uint32_t m_frameIndex = 0;
};

} // namespace vcpt::rhi
```

## Naming (Slang)

The same rules as C++: PascalCase types, interfaces and files, camelCase functions and variables. Interfaces are prefixed `I` (`IBsdf`, `ILightSampler`), following Slang's own convention. Module files are PascalCase (`shaders/bsdf/Ggx.slang`, imported as `import bsdf.Ggx;`).

## Formatting

- `.clang-format` decides: 4-space indent, 120 columns, attached braces, left-aligned pointers (`int* p`).
- `#pragma once` in every header.
- Vulkan structs use designated initializers that name only the fields that differ from zero, for example `VkFenceCreateInfo{.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}`. Clang's `-Wmissing-designated-field-initializers` is off for this reason; see `cmake/ProjectOptions.cmake`.
- Include order, one blank line between groups: the file's own header, project headers (`"..."`), third-party (`<volk.h>`, `<SDL3/...>`), then the standard library.
- Comments explain why, not what. Every nontrivial technique cites its source directly above the implementation:

```cpp
// Visible normal sampling with spherical caps.
// Source: Dupuy and Benyoub, "Sampling Visible GGX Normals with Spherical Caps", HPG 2023.
float3 sampleGgxVndf(float3 wo, float2 alpha, float2 u) { ... }
```

- Comments describe the code as it is now. History, measurements over time, dates, and the story of a fix belong in the decision record; the comment cites it (`decision 0135`) and keeps only the reason a reader needs.
- In the published copy, a decision's number, "the design notes", "the plan", an "invariant N", and a milestone's tag ("M8 step 4") point to internal records that aren't part of it. The comment beside one still gives the reason.
- "Structure only" beside a reference implementation means that its approach was read and none of its code was copied.
- No file-header essays. A header comment is a line or two on what the file owns, and only when its name doesn't already say that.
- Short is the default. A comment that restates the code, or would need updating at every tuning, is deleted.
- A change that makes a comment wrong updates or removes the comment in the same commit.

## Source layout

Layers depend only downward. Each layer is its own static library target named `vcpt_<layer>`.

| Folder | Namespace | Contents | May depend on |
| --- | --- | --- | --- |
| `src/core` | `vcpt` | Errors, generational handles, logging, math types, small utilities | std only |
| `src/rhi` | `vcpt::rhi` | Device, VMA memory, bindless set, pipelines, Slang compiler, timestamps. The only place raw Vulkan calls exist | core |
| `src/graph` | `vcpt::graph` | Render graph: pass declarations, barrier generation, history resources. The only place barriers exist | rhi |
| `src/scene` | `vcpt::scene` | Scene state, instances, emitter records, BLAS/TLAS manager, light BVH | graph |
| `src/renderer` | `vcpt::renderer` | Reference mode, real-time mode, pass implementations | scene |
| `src/player` | `vcpt::player` | The walking controller's collision world (Box3D, decision 0114) and its movement. Never linked into the renderer | core, the scene package format (`vcpt_package`) |
| `src/app` | `vcpt::app` | Main loop, window, debug UI, hot reload. The `VulkanClarity` executable | renderer, player |
| `shaders/` | Slang modules | Shared BSDF, materials, light sampling, RNG, ray offsets, plus per-pass entry points | |
| `tools/` | `vcpt::tools` | Asset cooker, LUT generator, Mitsuba exporter, benchmark. Run headless | renderer and below |
| `tests/` | | doctest unit tests, image tests, ghosting suite | anything |

Folders are created when their first code lands, not before.

## Code soundness rules

From the plan's "Code soundness rules". Summarized here.

- **RAII for every Vulkan object.** No raw `vkDestroy*` outside the RHI wrappers. Destruction is deferred through a per-frame deletion queue keyed by timeline value.
- **Ownership shapes.** A small wrapper around one or two handles (`Instance`, `Surface`, `Device`) is a move-only value returned as `Result<T>`. A system that owns many objects or holds global library state (`FrameScheduler`, `Swapchain`, `UiPass`) can't be copied or moved; it is created as `Result<std::unique_ptr<T>>`.
- **Generational handles, not pointers,** for textures, buffers, meshes and materials, so a stale handle is detected instead of dereferenced.
- **Errors as values.** Fallible operations return `std::expected<T, Error>`. `VK_CHECK` is used only at the lowest RHI level. No exceptions across frame boundaries.
- **Warnings are errors.** `/W4` (MSVC), `-Wall -Wextra` (clang-cl gets these through `/W4`), plus clang-tidy and clang-format.
- **Sanitizers:** AddressSanitizer through the `windows-msvc-asan` preset. UBSan on Clang only.
- **No hidden global state.** Systems receive their dependencies explicitly, so tests can build a renderer without a window.
- **One definition per host/shader struct,** in a shared header both sides include, with `float3`-style aliases mapped per side.
- **Layout checked twice:** `static_assert` on sizes and offsets in C++, and a startup check against Slang reflection. A mismatch aborts in debug builds.
- **Scalar layout everywhere,** with buffer data reached through buffer device address.
- **Slang interfaces for polymorphism** (BSDFs, light samplers, cache queries), never preprocessor-selected uber-shaders.
- **No NaN escapes.** Every division by a PDF, cosine or length is guarded. Clamp cosines to a small positive minimum before dividing, reject zero or non-finite PDFs, and give directions below the geometric surface zero contribution.

## Rendering conventions

| Topic | Convention |
| --- | --- |
| Handedness and up axis | Right-handed, Y-up (matches glTF) |
| Units | 1 unit = 1 meter |
| Working color space | Linear Rec.709 primaries; base color and emissive textures decoded from sRGB by the texture format |
| Radiance | Emission authored in cd/m² (nits): an emission strength of 1.0 equals 1 nit. Stored radiance is in fixed units, 1.0 = 100 cd/m² (the GT7 tone mapper's scale), whatever the exposure; exposure (EV100, `100 / (1.2 · 2^EV100)`) is applied once, in post (decision 0012) |
| Directions | Both `wi` and `wo` point away from the surface |
| Normals | Geometric normal always stored beside the shading normal |
| Depth | Linear view distance, not projected depth |
| Matrices | Column vectors. Storage layout set explicitly through Slang's matrix layout option and confirmed by the startup layout check, never left to defaults |
| Roughness | Perceptual roughness in materials; `alpha = roughness²`, then `alpha` is clamped to `kMinGgxAlpha` (0.002) |
| Emitters | One-sided along the geometric normal, unless the material is double-sided |
| Ray offsets | Wächter and Binder (Ray Tracing Gems, 2019). Never a fixed epsilon |

## Git

- Commit messages: imperative mood, prefixed with the area, for example `rhi: add timeline semaphore frame pacing`. Include before and after numbers for performance changes.
- Each commit builds warning-free and passes the tests for what it touches; the fast tier runs once per batch of changes (decision 0102).
- Large binaries (reference images, scenes, textures) go through Git LFS. See `.gitattributes`.
