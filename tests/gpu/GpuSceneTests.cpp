// The GPU scene on cooked fixtures: uploads, BLAS builds and compaction, the per-frame TLAS, compute skinning and
// skinned BLAS refits, and hits reconstructed through the scene tables by a probe shader, all under core and
// synchronization validation.

#include "GpuContext.h"
#include "GpuKernels.h"
#include "cooker/TextureCooking.h"
#include "core/Math.h"
#include "graph/RenderGraph.h"
#include "rhi/CommandList.h"
#include "rhi/FrameScheduler.h"
#include "rhi/PipelineLibrary.h"
#include "rhi/ResourceManager.h"
#include "scene/Animation.h"
#include "scene/GpuScene.h"
#include "scene/Package.h"
#include "scene/SceneGraph.h"
#include "shared/SamplingTestStructs.h"
#include "shared/SceneProbe.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <numbers>
#include <span>
#include <string>
#include <vector>

using namespace vcpt;
using graph::Usage;
using shared::SceneProbeHit;
using shared::SceneProbeParams;
using vcpt::test::GpuContext;
using vcpt::test::requireOk;
using vcpt::test::runFrame;
using vcpt::test::runGpuTest;

namespace {

struct ProbeRay {
    float3 origin;
    float3 direction;
};

scene::Package loadCooked(const std::string& name) {
    return requireOk(scene::readPackageFile(std::filesystem::path(VCPT_COOKED_DIR) / (name + ".vcscene")));
}

// One frame: the scene's passes, then the probe tracing `rays` against it. Returns what each ray hit.
std::vector<SceneProbeHit> probe(GpuContext& gpu, graph::RenderGraph& graph, scene::GpuScene& scene,
                                 rhi::PipelineHandle pipeline, std::span<const ProbeRay> rays) {
    std::vector<float4> rayData;
    for (const ProbeRay& ray : rays) {
        rayData.push_back(float4{ray.origin.x, ray.origin.y, ray.origin.z, 0.0F});
        rayData.push_back(float4{ray.direction.x, ray.direction.y, ray.direction.z, 100.0F});
    }
    const rhi::BufferHandle rayBuffer = requireOk(gpu.resources->createBuffer(
        {.name = "probe rays", .size = rayData.size() * sizeof(float4), .memory = rhi::MemoryUsage::Upload}));
    std::memcpy(gpu.resources->buffer(rayBuffer).mapped, rayData.data(), rayData.size() * sizeof(float4));
    requireOk(gpu.resources->flush(gpu.resources->buffer(rayBuffer)));
    const rhi::BufferHandle hitBuffer = requireOk(gpu.resources->createBuffer(
        {.name = "probe hits", .size = rays.size() * sizeof(SceneProbeHit), .memory = rhi::MemoryUsage::Readback}));

    runFrame(gpu, [&](const rhi::Frame& frame) {
        const scene::SceneBindings bindings = requireOk(scene.declareFrame(graph, *frame.transient));
        const graph::BufferRef raysRef = graph.importBuffer(rayBuffer);
        const graph::BufferRef hits = graph.importBuffer(hitBuffer);
        std::vector<graph::Access> accesses = bindings.reads;
        accesses.push_back(use(raysRef, Usage::ComputeRead));
        accesses.push_back(use(hits, Usage::ComputeWrite));
        graph.addPass("scene probe", std::move(accesses), [&](graph::PassContext& context) -> Result<> {
            const SceneProbeParams params{
                .tlas = bindings.tlas,
                .geometries = bindings.geometries,
                .instances = bindings.instances,
                .materials = bindings.materials,
                .rays = context.buffer(raysRef).address,
                .hits = context.buffer(hits).address,
                .rayCount = static_cast<uint32_t>(rays.size()),
            };
            return context.commands().dispatch(pipeline, params, (static_cast<uint32_t>(rays.size()) + 63) / 64);
        });
        graph.addPass("probe readback", {use(hits, Usage::HostRead)},
                      [](graph::PassContext&) -> Result<> { return {}; });
        requireOk(graph.execute(frame));
    });
    requireOk(gpu.frames->waitIdle());
    const rhi::Buffer& readback = gpu.resources->buffer(hitBuffer);
    requireOk(gpu.resources->invalidate(readback));
    std::vector<SceneProbeHit> result(rays.size());
    std::memcpy(result.data(), readback.mapped, result.size() * sizeof(SceneProbeHit));
    gpu.resources->destroy(rayBuffer);
    gpu.resources->destroy(hitBuffer);
    return result;
}

bool near(const float3& a, const float3& b, float tolerance) {
    return std::abs(a.x - b.x) <= tolerance && std::abs(a.y - b.y) <= tolerance && std::abs(a.z - b.z) <= tolerance;
}

// The sRGB transfer function, decoding. Source: IEC 61966-2-1:1999.
float srgbToLinear(float encoded) {
    return encoded <= 0.04045F ? encoded / 12.92F : std::pow((encoded + 0.055F) / 1.055F, 2.4F);
}

// The vertex range and skin of each skinned instance, in the order GpuScene creates them.
struct SkinnedRange {
    uint32_t skin = 0;
    uint32_t firstVertex = 0;
    uint32_t vertexCount = 0;
};

std::vector<SkinnedRange> skinnedRanges(const scene::Package& package) {
    std::vector<SkinnedRange> ranges;
    for (const scene::MeshInstance& placed : scene::collectMeshInstances(package)) {
        const scene::Mesh& mesh = package.meshes[placed.mesh];
        const uint32_t skin = package.nodes[placed.node].skin;
        if (mesh.skinned == 0 || skin == scene::kNone || mesh.primitives.empty()) {
            continue;
        }
        uint32_t first = mesh.primitives.front().firstVertex;
        uint32_t last = first;
        for (const scene::Primitive& primitive : mesh.primitives) {
            first = std::min(first, primitive.firstVertex);
            last = std::max(last, primitive.firstVertex + primitive.vertexCount);
        }
        ranges.push_back({.skin = skin, .firstVertex = first, .vertexCount = last - first});
    }
    return ranges;
}

// Linear blend skinning on the CPU, the reference for passes.Skinning: each joint's palette entry moves the bind
// position, and the results blend by the unorm16 weights (the same as blending the matrices, by linearity).
std::vector<float3> skinOnCpu(const scene::Package& package, const SkinnedRange& range,
                              const scene::AnimationState& state) {
    std::vector<scene::NodePose> pose = scene::restPose(package);
    if (state.clip < package.animations.size()) {
        scene::sampleAnimation(package.animations[state.clip], state.time, pose);
    }
    const std::vector<float3x4> palette =
        scene::jointPalette(package.skins[range.skin], scene::computeWorldTransforms(package, pose));
    std::vector<float3> skinned;
    skinned.reserve(range.vertexCount);
    for (uint32_t v = range.firstVertex; v < range.firstVertex + range.vertexCount; ++v) {
        const scene::SkinInfluences& influences = package.skinInfluences[v];
        float3 position{};
        for (size_t i = 0; i < 4; ++i) {
            const uint32_t joint = influences.joints[i] < palette.size() ? influences.joints[i] : 0U;
            const float weight = static_cast<float>(influences.weights[i]) / 65535.0F;
            position = position + (transformPoint(palette[joint], package.positions[v]) * weight);
        }
        skinned.push_back(position);
    }
    return skinned;
}

// One frame at the scene's current animation state, copying out every skinned instance's positions.
std::vector<std::vector<float3>> skinnedFrame(GpuContext& gpu, graph::RenderGraph& graph, scene::GpuScene& scene,
                                              std::span<const SkinnedRange> ranges) {
    std::vector<rhi::BufferHandle> readbacks;
    readbacks.reserve(ranges.size());
    for (size_t i = 0; i < ranges.size(); ++i) {
        readbacks.push_back(requireOk(gpu.resources->createBuffer({.name = "skinned readback " + std::to_string(i),
                                                                   .size = ranges[i].vertexCount * sizeof(float3),
                                                                   .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                                                   .memory = rhi::MemoryUsage::Readback})));
    }
    runFrame(gpu, [&](const rhi::Frame& frame) {
        const scene::SceneBindings bindings = requireOk(scene.declareFrame(graph, *frame.transient));
        REQUIRE(bindings.skinnedPositions.size() == ranges.size());
        for (size_t i = 0; i < ranges.size(); ++i) {
            const graph::BufferRef source = bindings.skinnedPositions[i];
            const graph::BufferRef readback = graph.importBuffer(readbacks[i]);
            const uint64_t bytes = ranges[i].vertexCount * sizeof(float3);
            graph.addPass("copy skinned positions",
                          {use(source, Usage::TransferSrc), use(readback, Usage::TransferDst)},
                          [source, readback, bytes](graph::PassContext& context) -> Result<> {
                              context.commands().copyBuffer(context.buffer(source), context.buffer(readback), bytes);
                              return {};
                          });
            graph.addPass("read skinned positions", {use(readback, Usage::HostRead)},
                          [](graph::PassContext&) -> Result<> { return {}; });
        }
        requireOk(graph.execute(frame));
    });
    requireOk(gpu.frames->waitIdle());
    std::vector<std::vector<float3>> result;
    for (size_t i = 0; i < ranges.size(); ++i) {
        const rhi::Buffer& readback = gpu.resources->buffer(readbacks[i]);
        requireOk(gpu.resources->invalidate(readback));
        std::vector<float3>& positions = result.emplace_back(ranges[i].vertexCount);
        std::memcpy(positions.data(), readback.mapped, positions.size() * sizeof(float3));
        gpu.resources->destroy(readbacks[i]);
    }
    return result;
}

// The largest distance between GPU and CPU skinned positions, relative to the position's size (at least 1 m).
float skinningError(std::span<const float3> gpuPositions, std::span<const float3> cpuPositions) {
    float worst = 0.0F;
    for (size_t v = 0; v < gpuPositions.size(); ++v) {
        const float3 difference = gpuPositions[v] - cpuPositions[v];
        const float error = std::sqrt(dot(difference, difference));
        worst = std::max(worst, std::isfinite(error)
                                    ? error / std::max(1.0F, std::sqrt(dot(cpuPositions[v], cpuPositions[v])))
                                    : INFINITY);
    }
    return worst;
}

const rhi::ComputePipelineDesc kSceneProbe{.name = "scene probe", .shader = {.module = "tests.SceneProbe"}};

// One frame: every emitter record looked up again from its instance, geometry and primitive through the scene tables,
// as a BSDF ray's hit finds its emitter (tests.EmitterLookup). results[i] == i when the tables agree.
std::vector<uint32_t> emitterRoundTrip(GpuContext& gpu, graph::RenderGraph& graph, scene::GpuScene& scene,
                                       rhi::PipelineHandle kernel) {
    const uint32_t count = static_cast<uint32_t>(scene.stats().emitters);
    const rhi::BufferHandle resultBuffer =
        requireOk(gpu.resources->createBuffer({.name = "lookups",
                                               .size = std::max<uint32_t>(count, 1) * sizeof(uint32_t),
                                               .memory = rhi::MemoryUsage::Readback}));
    runFrame(gpu, [&](const rhi::Frame& frame) {
        const scene::SceneBindings bindings = requireOk(scene.declareFrame(graph, *frame.transient));
        REQUIRE(bindings.emitterCount == count);
        const graph::BufferRef results = graph.importBuffer(resultBuffer);
        std::vector<graph::Access> accesses = bindings.reads;
        accesses.push_back(use(results, Usage::ComputeWrite));
        graph.addPass("emitter lookup", std::move(accesses), [&](graph::PassContext& context) -> Result<> {
            const shared::EmitterLookupParams params{
                .emitters = bindings.emitters,
                .instances = bindings.instances,
                .geometries = bindings.geometries,
                .results = context.buffer(results).address,
                .count = bindings.emitterCount,
                .pad0 = 0,
            };
            return context.commands().dispatch(kernel, params, (count + 63) / 64);
        });
        graph.addPass("read back", {use(results, Usage::HostRead)}, [](graph::PassContext&) -> Result<> { return {}; });
        requireOk(graph.execute(frame));
    });
    requireOk(gpu.frames->waitIdle());
    std::vector<uint32_t> found = vcpt::test::readBuffer<uint32_t>(gpu, resultBuffer, count);
    gpu.resources->destroy(resultBuffer);
    return found;
}

bool everyEmitterFoundItself(const std::vector<uint32_t>& found) {
    for (uint32_t i = 0; i < found.size(); ++i) {
        if (found[i] != i) {
            return false;
        }
    }
    return true;
}

// The objects the resource manager and the graph hold, to show that removing packages leaves nothing behind.
struct Footprint {
    size_t buffers = 0;
    size_t images = 0;
    size_t structures = 0;
    size_t pooled = 0;
};

Footprint footprint(GpuContext& gpu, const graph::RenderGraph& graph) {
    requireOk(gpu.frames->waitIdle());
    return {.buffers = gpu.resources->bufferCount(),
            .images = gpu.resources->imageCount(),
            .structures = gpu.resources->accelerationStructureCount(),
            .pooled = graph.pooledResourceCount()};
}

} // namespace

TEST_CASE("the Cornell box traces to its walls, light and materials, before and after compaction") {
    runGpuTest([](GpuContext& gpu) {
        const rhi::PipelineHandle pipeline = requireOk(gpu.pipelines->createCompute(kSceneProbe));
        graph::RenderGraph graph(*gpu.resources, *gpu.pipelines, *gpu.bindless);
        graph.setSyncMode(graph::SyncMode::Precise);
        const scene::Package package = loadCooked("cornell_box");
        const auto gpuScene =
            requireOk(scene::GpuScene::create(gpu.device, *gpu.resources, *gpu.frames, *gpu.pipelines, package));

        const scene::GpuSceneStats before = gpuScene->stats();
        CHECK(before.meshes == 4);      // room, short block, tall block, light
        CHECK(before.geometries == 16); // 5 walls, 5 + 5 block faces, the light
        CHECK(before.instances == 4);   // the camera node holds no mesh
        CHECK(before.materials == 4);
        CHECK(before.textures == 0);
        CHECK_FALSE(before.compacted);

        // Near the front of the room, clear of both blocks.
        const float3 front{0.278F, 0.4F, 0.04F};
        const std::vector<ProbeRay> rays = {
            {.origin = front, .direction = {0.0F, -1.0F, 0.0F}},                 // floor: instance 0, geometry 0
            {.origin = front, .direction = {1.0F, 0.0F, 0.0F}},                  // red left wall: geometry 4
            {.origin = front, .direction = {-1.0F, 0.0F, 0.0F}},                 // green right wall: geometry 3
            {.origin = {0.278F, 0.4F, 0.28F}, .direction = {0.0F, 1.0F, 0.0F}},  // the light, below the ceiling
            {.origin = {0.278F, 0.4F, -1.0F}, .direction = {0.0F, 0.0F, -1.0F}}, // out of the open front: nothing
        };
        const auto check = [&](const std::vector<SceneProbeHit>& hits) {
            REQUIRE(hits.size() == rays.size());
            CHECK(hits[0].committed == 1);
            CHECK(hits[0].instanceIndex == 0);
            CHECK(hits[0].geometryIndex == 0);
            CHECK(package.materials[hits[0].material].name == "white");
            CHECK(hits[0].distance == doctest::Approx(0.4F).epsilon(1e-4));
            CHECK(near(hits[0].worldPosition, {0.278F, 0.0F, 0.04F}, 1e-4F));
            CHECK(near(float3{hits[0].baseColor.x, hits[0].baseColor.y, hits[0].baseColor.z}, {0.725F, 0.71F, 0.68F},
                       1e-6F));

            CHECK(hits[1].geometryIndex == 4);
            CHECK(package.materials[hits[1].material].name == "red");
            CHECK(hits[1].worldPosition.x == doctest::Approx(0.5545F).epsilon(0.01)); // the measured wall leans
            CHECK(hits[2].geometryIndex == 3);
            CHECK(package.materials[hits[2].material].name == "green");
            CHECK(hits[2].distance == doctest::Approx(0.278F).epsilon(1e-4));

            CHECK(hits[3].instanceIndex == 3);
            CHECK(hits[3].geometryIndex == 15);
            CHECK(package.materials[hits[3].material].name == "light");
            CHECK(hits[3].distance == doctest::Approx(0.5487F - 0.4F).epsilon(1e-3));

            CHECK(hits[4].committed == 0);
        };

        // Frame 1 uploads and builds; compaction needs the build frame to complete, so it lands in a later one.
        check(probe(gpu, graph, *gpuScene, pipeline, rays));
        for (int frame = 0; frame < 4 && !gpuScene->stats().compacted; ++frame) {
            check(probe(gpu, graph, *gpuScene, pipeline, rays));
        }
        const scene::GpuSceneStats after = gpuScene->stats();
        REQUIRE(after.compacted);
        INFO("BLAS bytes before ", before.blasBytes, ", after ", after.blasBytes);
        CHECK(after.blasBytes < before.blasBytes);
        // And it still traces the same, with the original BLASes gone.
        check(probe(gpu, graph, *gpuScene, pipeline, rays));
    });
}

TEST_CASE("textured materials sample their uploaded base color texture") {
    runGpuTest([](GpuContext& gpu) {
        const rhi::PipelineHandle pipeline = requireOk(gpu.pipelines->createCompute(kSceneProbe));
        graph::RenderGraph graph(*gpu.resources, *gpu.pipelines, *gpu.bindless);
        const scene::Package package = loadCooked("textured_quad");
        const auto gpuScene =
            requireOk(scene::GpuScene::create(gpu.device, *gpu.resources, *gpu.frames, *gpu.pipelines, package));
        CHECK(gpuScene->stats().textures == 5); // four images, the normal map's also as its spread

        // The quad faces +z with UV (0, 0) at its top-left corner (-0.5, 0.5): u = x + 0.5, v = 0.5 - y.
        const std::vector<ProbeRay> rays = {{.origin = {0.1F, 0.2F, 1.0F}, .direction = {0.0F, 0.0F, -1.0F}}};
        const std::vector<SceneProbeHit> hits = probe(gpu, graph, *gpuScene, pipeline, rays);
        REQUIRE(hits[0].committed == 1);
        CHECK(hits[0].uv.x == doctest::Approx(0.6F).epsilon(1e-4));
        CHECK(hits[0].uv.y == doctest::Approx(0.3F).epsilon(1e-4));

        // Point sampling at mip 0 lands on texel (9, 4) of the 16x16 texture: the cooker's own decode of it, from
        // sRGB to linear, times the material's factor (1, 0.5, 0.25, 1).
        const scene::Material& material = package.materials[0];
        const tools::CookedTexture texture =
            requireOk(tools::readCookedTexture(package.textures[material.baseColorTexture].ktx2));
        const float4 texel = texture.levels[0].texels[(4 * 16) + 9];
        const float4 expected{srgbToLinear(texel.x) * 1.0F, srgbToLinear(texel.y) * 0.5F, srgbToLinear(texel.z) * 0.25F,
                              texel.w};
        INFO("expected ", expected.x, " ", expected.y, " ", expected.z, ", got ", hits[0].baseColor.x, " ",
             hits[0].baseColor.y, " ", hits[0].baseColor.z);
        CHECK(near(float3{hits[0].baseColor.x, hits[0].baseColor.y, hits[0].baseColor.z},
                   float3{expected.x, expected.y, expected.z}, 2e-3F));
        CHECK(hits[0].baseColor.w == doctest::Approx(expected.w).epsilon(1e-2));
    });
}

TEST_CASE("instances share their mesh's geometries and keep their own transforms") {
    runGpuTest([](GpuContext& gpu) {
        const rhi::PipelineHandle pipeline = requireOk(gpu.pipelines->createCompute(kSceneProbe));
        graph::RenderGraph graph(*gpu.resources, *gpu.pipelines, *gpu.bindless);
        const scene::Package package = loadCooked("instancing");
        const auto gpuScene =
            requireOk(scene::GpuScene::create(gpu.device, *gpu.resources, *gpu.frames, *gpu.pipelines, package));
        CHECK(gpuScene->stats().meshes == 1);
        CHECK(gpuScene->stats().instances == 2);

        // Down onto each cube's top face (y = 0.5), at x = -1 and x = 1.
        const std::vector<ProbeRay> rays = {
            {.origin = {-1.0F, 2.0F, 0.1F}, .direction = {0.0F, -1.0F, 0.0F}},
            {.origin = {1.0F, 2.0F, 0.1F}, .direction = {0.0F, -1.0F, 0.0F}},
        };
        const std::vector<SceneProbeHit> hits = probe(gpu, graph, *gpuScene, pipeline, rays);
        for (size_t i = 0; i < 2; ++i) {
            CAPTURE(i);
            CHECK(hits[i].committed == 1);
            CHECK(hits[i].instanceIndex == i);
            CHECK(hits[i].geometryIndex == 0);
            CHECK(hits[i].distance == doctest::Approx(1.5F).epsilon(1e-4));
            CHECK(near(hits[i].worldPosition, rays[i].origin + float3{0.0F, -1.5F, 0.0F}, 1e-4F));
        }
    });
}

// Sponza at full size: 262k triangles, 25 materials, 93 BC textures (its 24 normal maps also cook as their spread).
// Skipped in the regular GPU run; ctest's "gpu_sponza" entry (label "assets") runs it after cook_sponza has written the
// package.
TEST_CASE("Sponza uploads, compacts and traces" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        const rhi::PipelineHandle pipeline = requireOk(gpu.pipelines->createCompute(kSceneProbe));
        graph::RenderGraph graph(*gpu.resources, *gpu.pipelines, *gpu.bindless);
        const scene::Package package = loadCooked("sponza");
        const auto gpuScene =
            requireOk(scene::GpuScene::create(gpu.device, *gpu.resources, *gpu.frames, *gpu.pipelines, package));
        const scene::GpuSceneStats before = gpuScene->stats();
        CHECK(before.textures == 93);
        CHECK(before.instances == 1);

        // From the middle of the atrium: down to the floor, and along x to the far ends of the building.
        const float3 middle{0.0F, 5.0F, 0.0F};
        const std::vector<ProbeRay> rays = {
            {.origin = middle, .direction = {0.0F, -1.0F, 0.0F}},
            {.origin = middle, .direction = {1.0F, 0.0F, 0.0F}},
            {.origin = middle, .direction = {-1.0F, 0.0F, 0.0F}},
        };
        const auto check = [&](const std::vector<SceneProbeHit>& hits) {
            for (size_t i = 0; i < hits.size(); ++i) {
                CAPTURE(i);
                CHECK(hits[i].committed == 1);
                CHECK(std::isfinite(hits[i].distance));
                CHECK(hits[i].material < package.materials.size());
                for (size_t c = 0; c < 4; ++c) {
                    CHECK(std::isfinite(hits[i].baseColor[c]));
                    CHECK(hits[i].baseColor[c] >= 0.0F);
                    CHECK(hits[i].baseColor[c] <= 1.0F);
                }
            }
            CHECK(hits[0].distance > 4.0F);
            CHECK(hits[0].distance < 7.0F);
        };
        check(probe(gpu, graph, *gpuScene, pipeline, rays));
        for (int frame = 0; frame < 4 && !gpuScene->stats().compacted; ++frame) {
            check(probe(gpu, graph, *gpuScene, pipeline, rays));
        }
        const scene::GpuSceneStats after = gpuScene->stats();
        REQUIRE(after.compacted);
        MESSAGE("Sponza BLAS: " << before.blasBytes << " bytes built, " << after.blasBytes << " compacted");
        CHECK(after.blasBytes < before.blasBytes);
        check(probe(gpu, graph, *gpuScene, pipeline, rays));
    });
}

TEST_CASE("compute skinning matches the CPU, and the refit BLAS traces the bent bar") {
    runGpuTest([](GpuContext& gpu) {
        const rhi::PipelineHandle pipeline = requireOk(gpu.pipelines->createCompute(kSceneProbe));
        graph::RenderGraph graph(*gpu.resources, *gpu.pipelines, *gpu.bindless);
        graph.setSyncMode(graph::SyncMode::Precise);
        const scene::Package package = loadCooked("skinned_bar");
        const auto gpuScene =
            requireOk(scene::GpuScene::create(gpu.device, *gpu.resources, *gpu.frames, *gpu.pipelines, package));
        CHECK(gpuScene->stats().meshes == 0);
        CHECK(gpuScene->stats().skinnedInstances == 1);
        REQUIRE(gpuScene->animations(gpuScene->packages().front()).size() == 1);
        const std::vector<SkinnedRange> ranges = skinnedRanges(package);
        REQUIRE(ranges.size() == 1);

        // A ray at the upright tip (y = 1.75, onto the +z face) and one where the tip lies once bent (x = -0.6).
        const std::vector<ProbeRay> rays = {
            {.origin = {0.0F, 1.75F, 1.0F}, .direction = {0.0F, 0.0F, -1.0F}},
            {.origin = {-0.6F, 1.0F, 1.0F}, .direction = {0.0F, 0.0F, -1.0F}},
        };

        // No clip: the rest pose, which is the bind pose.
        for (const scene::AnimationState state :
             {scene::AnimationState{}, scene::AnimationState{.clip = 0, .time = 0.0F},
              scene::AnimationState{.clip = 0, .time = 0.5F}, scene::AnimationState{.clip = 0, .time = 1.0F}}) {
            CAPTURE(state.clip);
            CAPTURE(state.time);
            gpuScene->setAnimation(gpuScene->packages().front(), state);
            const std::vector<std::vector<float3>> skinned = skinnedFrame(gpu, graph, *gpuScene, ranges);
            const float error = skinningError(skinned[0], skinOnCpu(package, ranges[0], state));
            INFO("largest GPU - CPU difference: ", error);
            CHECK(error < 1e-5F);
        }

        // Bent: the frames since the clip started refit the BLAS rather than rebuilding it, and the ray at the old
        // tip now misses while the one at the bent tip hits its +z face.
        const std::vector<SceneProbeHit> bent = probe(gpu, graph, *gpuScene, pipeline, rays);
        CHECK(bent[0].committed == 0);
        REQUIRE(bent[1].committed == 1);
        CHECK(bent[1].instanceIndex == 0);
        CHECK(bent[1].distance == doctest::Approx(0.9F).epsilon(1e-3));
        CHECK(near(bent[1].worldPosition, {-0.6F, 1.0F, 0.1F}, 1e-3F));

        // Back to the rest pose: a clip change, so a rebuild.
        gpuScene->setAnimation(gpuScene->packages().front(), {});
        const std::vector<SceneProbeHit> upright = probe(gpu, graph, *gpuScene, pipeline, rays);
        REQUIRE(upright[0].committed == 1);
        CHECK(upright[0].distance == doctest::Approx(0.9F).epsilon(1e-3));
        CHECK(upright[1].committed == 0);
    });
}

// A Calabi-Yau surface turned in four dimensions (passes.CalabiYau): at rest its bind pose, and at any time every
// vertex where the two joints' quaternions put its four-dimensional point, computed here from the clip's own angles
// (two turns and one in 80 seconds) instead of the joints' matrices. Around the points where z1 is 0, whose tangents
// vanish, the triangles' vertex normals must stay near their planes'.
TEST_CASE("a Calabi-Yau surface turns in four dimensions") {
    runGpuTest([](GpuContext& gpu) {
        graph::RenderGraph graph(*gpu.resources, *gpu.pipelines, *gpu.bindless);
        graph.setSyncMode(graph::SyncMode::Precise);
        const scene::Package package = loadCooked("calabi_yau");
        const auto gpuScene =
            requireOk(scene::GpuScene::create(gpu.device, *gpu.resources, *gpu.frames, *gpu.pipelines, package));
        const std::vector<SkinnedRange> ranges = skinnedRanges(package);
        REQUIRE(ranges.size() == 1);
        const rhi::PipelineHandle pipeline = requireOk(gpu.pipelines->createCompute(kSceneProbe));
        const auto skinnedMesh =
            std::ranges::find_if(package.meshes, [](const scene::Mesh& mesh) { return mesh.skinned != 0; });
        REQUIRE(skinnedMesh != package.meshes.end());
        const scene::Primitive& surface = skinnedMesh->primitives.front();
        const auto multiply = [](const float4& a, const float4& b) {
            const float3 av{a.x, a.y, a.z};
            const float3 bv{b.x, b.y, b.z};
            const float3 v = (bv * a.w) + (av * b.w) + cross(av, bv);
            return float4{v.x, v.y, v.z, (a.w * b.w) - dot(av, bv)};
        };
        const auto turn = [](const float3& axis, float angle) {
            const float3 v = normalize(axis) * std::sin(angle);
            return float4{v.x, v.y, v.z, std::cos(angle)};
        };
        for (const float time : {0.0F, 3.0F, 11.7F, 26.4F}) {
            CAPTURE(time);
            gpuScene->setAnimation(gpuScene->packages().front(), {.clip = 0, .time = time});
            const std::vector<std::vector<float3>> found = skinnedFrame(gpu, graph, *gpuScene, ranges);
            const float angle = 2.0F * std::numbers::pi_v<float> * time / 80.0F;
            const float4 left = turn({1.0F, 2.0F, 0.6F}, 2.0F * angle);
            const float4 right = turn({-0.5F, 1.0F, 1.4F}, angle);
            float worst = 0.0F;
            for (uint32_t v = 0; v < ranges[0].vertexCount; ++v) {
                const float3 bind = package.positions[ranges[0].firstVertex + v];
                const scene::SkinInfluences& influences = package.skinInfluences[ranges[0].firstVertex + v];
                float fourth = 0.0F;
                for (size_t i = 0; i < 4; ++i) {
                    const float weight = static_cast<float>(influences.weights[i]) / 65535.0F;
                    fourth += influences.joints[i] == 0 ? weight : -weight;
                }
                const float4 point = multiply(multiply(left, {bind.x, bind.y, bind.z, 2.0F * fourth}), right);
                const float3 expected{0.75F * point.x, (0.75F * point.y) + 1.7F, 0.75F * point.z};
                worst = std::max(worst, length(found[0][v] - expected));
            }
            INFO("largest distance from the expected point, meters: ", worst);
            CHECK(worst < 1e-5F);

            std::vector<ProbeRay> rays;
            for (uint32_t i = 0; i < surface.indexCount; i += 3) {
                const auto corner = [&](uint32_t c) {
                    return package.indices[surface.firstIndex + i + c];
                };
                const auto isTip = [&](uint32_t v) {
                    const float3 bind = package.positions[ranges[0].firstVertex + v];
                    return (bind.x * bind.x) + (bind.z * bind.z) < 1e-6F; // z1, the one a position holds whole
                };
                if (!isTip(corner(0)) && !isTip(corner(1)) && !isTip(corner(2))) {
                    continue;
                }
                const float3 a = found[0][corner(0)];
                const float3 b = found[0][corner(1)];
                const float3 c = found[0][corner(2)];
                const float3 plane = normalize(cross(b - a, c - a));
                rays.push_back({.origin = ((a + b + c) * (1.0F / 3.0F)) + (plane * 1e-3F), .direction = plane * -1.0F});
            }
            REQUIRE(rays.size() >= 25);
            float least = 1.0F;
            for (const SceneProbeHit& hit : probe(gpu, graph, *gpuScene, pipeline, rays)) {
                REQUIRE(hit.committed == 1);
                least = std::min(least, hit.normalCosine);
            }
            MESSAGE("tips: " << rays.size() << " triangles, least cosine " << least);
            CHECK(least > 0.5F);
        }
    });
}

// The Khronos Fox: 24 joints, three clips. Every clip is played for longer than the rebuild interval, so refits and
// rebuilds both run, and each frame's skinning is checked against the CPU. Skipped in the regular GPU run; ctest's
// "gpu_fox" entry (label "assets") runs it after cook_fox has written the package.
TEST_CASE("the Fox skins every clip on the GPU as on the CPU" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        graph::RenderGraph graph(*gpu.resources, *gpu.pipelines, *gpu.bindless);
        const scene::Package package = loadCooked("fox");
        const auto gpuScene =
            requireOk(scene::GpuScene::create(gpu.device, *gpu.resources, *gpu.frames, *gpu.pipelines, package));
        CHECK(gpuScene->stats().skinnedInstances == 1);
        REQUIRE(gpuScene->animations(gpuScene->packages().front()).size() == 3);
        const std::vector<SkinnedRange> ranges = skinnedRanges(package);
        REQUIRE(ranges.size() == 1);

        constexpr uint32_t kFrames = scene::GpuScene::kSkinnedRebuildInterval + 5;
        for (uint32_t clip = 0; clip < package.animations.size(); ++clip) {
            const float duration = scene::animationDuration(package.animations[clip]);
            float worst = 0.0F;
            for (uint32_t frame = 0; frame < kFrames; ++frame) {
                const scene::AnimationState state{.clip = clip, .time = duration * static_cast<float>(frame) / kFrames};
                gpuScene->setAnimation(gpuScene->packages().front(), state);
                const std::vector<std::vector<float3>> skinned = skinnedFrame(gpu, graph, *gpuScene, ranges);
                worst = std::max(worst, skinningError(skinned[0], skinOnCpu(package, ranges[0], state)));
            }
            MESSAGE("Fox clip '" << package.animations[clip].name << "': largest relative GPU - CPU difference "
                                 << worst);
            CHECK(worst < 1e-5F);
        }
    });
}

// Packages compose into one scene (decision 0019): the Cornell box at the origin and the instancing fixture placed 10 m
// along x. Each hit finds its own package's geometry, material and placement through the scene's offset tables.
TEST_CASE("packages compose into one scene: each hit finds its own package's material and placement") {
    runGpuTest([](GpuContext& gpu) {
        const rhi::PipelineHandle pipeline = requireOk(gpu.pipelines->createCompute(kSceneProbe));
        graph::RenderGraph graph(*gpu.resources, *gpu.pipelines, *gpu.bindless);
        const scene::Package cornell = loadCooked("cornell_box");
        const scene::Package cubes = loadCooked("instancing");
        auto gpuScene = requireOk(scene::GpuScene::create(gpu.device, *gpu.resources, *gpu.frames, *gpu.pipelines));
        const scene::PackageId first = requireOk(gpuScene->addPackage(cornell, {.name = "cornell"}));
        const scene::PackageId second = requireOk(
            gpuScene->addPackage(cubes, {.name = "cubes", .placement = makeTranslation({10.0F, 0.0F, 0.0F})}));
        CHECK(gpuScene->packages().size() == 2);
        CHECK(gpuScene->name(first) == "cornell");
        CHECK(gpuScene->name(second) == "cubes");
        const scene::GpuSceneStats stats = gpuScene->stats();
        CHECK(stats.packages == 2);
        CHECK(stats.materials == cornell.materials.size() + cubes.materials.size());

        // Into the Cornell box's back wall from its camera, and down onto the still cube's top face (y = 0.5), whose
        // node puts it at x = -1 in its package: x = 9 in the scene.
        const std::vector<ProbeRay> rays = {
            {.origin = {0.1F, 0.4F, -0.8F}, .direction = {0.0F, 0.0F, 1.0F}},
            {.origin = {9.0F, 2.0F, 0.1F}, .direction = {0.0F, -1.0F, 0.0F}},
        };
        const std::vector<SceneProbeHit> hits = probe(gpu, graph, *gpuScene, pipeline, rays);
        REQUIRE(hits[0].committed == 1);
        CHECK(hits[0].material < cornell.materials.size());
        CHECK(hits[0].worldPosition.z == doctest::Approx(0.5592F).epsilon(1e-3));
        REQUIRE(hits[1].committed == 1);
        const auto cornellInstances = static_cast<uint32_t>(scene::collectMeshInstances(cornell).size());
        CHECK(hits[1].instanceIndex == cornellInstances);
        CHECK(hits[1].material == cornell.materials.size()); // the cubes' one material, after the box's
        CHECK(near(float3{hits[1].baseColor.x, hits[1].baseColor.y, hits[1].baseColor.z}, {0.5F, 0.5F, 0.5F}, 1e-5F));
        CHECK(near(hits[1].worldPosition, {9.0F, 0.5F, 0.1F}, 1e-4F));
    });
}

// Packages join and leave between frames: the emitters, the tables and the TLAS follow the set, removed packages'
// GPU objects and graph resources go once their frames retire, and the version changes with every change.
TEST_CASE("packages are added and removed between frames, and leave nothing behind") {
    runGpuTest([](GpuContext& gpu) {
        const rhi::PipelineHandle probeKernel = requireOk(gpu.pipelines->createCompute(kSceneProbe));
        const rhi::PipelineHandle lookupKernel = requireOk(
            gpu.pipelines->createCompute({.name = "emitter lookup", .shader = {.module = "tests.EmitterLookup"}}));
        graph::RenderGraph graph(*gpu.resources, *gpu.pipelines, *gpu.bindless);
        const scene::Package cornell = loadCooked("cornell_box");
        const scene::Package thinWall = loadCooked("thin_wall");
        const scene::Package bar = loadCooked("skinned_bar");
        auto gpuScene = requireOk(scene::GpuScene::create(gpu.device, *gpu.resources, *gpu.frames, *gpu.pipelines));
        const std::vector<ProbeRay> intoTheBox = {{.origin = {0.1F, 0.4F, -0.8F}, .direction = {0.0F, 0.0F, 1.0F}}};

        // An empty scene traces nothing.
        CHECK(probe(gpu, graph, *gpuScene, probeKernel, intoTheBox)[0].committed == 0);
        const Footprint empty = footprint(gpu, graph);

        uint64_t version = gpuScene->version();
        const scene::PackageId box = requireOk(gpuScene->addPackage(cornell, {.name = "cornell"}));
        const scene::PackageId wall = requireOk(gpuScene->addPackage(thinWall, {.name = "thin wall"}));
        const scene::PackageId skinned = requireOk(gpuScene->addPackage(bar, {.name = "bar"}));
        CHECK(gpuScene->version() > version);
        // The Cornell box's light is two triangles; the thin wall's panel and strip four.
        CHECK(gpuScene->stats().emitters == 6);
        for (int frame = 0; frame < 3; ++frame) { // uploads, builds, compaction
            CHECK(everyEmitterFoundItself(emitterRoundTrip(gpu, graph, *gpuScene, lookupKernel)));
        }
        CHECK(gpuScene->stats().compacted);

        // The middle package leaves: the emitters after it move down, and still find themselves.
        version = gpuScene->version();
        CHECK(gpuScene->removePackage(wall));
        CHECK(gpuScene->version() > version);
        CHECK_FALSE(gpuScene->removePackage(wall));
        CHECK_FALSE(gpuScene->contains(wall));
        CHECK(gpuScene->packages().size() == 2);
        CHECK(gpuScene->stats().emitters == 2);
        CHECK(everyEmitterFoundItself(emitterRoundTrip(gpu, graph, *gpuScene, lookupKernel)));
        CHECK(probe(gpu, graph, *gpuScene, probeKernel, intoTheBox)[0].committed == 1);

        // Everything leaves: the scene is empty again, and so are the resource manager and the graph's pool once the
        // last frames that used the packages retire.
        CHECK(gpuScene->removePackage(skinned));
        CHECK(gpuScene->removePackage(box));
        CHECK(gpuScene->stats().emitters == 0);
        for (int frame = 0; frame < 3; ++frame) {
            CHECK(probe(gpu, graph, *gpuScene, probeKernel, intoTheBox)[0].committed == 0);
        }
        const Footprint after = footprint(gpu, graph);
        CHECK(after.buffers == empty.buffers);
        CHECK(after.images == empty.images);
        CHECK(after.structures == empty.structures);
        CHECK(after.pooled == empty.pooled);

        // And a package comes back as it was.
        requireOk(gpuScene->addPackage(cornell, {.name = "cornell again"}));
        CHECK(gpuScene->stats().emitters == 2);
        CHECK(everyEmitterFoundItself(emitterRoundTrip(gpu, graph, *gpuScene, lookupKernel)));
        CHECK(probe(gpu, graph, *gpuScene, probeKernel, intoTheBox)[0].committed == 1);
    });
}

// Emitter pieces (the design notes): with a piece size, a package's emissive
// triangles are divided into n² pieces each, and every piece finds itself again from a hit at its centroid through the
// scene tables, as a BSDF ray's hit finds its emitter; the emitters' total power doesn't change. moving_lights brings
// an animated and a skinned emitter, whose pieces refit with the light BVH every frame.
TEST_CASE("emitter pieces find themselves and keep the emitted power") {
    runGpuTest([](GpuContext& gpu) {
        const rhi::PipelineHandle lookupKernel = requireOk(
            gpu.pipelines->createCompute({.name = "emitter lookup", .shader = {.module = "tests.EmitterLookup"}}));
        graph::RenderGraph graph(*gpu.resources, *gpu.pipelines, *gpu.bindless);
        const std::array<const char*, 4> names = {"cornell_box", "thin_wall", "moving_lights", "grazing_emitter"};
        std::vector<scene::Package> packages;
        packages.reserve(names.size());
        for (const char* name : names) {
            packages.push_back(loadCooked(name));
        }
        const auto build = [&](float pieceSize) {
            auto gpuScene = requireOk(scene::GpuScene::create(gpu.device, *gpu.resources, *gpu.frames, *gpu.pipelines));
            for (size_t p = 0; p < packages.size(); ++p) {
                requireOk(gpuScene->addPackage(packages[p], {.name = names[p], .emitterPieceSize = pieceSize}));
            }
            return gpuScene;
        };
        auto whole = build(0.0F);
        auto pieces = build(0.05F);
        const scene::GpuSceneStats before = whole->stats();
        const scene::GpuSceneStats after = pieces->stats();
        MESSAGE(std::format("{} emitters whole, {} in pieces of at most 5 cm; light BVH depth {} and {}",
                            before.emitters, after.emitters, before.lightDepth, after.lightDepth));
        CHECK(after.emitters > 10 * before.emitters);
        CHECK(after.emittedPower == doctest::Approx(before.emittedPower).epsilon(1e-4));
        for (int frame = 0; frame < 3; ++frame) { // uploads, builds, compaction, refits
            CHECK(everyEmitterFoundItself(emitterRoundTrip(gpu, graph, *whole, lookupKernel)));
            CHECK(everyEmitterFoundItself(emitterRoundTrip(gpu, graph, *pieces, lookupKernel)));
        }

        // A hit anywhere on a divided triangle names its piece and the point within it, as ReSTIR's BSDF candidate
        // stores a sample: rebuilt from that piece, the point and its UV are the hit's (tests.EmitterPieceHits, 16
        // points a triangle per emitter record, so each triangle is hit many times). A statistical test can't see a
        // point stored in the wrong place on the right piece: on the grazing strip it moved the image mean by 2%, at
        // 0.7 standard errors of the convergence test.
        const rhi::PipelineHandle hitsKernel = requireOk(gpu.pipelines->createCompute(
            {.name = "emitter piece hits", .shader = {.module = "tests.EmitterPieceHits"}}));
        const auto count = static_cast<uint32_t>(pieces->stats().emitters);
        const rhi::BufferHandle resultBuffer = requireOk(gpu.resources->createBuffer(
            {.name = "piece hits", .size = count * sizeof(float4), .memory = rhi::MemoryUsage::Readback}));
        runFrame(gpu, [&](const rhi::Frame& frame) {
            const scene::SceneBindings bindings = requireOk(pieces->declareFrame(graph, *frame.transient));
            const graph::BufferRef results = graph.importBuffer(resultBuffer);
            std::vector<graph::Access> accesses = bindings.reads;
            accesses.push_back(use(results, Usage::ComputeWrite));
            graph.addPass("emitter piece hits", std::move(accesses), [&](graph::PassContext& context) -> Result<> {
                const shared::EmitterGeometryParams params{
                    .emitters = bindings.emitters,
                    .instances = bindings.instances,
                    .geometries = bindings.geometries,
                    .materials = bindings.materials,
                    .lightGroups = bindings.lightGroups,
                    .results = context.buffer(results).address,
                    .count = bindings.emitterCount,
                    .pad0 = 0,
                };
                return context.commands().dispatch(hitsKernel, params, (count + 63) / 64);
            });
            graph.addPass("read back", {use(results, Usage::HostRead)},
                          [](graph::PassContext&) -> Result<> { return {}; });
            requireOk(graph.execute(frame));
        });
        requireOk(gpu.frames->waitIdle());
        float worstPosition = 0.0F;
        float worstUv = 0.0F;
        float strays = 0.0F;
        for (const float4& result : vcpt::test::readBuffer<float4>(gpu, resultBuffer, count)) {
            worstPosition = std::max(worstPosition, result.x);
            worstUv = std::max(worstUv, result.y);
            strays += result.z;
        }
        gpu.resources->destroy(resultBuffer);
        MESSAGE(std::format("piece hits: worst position {:.3g} of the triangle's size, worst UV {:.3g}, {} strays",
                            worstPosition, worstUv, strays));
        CHECK(worstPosition < 1e-5F);
        CHECK(worstUv < 1e-5F);
        CHECK(strays == 0.0F);

        // The middle package leaves: the pieces after it move down, and still find themselves.
        CHECK(pieces->removePackage(pieces->packages()[1]));
        CHECK(everyEmitterFoundItself(emitterRoundTrip(gpu, graph, *pieces, lookupKernel)));
    });
}
