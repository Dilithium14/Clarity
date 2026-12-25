// Acceleration structures on the GPU: BLAS and TLAS builds, ray queries through a TLAS device address, compaction and
// refits, all through the render graph under core and synchronization validation. Geometry is uploaded in one frame
// and used in later ones, so the graph's tracked imports carry every state across frames.

#include "GpuContext.h"
#include "core/Math.h"
#include "graph/RenderGraph.h"
#include "rhi/AccelerationStructures.h"
#include "rhi/CommandList.h"
#include "rhi/FrameScheduler.h"
#include "rhi/PipelineLibrary.h"
#include "rhi/ResourceManager.h"
#include "shared/TestStructs.h"

#include <doctest/doctest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <vector>

using namespace vcpt;
using graph::Usage;
using shared::RayQueryTestHit;
using shared::RayQueryTestParams;
using vcpt::test::GpuContext;
using vcpt::test::requireOk;
using vcpt::test::runFrame;
using vcpt::test::runGpuTest;

namespace {

constexpr VkBufferUsageFlags kBuildInput = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;

struct TestRay {
    float3 origin;
    float3 direction;
    float tMax = 100.0F;
};

// A host-visible buffer holding `bytes`. The graph treats its contents as valid from the start.
rhi::BufferHandle hostBuffer(GpuContext& gpu, const std::string& name, std::span<const std::byte> bytes,
                             VkBufferUsageFlags usage, uint64_t alignment = 0) {
    const rhi::BufferHandle handle = requireOk(gpu.resources->createBuffer({.name = name,
                                                                            .size = bytes.size(),
                                                                            .usage = usage,
                                                                            .memory = rhi::MemoryUsage::Upload,
                                                                            .alignment = alignment}));
    const rhi::Buffer& buffer = gpu.resources->buffer(handle);
    std::memcpy(buffer.mapped, bytes.data(), bytes.size());
    requireOk(gpu.resources->flush(buffer));
    return handle;
}

// A GPU-only buffer, filled by a copy pass in this frame from a staging buffer. The staging buffer lives until the
// context is torn down.
rhi::BufferHandle uploadBuffer(GpuContext& gpu, graph::RenderGraph& graph, const std::string& name,
                               std::span<const std::byte> bytes, VkBufferUsageFlags usage) {
    const rhi::BufferHandle staging = hostBuffer(gpu, name + " staging", bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    const rhi::BufferHandle destination = requireOk(gpu.resources->createBuffer(
        {.name = name, .size = bytes.size(), .usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT}));
    const graph::BufferRef source = graph.importBuffer(staging);
    const graph::BufferRef target = graph.importBuffer(destination);
    graph.addPass("upload " + name, {use(source, Usage::TransferSrc), use(target, Usage::TransferDst)},
                  [source, target, size = bytes.size()](graph::PassContext& context) -> Result<> {
                      context.commands().copyBuffer(context.buffer(source), context.buffer(target), size);
                      return {};
                  });
    return destination;
}

// A triangle mesh on the GPU and the BLAS geometry describing it.
struct GpuMesh {
    rhi::BufferHandle positions;
    rhi::BufferHandle indices;
    uint32_t vertexCount = 0;
    uint32_t triangleCount = 0;
};

GpuMesh uploadMesh(GpuContext& gpu, graph::RenderGraph& graph, const std::string& name,
                   std::span<const float3> positions, std::span<const uint32_t> indices) {
    return GpuMesh{
        .positions = uploadBuffer(gpu, graph, name + " positions", std::as_bytes(positions), kBuildInput),
        .indices = uploadBuffer(gpu, graph, name + " indices", std::as_bytes(indices), kBuildInput),
        .vertexCount = static_cast<uint32_t>(positions.size()),
        .triangleCount = static_cast<uint32_t>(indices.size() / 3),
    };
}

rhi::TriangleGeometry geometryOf(GpuContext& gpu, const GpuMesh& mesh, bool opaque) {
    return rhi::TriangleGeometry{
        .positions = gpu.resources->buffer(mesh.positions).address,
        .vertexCount = mesh.vertexCount,
        .indices = gpu.resources->buffer(mesh.indices).address,
        .triangleCount = mesh.triangleCount,
        .opaque = opaque,
    };
}

graph::BufferRef scratchBuffer(GpuContext& gpu, graph::RenderGraph& graph, const std::string& name, uint64_t size) {
    return graph.createBuffer({.name = name,
                               .size = size,
                               .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                               .alignment = gpu.device.limits().accelerationStructureScratchAlignment});
}

// Declares the BLAS build of `build` into a new structure, and returns the structure.
rhi::AccelerationStructureHandle buildBlas(GpuContext& gpu, graph::RenderGraph& graph, const std::string& name,
                                           const rhi::BottomLevelBuild& build, std::span<const GpuMesh> meshes) {
    const rhi::BuildSizes sizes = rhi::buildSizes(gpu.device, build);
    const rhi::AccelerationStructureHandle blas = requireOk(gpu.resources->createAccelerationStructure(
        {.name = name, .type = rhi::AccelerationStructureType::Bottom, .size = sizes.structure}));
    std::vector<graph::Access> accesses;
    for (const GpuMesh& mesh : meshes) {
        accesses.push_back(use(graph.importBuffer(mesh.positions), Usage::AccelStructBuildInput));
        accesses.push_back(use(graph.importBuffer(mesh.indices), Usage::AccelStructBuildInput));
    }
    const graph::BufferRef scratch = scratchBuffer(gpu, graph, name + " scratch", sizes.buildScratch);
    accesses.push_back(use(scratch, Usage::AccelStructScratch));
    accesses.push_back(
        use(graph.importBuffer(gpu.resources->accelerationStructure(blas).buffer), Usage::AccelStructBuild));
    graph.addPass("build " + name, std::move(accesses), [&gpu, blas, build, scratch](graph::PassContext& context) {
        context.commands().buildAccelerationStructure(gpu.resources->accelerationStructure(blas), build,
                                                      context.buffer(scratch).address);
        return Result<>{};
    });
    return blas;
}

// Builds a TLAS over `instances`, traces `rays` through it, and returns what each ray hit. One frame.
std::vector<RayQueryTestHit> traceRays(GpuContext& gpu, graph::RenderGraph& graph,
                                       std::span<const rhi::TlasInstance> instances,
                                       std::span<const rhi::AccelerationStructureHandle> blases,
                                       std::span<const TestRay> rays) {
    const rhi::PipelineHandle rayQuery =
        requireOk(gpu.pipelines->createCompute({.name = "ray query", .shader = {.module = "tests.RayQuery"}}));
    // The build reads instances at 16-byte alignment.
    const rhi::BufferHandle instanceBuffer =
        hostBuffer(gpu, "tlas instances", std::as_bytes(instances), kBuildInput, 16);
    const rhi::TopLevelBuild build{
        .instances = gpu.resources->buffer(instanceBuffer).address,
        .instanceCount = static_cast<uint32_t>(instances.size()),
        .flags = {.preferFastBuild = true},
    };
    const rhi::BuildSizes sizes = rhi::buildSizes(gpu.device, build);
    const rhi::AccelerationStructureHandle tlas = requireOk(gpu.resources->createAccelerationStructure(
        {.name = "tlas", .type = rhi::AccelerationStructureType::Top, .size = sizes.structure}));

    std::vector<float4> rayData;
    for (const TestRay& ray : rays) {
        rayData.push_back(float4{ray.origin.x, ray.origin.y, ray.origin.z, 0.0F});
        rayData.push_back(float4{ray.direction.x, ray.direction.y, ray.direction.z, ray.tMax});
    }
    const rhi::BufferHandle rayBuffer = hostBuffer(gpu, "rays", std::as_bytes(std::span(rayData)), 0);
    const rhi::BufferHandle hitBuffer = requireOk(gpu.resources->createBuffer(
        {.name = "hits", .size = rays.size() * sizeof(RayQueryTestHit), .memory = rhi::MemoryUsage::Readback}));

    runFrame(gpu, [&](const rhi::Frame& frame) {
        std::vector<graph::Access> buildAccesses = {
            use(graph.importBuffer(instanceBuffer), Usage::AccelStructBuildInput)};
        for (const rhi::AccelerationStructureHandle blas : blases) {
            buildAccesses.push_back(use(graph.importBuffer(gpu.resources->accelerationStructure(blas).buffer),
                                        Usage::AccelStructBuildRead));
        }
        const graph::BufferRef scratch = scratchBuffer(gpu, graph, "tlas scratch", sizes.buildScratch);
        const graph::BufferRef tlasBuffer = graph.importBuffer(gpu.resources->accelerationStructure(tlas).buffer);
        buildAccesses.push_back(use(scratch, Usage::AccelStructScratch));
        buildAccesses.push_back(use(tlasBuffer, Usage::AccelStructBuild));
        graph.addPass("build tlas", std::move(buildAccesses), [&](graph::PassContext& context) -> Result<> {
            context.commands().buildAccelerationStructure(gpu.resources->accelerationStructure(tlas), build,
                                                          context.buffer(scratch).address);
            return {};
        });

        const graph::BufferRef raysRef = graph.importBuffer(rayBuffer);
        const graph::BufferRef hits = graph.importBuffer(hitBuffer);
        graph.addPass(
            "trace",
            {use(tlasBuffer, Usage::AccelStructRead), use(raysRef, Usage::ComputeRead), use(hits, Usage::ComputeWrite)},
            [&](graph::PassContext& context) -> Result<> {
                const RayQueryTestParams params{
                    .tlas = gpu.resources->accelerationStructure(tlas).address,
                    .rays = context.buffer(raysRef).address,
                    .hits = context.buffer(hits).address,
                    .rayCount = static_cast<uint32_t>(rays.size()),
                };
                return context.commands().dispatch(rayQuery, params, (static_cast<uint32_t>(rays.size()) + 63) / 64);
            });
        graph.addPass("readback", {use(hits, Usage::HostRead)}, [](graph::PassContext&) -> Result<> { return {}; });
        requireOk(graph.execute(frame));
    });

    requireOk(gpu.frames->waitIdle());
    const rhi::Buffer& readback = gpu.resources->buffer(hitBuffer);
    requireOk(gpu.resources->invalidate(readback));
    std::vector<RayQueryTestHit> result(rays.size());
    std::memcpy(result.data(), readback.mapped, result.size() * sizeof(RayQueryTestHit));
    gpu.resources->destroy(tlas);
    return result;
}

void checkHit(const RayQueryTestHit& hit, uint32_t instance, uint32_t geometry, uint32_t primitive, float2 barycentrics,
              float distance) {
    CHECK(hit.committed == 1);
    CHECK(hit.instanceCustomIndex == instance);
    CHECK(hit.geometryIndex == geometry);
    CHECK(hit.primitiveIndex == primitive);
    CHECK(hit.barycentrics.x == doctest::Approx(barycentrics.x).epsilon(1e-4));
    CHECK(hit.barycentrics.y == doctest::Approx(barycentrics.y).epsilon(1e-4));
    CHECK(hit.distance == doctest::Approx(distance).epsilon(1e-4));
}

constexpr float3 kDown{0.0F, 0.0F, -1.0F};

} // namespace

TEST_CASE("ray queries hit what a BLAS and TLAS hold, through the TLAS's device address") {
    runGpuTest([](GpuContext& gpu) {
        graph::RenderGraph graph(*gpu.resources, *gpu.pipelines, *gpu.bindless);
        graph.setSyncMode(graph::SyncMode::Precise);

        // Geometry 0: an opaque triangle with its right angle at the origin, in z = 0.
        // Geometry 1: a non-opaque unit quad at x in [2, 3], as triangles (0, 1, 2) and (0, 2, 3).
        const std::array<float3, 3> triangle = {float3{0, 0, 0}, float3{1, 0, 0}, float3{0, 1, 0}};
        const std::array<uint32_t, 3> triangleIndices = {0, 1, 2};
        const std::array<float3, 4> quad = {float3{2, 0, 0}, float3{3, 0, 0}, float3{3, 1, 0}, float3{2, 1, 0}};
        const std::array<uint32_t, 6> quadIndices = {0, 1, 2, 0, 2, 3};

        // Frame 1: upload, and build the BLAS.
        std::vector<GpuMesh> meshes;
        std::vector<rhi::TriangleGeometry> geometries;
        rhi::AccelerationStructureHandle blas;
        runFrame(gpu, [&](const rhi::Frame& frame) {
            meshes.push_back(uploadMesh(gpu, graph, "triangle", triangle, triangleIndices));
            meshes.push_back(uploadMesh(gpu, graph, "quad", quad, quadIndices));
            geometries = {geometryOf(gpu, meshes[0], true), geometryOf(gpu, meshes[1], false)};
            blas = buildBlas(gpu, graph, "test blas", {.geometries = geometries, .flags = {.preferFastTrace = true}},
                             meshes);
            requireOk(graph.execute(frame));
        });
        CHECK(graph.trackedResourceCount() > 0);

        // Frame 2: two instances of it (custom indices 7 and 42, the second moved 10 along x), and rays.
        const VkDeviceAddress blasAddress = gpu.resources->accelerationStructure(blas).address;
        const std::array instances = {
            rhi::makeTlasInstance(identity<3, 4>(), 7, 0xFF, blasAddress),
            rhi::makeTlasInstance(makeTranslation({10.0F, 0.0F, 0.0F}), 42, 0xFF, blasAddress),
        };
        const std::array rays = {
            TestRay{.origin = {0.25F, 0.25F, 1.0F}, .direction = kDown}, // the triangle
            TestRay{.origin = {10.25F, 0.5F, 2.0F}, .direction = kDown}, // the moved instance's triangle
            TestRay{.origin = {2.75F, 0.25F, 1.0F}, .direction = kDown}, // the non-opaque quad's first triangle
            TestRay{.origin = {5.0F, 5.0F, 1.0F}, .direction = kDown},   // nothing there
            TestRay{.origin = {0.25F, 0.25F, 1.0F}, .direction = kDown, .tMax = 0.5F}, // stops short
        };
        const std::array blases = {blas};
        const std::vector<RayQueryTestHit> hits = traceRays(gpu, graph, instances, blases, rays);

        // HLSL barycentrics weight the second and third vertices: p = v0 + u (v1 - v0) + v (v2 - v0).
        checkHit(hits[0], 7, 0, 0, {0.25F, 0.25F}, 1.0F);
        CHECK(hits[0].candidates == 0); // opaque: committed without asking
        checkHit(hits[1], 42, 0, 0, {0.25F, 0.5F}, 2.0F);
        checkHit(hits[2], 7, 1, 0, {0.5F, 0.25F}, 1.0F);
        CHECK(hits[2].candidates == 1);
        CHECK(hits[3].committed == 0);
        CHECK(hits[4].committed == 0);
    });
}

TEST_CASE("a compacted BLAS is smaller and still traces the same") {
    runGpuTest([](GpuContext& gpu) {
        graph::RenderGraph graph(*gpu.resources, *gpu.pipelines, *gpu.bindless);
        graph.setSyncMode(graph::SyncMode::Precise);

        // A 32x32 grid of cells over the unit square, two triangles each: cell (i, j) holds triangles 2 (32 j + i)
        // (below its diagonal) and 2 (32 j + i) + 1.
        constexpr uint32_t kCells = 32;
        std::vector<float3> positions;
        for (uint32_t y = 0; y <= kCells; ++y) {
            for (uint32_t x = 0; x <= kCells; ++x) {
                positions.push_back(float3{static_cast<float>(x) / kCells, static_cast<float>(y) / kCells, 0.0F});
            }
        }
        std::vector<uint32_t> indices;
        for (uint32_t y = 0; y < kCells; ++y) {
            for (uint32_t x = 0; x < kCells; ++x) {
                const uint32_t v00 = (y * (kCells + 1)) + x;
                const uint32_t v10 = v00 + 1;
                const uint32_t v01 = v00 + kCells + 1;
                const uint32_t v11 = v01 + 1;
                indices.insert(indices.end(), {v00, v10, v11, v00, v11, v01});
            }
        }

        rhi::CompactionQueries queries =
            requireOk(rhi::CompactionQueries::create(gpu.device, *gpu.frames, 1, "test compaction queries"));
        std::vector<GpuMesh> meshes;
        std::vector<rhi::TriangleGeometry> geometries;
        rhi::AccelerationStructureHandle original;
        runFrame(gpu, [&](const rhi::Frame& frame) {
            meshes.push_back(uploadMesh(gpu, graph, "grid", positions, indices));
            geometries = {geometryOf(gpu, meshes[0], true)};
            original = buildBlas(
                gpu, graph, "grid blas",
                {.geometries = geometries, .flags = {.preferFastTrace = true, .allowCompaction = true}}, meshes);
            const graph::BufferRef blasBuffer =
                graph.importBuffer(gpu.resources->accelerationStructure(original).buffer);
            graph.addPass("query compacted size", {use(blasBuffer, Usage::AccelStructBuildRead)},
                          [&](graph::PassContext& context) -> Result<> {
                              const std::array structures = {&gpu.resources->accelerationStructure(original)};
                              context.commands().writeCompactedSizes(structures, queries);
                              return {};
                          });
            requireOk(graph.execute(frame));
        });
        requireOk(gpu.frames->waitIdle());
        const uint64_t compactedSize = requireOk(queries.read(1)).at(0);
        const uint64_t originalSize = gpu.resources->accelerationStructure(original).desc.size;
        INFO("original ", originalSize, " bytes, compacted ", compactedSize);
        CHECK(compactedSize > 0);
        CHECK(compactedSize < originalSize);

        const rhi::AccelerationStructureHandle compacted = requireOk(gpu.resources->createAccelerationStructure(
            {.name = "grid blas compacted", .type = rhi::AccelerationStructureType::Bottom, .size = compactedSize}));
        runFrame(gpu, [&](const rhi::Frame& frame) {
            const graph::BufferRef source = graph.importBuffer(gpu.resources->accelerationStructure(original).buffer);
            const graph::BufferRef target = graph.importBuffer(gpu.resources->accelerationStructure(compacted).buffer);
            graph.addPass("compact", {use(source, Usage::AccelStructBuildRead), use(target, Usage::AccelStructBuild)},
                          [&](graph::PassContext& context) -> Result<> {
                              context.commands().copyCompacted(gpu.resources->accelerationStructure(original),
                                                               gpu.resources->accelerationStructure(compacted));
                              return {};
                          });
            requireOk(graph.execute(frame));
        });
        // The original goes once the copy's frame retires; the compacted copy stands alone.
        gpu.resources->destroy(original);

        const std::array instances = {
            rhi::makeTlasInstance(identity<3, 4>(), 3, 0xFF, gpu.resources->accelerationStructure(compacted).address)};
        const std::array cells = {std::pair{0U, 0U}, std::pair{31U, 0U}, std::pair{5U, 17U}, std::pair{31U, 31U}};
        std::vector<TestRay> rays;
        rays.reserve(cells.size());
        for (const auto [x, y] : cells) {
            // Below the cell's diagonal: its first triangle.
            rays.push_back(TestRay{
                .origin = {(static_cast<float>(x) + 0.75F) / kCells, (static_cast<float>(y) + 0.25F) / kCells, 1.0F},
                .direction = kDown});
        }
        const std::array blases = {compacted};
        const std::vector<RayQueryTestHit> hits = traceRays(gpu, graph, instances, blases, rays);
        for (size_t i = 0; i < cells.size(); ++i) {
            CAPTURE(i);
            CHECK(hits[i].committed == 1);
            CHECK(hits[i].primitiveIndex == 2 * ((cells[i].second * kCells) + cells[i].first));
            CHECK(hits[i].instanceCustomIndex == 3);
        }
    });
}

TEST_CASE("a refit follows moved vertices") {
    runGpuTest([](GpuContext& gpu) {
        graph::RenderGraph graph(*gpu.resources, *gpu.pipelines, *gpu.bindless);
        graph.setSyncMode(graph::SyncMode::Precise);

        const std::array<float3, 3> before = {float3{0, 0, 0}, float3{1, 0, 0}, float3{0, 1, 0}};
        const std::array<float3, 3> after = {float3{5, 0, 0}, float3{6, 0, 0}, float3{5, 1, 0}};
        const std::array<uint32_t, 3> indices = {0, 1, 2};

        std::vector<GpuMesh> meshes;
        std::vector<rhi::TriangleGeometry> geometries;
        rhi::AccelerationStructureHandle blas;
        rhi::BottomLevelBuild build;
        runFrame(gpu, [&](const rhi::Frame& frame) {
            meshes.push_back(uploadMesh(gpu, graph, "moving", before, indices));
            geometries = {geometryOf(gpu, meshes[0], true)};
            build = {.geometries = geometries, .flags = {.preferFastBuild = true, .allowUpdate = true}};
            blas = buildBlas(gpu, graph, "moving blas", build, meshes);
            requireOk(graph.execute(frame));
        });

        // Overwrite the positions in place (the same buffer the BLAS was built from), then refit.
        const rhi::BufferHandle staging =
            hostBuffer(gpu, "moved positions", std::as_bytes(std::span(after)), VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        const rhi::BuildSizes sizes = rhi::buildSizes(gpu.device, build);
        runFrame(gpu, [&](const rhi::Frame& frame) {
            const graph::BufferRef source = graph.importBuffer(staging);
            const graph::BufferRef positions = graph.importBuffer(meshes[0].positions);
            graph.addPass("move vertices", {use(source, Usage::TransferSrc), use(positions, Usage::TransferDst)},
                          [&](graph::PassContext& context) -> Result<> {
                              context.commands().copyBuffer(context.buffer(source), context.buffer(positions),
                                                            sizeof(after));
                              return {};
                          });
            const graph::BufferRef scratch = scratchBuffer(gpu, graph, "refit scratch", sizes.updateScratch);
            const graph::BufferRef indexBuffer = graph.importBuffer(meshes[0].indices);
            const graph::BufferRef blasBuffer = graph.importBuffer(gpu.resources->accelerationStructure(blas).buffer);
            graph.addPass("refit",
                          {use(positions, Usage::AccelStructBuildInput), use(indexBuffer, Usage::AccelStructBuildInput),
                           use(scratch, Usage::AccelStructScratch), use(blasBuffer, Usage::AccelStructUpdate)},
                          [&](graph::PassContext& context) -> Result<> {
                              context.commands().updateAccelerationStructure(gpu.resources->accelerationStructure(blas),
                                                                             build, context.buffer(scratch).address);
                              return {};
                          });
            requireOk(graph.execute(frame));
        });

        const std::array instances = {
            rhi::makeTlasInstance(identity<3, 4>(), 0, 0xFF, gpu.resources->accelerationStructure(blas).address)};
        const std::array rays = {
            TestRay{.origin = {0.25F, 0.25F, 1.0F}, .direction = kDown}, // where the triangle was
            TestRay{.origin = {5.25F, 0.25F, 1.0F}, .direction = kDown}, // where it is now
        };
        const std::array blases = {blas};
        const std::vector<RayQueryTestHit> hits = traceRays(gpu, graph, instances, blases, rays);
        CHECK(hits[0].committed == 0);
        checkHit(hits[1], 0, 0, 0, {0.25F, 0.25F}, 1.0F);
    });
}
