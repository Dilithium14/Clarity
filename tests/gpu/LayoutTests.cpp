// The generated code's view of a shared struct, read back from the GPU: proof that C++ and Slang agree on scalar
// layout in practice (reflection could agree and codegen still differ), and on matrix storage order (decision 0005).

#include "GpuContext.h"
#include "core/Math.h"
#include "graph/RenderGraph.h"
#include "rhi/CommandList.h"
#include "rhi/PipelineLibrary.h"
#include "shared/TestStructs.h"

#include <doctest/doctest.h>

#include <array>
#include <cstdint>
#include <cstring>

using namespace vcpt;
using graph::Usage;
using vcpt::test::GpuContext;
using vcpt::test::requireOk;
using vcpt::test::runFrame;
using vcpt::test::runGpuTest;

TEST_CASE("a shader reads every field of a shared struct where C++ put it, matrices included") {
    runGpuTest([](GpuContext& gpu) {
        const rhi::PipelineHandle probe = requireOk(
            gpu.pipelines->createCompute({.name = "layout probe", .shader = {.module = "tests.LayoutProbe"}}));
        graph::RenderGraph graph(*gpu.resources, *gpu.pipelines, *gpu.bindless);
        graph.setSyncMode(graph::SyncMode::Precise);

        // No symmetric entries, so a transposed read gives a different answer.
        const float4x4 transform{{
            float4{1.0F, 2.0F, 3.0F, 4.0F},
            float4{5.0F, 6.0F, 7.0F, 8.0F},
            float4{9.0F, 10.0F, 11.0F, 12.0F},
            float4{13.0F, 14.0F, 15.0F, 16.0F},
        }};
        const float3x4 affine = mulAffine(makeTranslation({10.0F, 20.0F, 30.0F}), makeScale({2.0F, 3.0F, 4.0F}));
        const float4 column{1.0F, -2.0F, 3.0F, 1.0F};

        constexpr uint32_t kResultCount = 17;
        const rhi::Buffer* readback = nullptr;
        runFrame(gpu, [&](const rhi::Frame& frame) {
            const graph::BufferRef results = graph.persistentBuffer(
                {.name = "probe results", .size = kResultCount * sizeof(float), .memory = rhi::MemoryUsage::Readback});
            readback = &graph.buffer(results);
            graph.addPass("probe", {use(results, Usage::ComputeWrite)}, [&, results](graph::PassContext& context) {
                const shared::LayoutProbeParams params{
                    .first = 1.5F,
                    .vector3 = {2.5F, 3.5F, 4.5F},
                    .afterVector3 = 5.5F,
                    .pad0 = 0,
                    .output = context.buffer(results).address,
                    .transform = transform,
                    .affine = affine,
                    .column = column,
                    .pair = {7, 9},
                    .signedValue = -7,
                    .pad1 = 0,
                };
                return context.commands().dispatch(probe, params, 1);
            });
            graph.addPass("readback", {use(results, Usage::HostRead)},
                          [](graph::PassContext&) -> Result<> { return {}; });
            requireOk(graph.execute(frame));
        });

        requireOk(gpu.frames->waitIdle());
        requireOk(gpu.resources->invalidate(*readback));
        std::array<float, kResultCount> result{};
        std::memcpy(result.data(), readback->mapped, sizeof(result));

        CHECK(result[0] == 1.5F);
        CHECK(result[1] == 2.5F);
        CHECK(result[2] == 3.5F);
        CHECK(result[3] == 4.5F);
        CHECK(result[4] == 5.5F);

        const float4 transformed = mul(transform, column);
        CHECK(float4{result[5], result[6], result[7], result[8]} == transformed);
        CHECK(result[9] == 8.0F); // row 1, column 3

        const float3 moved = transformPoint(affine, float3{column.x, column.y, column.z});
        CHECK(float3{result[10], result[11], result[12]} == moved);
        CHECK(result[13] == 30.0F); // the translation's z

        CHECK(result[14] == 7.0F);
        CHECK(result[15] == 9.0F);
        CHECK(result[16] == -7.0F);
    });
}
