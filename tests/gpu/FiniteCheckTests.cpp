// The NaN and Inf check (renderer/FiniteCheck): a non-finite pixel injected into an image is found at its coordinate
// with its value, attributed to the first check that saw it, and reported for its frame only.

#include "GpuContext.h"
#include "GpuKernels.h"
#include "graph/RenderGraph.h"
#include "renderer/FiniteCheck.h"
#include "rhi/CommandList.h"
#include "rhi/FrameScheduler.h"
#include "rhi/ResourceManager.h"
#include "shared/TestStructs.h"

#include <doctest/doctest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace vcpt;
using graph::Usage;
using vcpt::test::GpuContext;
using vcpt::test::requireOk;
using vcpt::test::runFrame;
using vcpt::test::runGpuTest;

namespace {

constexpr VkExtent2D kExtent{.width = 37, .height = 21}; // not a multiple of the group size

// What one frame writes into each of its two checked images: nothing bad, or one pixel's value.
struct Injection {
    std::optional<uint2> bad;
    float4 value;
};

} // namespace

TEST_CASE("the finite check finds an injected NaN or Inf, names its check and its pixel, and only for its frame") {
    runGpuTest([](GpuContext& gpu) {
        graph::RenderGraph graph(*gpu.resources, *gpu.pipelines, *gpu.bindless);
        graph.setSyncMode(graph::SyncMode::Precise);
        renderer::FiniteCheck check = requireOk(renderer::FiniteCheck::create(*gpu.resources, *gpu.pipelines));
        const rhi::PipelineHandle inject = createKernel(gpu, "tests.FiniteInject");
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const float inf = std::numeric_limits<float>::infinity();

        // Frame by frame, what the first image ("a") and the second ("b") get.
        const std::vector<std::pair<Injection, Injection>> frames = {
            {{}, {.bad = uint2{5, 7}, .value = {1.0F, nan, 1.0F, 1.0F}}}, // b has a NaN in green
            {{}, {}},                                                     // a clean frame between bad ones
            {{.bad = uint2{36, 20}, .value = {-inf, 0.0F, 0.0F, 1.0F}},   // the corner pixel, in a: a finds it first
             {.bad = uint2{0, 0}, .value = {nan, nan, nan, nan}}},
            {{}, {.bad = uint2{12, 3}, .value = {1.0F, 1.0F, 1.0F, inf}}}, // alpha counts too
        };
        std::vector<renderer::FiniteReport> reports;
        std::vector<uint64_t> frameNumbers;
        for (const auto& [a, b] : frames) {
            runFrame(gpu, [&](const rhi::Frame& frame) {
                frameNumbers.push_back(frame.number);
                if (std::optional<renderer::FiniteReport> report = check.beginFrame(graph, frame)) {
                    reports.push_back(std::move(*report));
                }
                for (const auto& [name, injection] : {std::pair{"a", a}, std::pair{"b", b}}) {
                    const graph::ImageRef image = graph.createImage({
                        .name = std::string("finite test ") + name,
                        .format = VK_FORMAT_R32G32B32A32_SFLOAT,
                        .extent = kExtent,
                        .usage = VK_IMAGE_USAGE_STORAGE_BIT,
                    });
                    graph.addPass("inject", {use(image, Usage::ComputeWrite)},
                                  [&, image, injection](graph::PassContext& context) -> Result<> {
                                      // Out of range when there's nothing to inject.
                                      const shared::FiniteInjectParams params{
                                          .image = context.image(image).storageSlot,
                                          .size = {kExtent.width, kExtent.height},
                                          .bad = injection.bad.value_or(uint2{~0U, ~0U}),
                                          .pad0 = 0,
                                          .badValue = injection.value,
                                      };
                                      return context.commands().dispatch(inject, params, (kExtent.width + 7) / 8,
                                                                         (kExtent.height + 7) / 8);
                                  });
                    check.declareCheck(graph, image, kExtent, std::string("check ") + name);
                }
                check.endFrame(graph);
                requireOk(graph.execute(frame));
            });
        }
        requireOk(gpu.frames->waitIdle());
        for (renderer::FiniteReport& report : check.drain()) {
            reports.push_back(std::move(report));
        }

        REQUIRE(reports.size() == 3);
        CHECK(reports[0].frame == frameNumbers[0]);
        CHECK(reports[0].check == "check b");
        CHECK(reports[0].x == 5);
        CHECK(reports[0].y == 7);
        CHECK(std::isnan(reports[0].value.y));
        CHECK(reports[0].badPixels == 1);

        CHECK(reports[1].frame == frameNumbers[2]);
        CHECK(reports[1].check == "check a"); // the earlier pass claims the report
        CHECK(reports[1].x == 36);
        CHECK(reports[1].y == 20);
        CHECK(reports[1].value.x == -inf);
        CHECK(reports[1].badPixels == 2); // and every check counts

        CHECK(reports[2].frame == frameNumbers[3]);
        CHECK(reports[2].check == "check b");
        CHECK(reports[2].x == 12);
        CHECK(reports[2].y == 3);
        CHECK(reports[2].value.w == inf);
        CHECK(reports[2].badPixels == 1);
    });
}
