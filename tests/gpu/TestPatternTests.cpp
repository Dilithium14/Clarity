// The M1 test pattern's motion, checked numerically: its checkers must scroll, not flicker. An earlier version added
// the frame number to the checker parity, which inverted the whole board every few frames; it was only noticed by eye
// in the windowed app.

#include "GpuContext.h"
#include "core/Math.h"
#include "graph/RenderGraph.h"
#include "rhi/CommandList.h"
#include "rhi/PipelineLibrary.h"
#include "shared/DebugStructs.h"

#include <doctest/doctest.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

using namespace vcpt;
using graph::Usage;
using vcpt::test::GpuContext;
using vcpt::test::requireOk;
using vcpt::test::runFrame;
using vcpt::test::runGpuTest;

namespace {

constexpr uint32_t kWidth = 128;
constexpr uint32_t kHeight = 64;
constexpr uint32_t kBorder = 2;
// 0.125 s at the shader's 64 pixels per second.
constexpr float kLaterTime = 0.125F;
constexpr uint32_t kScrollPixels = 8;

// Whether each pixel is in a darkened checker cell. Green is uv.y, times 0.8 in dark cells.
std::vector<bool> darkCells(const std::vector<float4>& pixels) {
    std::vector<bool> dark(pixels.size());
    for (uint32_t y = 0; y < kHeight; ++y) {
        const float base = (static_cast<float>(y) + 0.5F) / static_cast<float>(kHeight);
        for (uint32_t x = 0; x < kWidth; ++x) {
            dark[(y * kWidth) + x] = pixels[(y * kWidth) + x].y / base < 0.9F;
        }
    }
    return dark;
}

} // namespace

TEST_CASE("the test pattern's checkers scroll instead of flickering") {
    runGpuTest([](GpuContext& gpu) {
        const rhi::PipelineHandle pattern = requireOk(
            gpu.pipelines->createCompute({.name = "test pattern", .shader = {.module = "debug.TestPattern"}}));
        graph::RenderGraph graph(*gpu.resources, *gpu.pipelines, *gpu.bindless);

        std::array<const rhi::Buffer*, 2> readbacks{};
        runFrame(gpu, [&](const rhi::Frame& frame) {
            const std::array times = {0.0F, kLaterTime};
            for (size_t index = 0; index < times.size(); ++index) {
                const std::string suffix = index == 0 ? " (now)" : " (later)";
                const graph::ImageRef image = graph.createImage({
                    .name = "pattern" + suffix,
                    .format = VK_FORMAT_R32G32B32A32_SFLOAT,
                    .extent = {.width = kWidth, .height = kHeight},
                    .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                });
                const graph::BufferRef pixels =
                    graph.persistentBuffer({.name = "pixels" + suffix,
                                            .size = uint64_t{kWidth} * kHeight * sizeof(float4),
                                            .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                            .memory = rhi::MemoryUsage::Readback});
                readbacks[index] = &graph.buffer(pixels);
                graph.addPass("pattern" + suffix, {use(image, Usage::ComputeWrite)},
                              [&, image, time = times[index]](graph::PassContext& context) -> Result<> {
                                  const shared::TestPatternParams params{.image = context.image(image).storageSlot,
                                                                         .size = {kWidth, kHeight},
                                                                         .timeSeconds = time};
                                  return context.commands().dispatch(pattern, params, kWidth / 8, kHeight / 8);
                              });
                graph.addPass("copy" + suffix, {use(image, Usage::TransferSrc), use(pixels, Usage::TransferDst)},
                              [image, pixels](graph::PassContext& context) -> Result<> {
                                  context.commands().copyImageToBuffer(context.image(image), context.buffer(pixels));
                                  return {};
                              });
                graph.addPass("readback" + suffix, {use(pixels, Usage::HostRead)},
                              [](graph::PassContext&) -> Result<> { return {}; });
            }
            requireOk(graph.execute(frame));
        });

        requireOk(gpu.frames->waitIdle());
        std::array<std::vector<bool>, 2> dark;
        for (size_t index = 0; index < readbacks.size(); ++index) {
            requireOk(gpu.resources->invalidate(*readbacks[index]));
            std::vector<float4> pixels(size_t{kWidth} * kHeight);
            std::memcpy(pixels.data(), readbacks[index]->mapped, pixels.size() * sizeof(float4));
            dark[index] = darkCells(pixels);
        }

        // Later, every pixel looks like the pixel kScrollPixels to its left did before; and the board did change.
        uint32_t mismatches = 0;
        uint32_t changed = 0;
        for (uint32_t y = kBorder; y < kHeight - kBorder; ++y) {
            for (uint32_t x = kBorder + kScrollPixels; x < kWidth - kBorder; ++x) {
                const size_t later = (y * kWidth) + x;
                mismatches += dark[1][later] != dark[0][later - kScrollPixels] ? 1U : 0U;
                changed += dark[1][later] != dark[0][later] ? 1U : 0U;
            }
        }
        CHECK(mismatches == 0);
        CHECK(changed > 0);
    });
}
