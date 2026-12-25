// The render graph executing real work under core and synchronization validation, in both sync modes. A missing or
// wrong barrier shows up as a validation message (which fails the test) or as wrong data read back.

#include "GpuContext.h"
#include "core/Math.h"
#include "graph/RenderGraph.h"
#include "rhi/CommandList.h"
#include "rhi/FrameScheduler.h"
#include "rhi/GpuTimer.h"
#include "rhi/PipelineLibrary.h"
#include "rhi/ResourceManager.h"
#include "shared/TestStructs.h"

#include <doctest/doctest.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

using namespace vcpt;
using graph::Usage;
using shared::WriteImageParams;
using shared::WriteValuesParams;
using vcpt::test::GpuContext;
using vcpt::test::requireOk;
using vcpt::test::runFrame;
using vcpt::test::runGpuTest;

namespace {

constexpr uint32_t kValueCount = 256;
// The out-of-bounds test's buffer, in values; its dispatch writes twice as many.
constexpr uint32_t kAllocated = 64;

graph::SyncMode syncModeForSubcase() {
    graph::SyncMode mode = graph::SyncMode::Precise;
    SUBCASE("precise barriers") {
        mode = graph::SyncMode::Precise;
    }
    SUBCASE("conservative barriers") {
        mode = graph::SyncMode::Conservative;
    }
    return mode;
}

std::vector<uint32_t> readValues(GpuContext& gpu, const rhi::Buffer& buffer, uint32_t count) {
    requireOk(gpu.frames->waitIdle());
    requireOk(gpu.resources->invalidate(buffer));
    std::vector<uint32_t> values(count);
    std::memcpy(values.data(), buffer.mapped, count * sizeof(uint32_t));
    return values;
}

// A pass whose only job is to declare that the CPU reads `buffer` once the frame completes.
void addReadback(graph::RenderGraph& graph, graph::BufferRef buffer) {
    graph.addPass("readback", {use(buffer, Usage::HostRead)}, [](graph::PassContext&) -> Result<> { return {}; });
}

} // namespace

TEST_CASE("a dispatch writes a buffer that the CPU reads back") {
    const graph::SyncMode mode = syncModeForSubcase();
    runGpuTest([mode](GpuContext& gpu) {
        const rhi::PipelineHandle writeValues = requireOk(
            gpu.pipelines->createCompute({.name = "write values", .shader = {.module = "tests.WriteValues"}}));
        graph::RenderGraph graph(*gpu.resources, *gpu.pipelines, *gpu.bindless);
        graph.setSyncMode(mode);

        const rhi::Buffer* readback = nullptr;
        runFrame(gpu, [&](const rhi::Frame& frame) {
            const graph::BufferRef values = graph.persistentBuffer(
                {.name = "values", .size = kValueCount * sizeof(uint32_t), .memory = rhi::MemoryUsage::Readback});
            readback = &graph.buffer(values);
            graph.addPass("write values", {use(values, Usage::ComputeWrite)},
                          [&, values](graph::PassContext& context) -> Result<> {
                              const WriteValuesParams params{
                                  .output = context.buffer(values).address, .value = 1000, .count = kValueCount};
                              return context.commands().dispatch(writeValues, params, kValueCount / 64);
                          });
            addReadback(graph, values);
            requireOk(graph.execute(frame));
        });

        const std::vector<uint32_t> values = readValues(gpu, *readback, kValueCount);
        for (uint32_t index = 0; index < kValueCount; ++index) {
            REQUIRE(values[index] == 1000 + index);
        }
    });
}

// The frame reaches most buffers through raw device addresses in parameter structs, which core validation can't see;
// GPU-assisted validation (--gpu-av, VCPT_GPU_AV=1) instruments the shaders to check them. This proves it catches a
// write past a buffer's end on this driver and layer, so a clean GPU-AV run means something: the dispatch writes 128
// values into a buffer of 64.
TEST_CASE("GPU-assisted validation reports a shader write past a buffer's end") {
    runGpuTest(
        [](GpuContext& gpu) {
            const rhi::PipelineHandle writeValues = requireOk(
                gpu.pipelines->createCompute({.name = "write values", .shader = {.module = "tests.WriteValues"}}));
            graph::RenderGraph graph(*gpu.resources, *gpu.pipelines, *gpu.bindless);
            graph.setSyncMode(graph::SyncMode::Precise);
            runFrame(gpu, [&](const rhi::Frame& frame) {
                const graph::BufferRef values = graph.persistentBuffer(
                    {.name = "values", .size = kAllocated * sizeof(uint32_t), .memory = rhi::MemoryUsage::Readback});
                graph.addPass("write values past the end", {use(values, Usage::ComputeWrite)},
                              [&, values](graph::PassContext& context) -> Result<> {
                                  const WriteValuesParams params{
                                      .output = context.buffer(values).address, .value = 1, .count = 2 * kAllocated};
                                  return context.commands().dispatch(writeValues, params, 2 * kAllocated / 64);
                              });
                addReadback(graph, values);
                requireOk(graph.execute(frame));
            });
            requireOk(gpu.frames->waitIdle());
        },
        {.gpuAssistedValidation = true, .expectValidationErrors = true});
}

// A persistent buffer's owner learns when it must clear it (the radiance cache, decision 0053): a GPU-only buffer's
// contents are invalid on the frame that creates it, valid once a frame wrote it, and invalid again when a changed
// description recreates it.
TEST_CASE("a persistent buffer reports whether it holds contents") {
    runGpuTest([](GpuContext& gpu) {
        graph::RenderGraph graph(*gpu.resources, *gpu.pipelines, *gpu.bindless);
        std::vector<bool> valid;
        for (const uint64_t size : {64U, 64U, 64U, 128U, 128U}) {
            runFrame(gpu, [&](const rhi::Frame& frame) {
                const graph::BufferRef kept =
                    graph.persistentBuffer({.name = "kept", .size = size, .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT});
                valid.push_back(graph.contentsValid(kept));
                graph.addPass("clear", {use(kept, Usage::TransferDst)},
                              [kept](graph::PassContext& context) -> Result<> {
                                  context.commands().fillBuffer(context.buffer(kept), 0);
                                  return {};
                              });
                requireOk(graph.execute(frame));
            });
        }
        CHECK(valid == std::vector<bool>{false, true, true, false, true});
    });
}

TEST_CASE("a compute shader writes a bindless storage image that is copied back") {
    const graph::SyncMode mode = syncModeForSubcase();
    runGpuTest([mode](GpuContext& gpu) {
        const rhi::PipelineHandle writeImage =
            requireOk(gpu.pipelines->createCompute({.name = "write image", .shader = {.module = "tests.WriteImage"}}));
        graph::RenderGraph graph(*gpu.resources, *gpu.pipelines, *gpu.bindless);
        graph.setSyncMode(mode);

        constexpr uint32_t kSize = 16;
        constexpr float4 kColor{0.5F, 0.25F, 2.0F, 1.0F};
        const rhi::Buffer* readback = nullptr;
        runFrame(gpu, [&](const rhi::Frame& frame) {
            const graph::ImageRef image = graph.createImage({
                .name = "pattern",
                .format = VK_FORMAT_R32G32B32A32_SFLOAT,
                .extent = {.width = kSize, .height = kSize},
                .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            });
            const graph::BufferRef pixels = graph.persistentBuffer({.name = "pixels",
                                                                    .size = uint64_t{kSize} * kSize * sizeof(float4),
                                                                    .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                                                    .memory = rhi::MemoryUsage::Readback});
            readback = &graph.buffer(pixels);
            graph.addPass("write image", {use(image, Usage::ComputeWrite)},
                          [&, image](graph::PassContext& context) -> Result<> {
                              const WriteImageParams params{
                                  .image = context.image(image).storageSlot, .size = {kSize, kSize}, .color = kColor};
                              return context.commands().dispatch(writeImage, params, kSize / 8, kSize / 8);
                          });
            graph.addPass("copy to buffer", {use(image, Usage::TransferSrc), use(pixels, Usage::TransferDst)},
                          [image, pixels](graph::PassContext& context) -> Result<> {
                              context.commands().copyImageToBuffer(context.image(image), context.buffer(pixels));
                              return {};
                          });
            addReadback(graph, pixels);
            requireOk(graph.execute(frame));
        });

        requireOk(gpu.frames->waitIdle());
        requireOk(gpu.resources->invalidate(*readback));
        std::vector<float4> pixels(size_t{kSize} * kSize);
        std::memcpy(pixels.data(), readback->mapped, pixels.size() * sizeof(float4));
        for (uint32_t y = 0; y < kSize; ++y) {
            for (uint32_t x = 0; x < kSize; ++x) {
                const float4 expected = kColor * float4{static_cast<float>(x), static_cast<float>(y), 1.0F, 1.0F};
                REQUIRE(pixels[y * kSize + x] == expected);
            }
        }
    });
}

TEST_CASE("each frame reads the history version the previous frame wrote") {
    const graph::SyncMode mode = syncModeForSubcase();
    runGpuTest([mode](GpuContext& gpu) {
        const rhi::PipelineHandle writeValues = requireOk(
            gpu.pipelines->createCompute({.name = "write values", .shader = {.module = "tests.WriteValues"}}));
        graph::RenderGraph graph(*gpu.resources, *gpu.pipelines, *gpu.bindless);
        graph.setSyncMode(mode);

        // Frame f writes 100 * f + i into the history's current version, after copying its previous version out.
        const auto runHistoryFrame = [&](uint32_t frameIndex, uint64_t size, bool& previousValid) {
            const rhi::Buffer* readback = nullptr;
            runFrame(gpu, [&](const rhi::Frame& frame) {
                const graph::HistoryBuffer history =
                    graph.historyBuffer({.name = "history", .size = size, .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT});
                previousValid = history.previousValid;
                const graph::BufferRef seen = graph.persistentBuffer({.name = "seen",
                                                                      .size = kValueCount * sizeof(uint32_t),
                                                                      .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                                                      .memory = rhi::MemoryUsage::Readback});
                readback = &graph.buffer(seen);
                graph.addPass("copy previous",
                              {use(history.previous, Usage::TransferSrc), use(seen, Usage::TransferDst)},
                              [history, seen](graph::PassContext& context) -> Result<> {
                                  context.commands().copyBuffer(context.buffer(history.previous), context.buffer(seen),
                                                                kValueCount * sizeof(uint32_t));
                                  return {};
                              });
                graph.addPass("write current", {use(history.current, Usage::ComputeWrite)},
                              [&, history, frameIndex](graph::PassContext& context) -> Result<> {
                                  const WriteValuesParams params{.output = context.buffer(history.current).address,
                                                                 .value = 100 * frameIndex,
                                                                 .count = kValueCount};
                                  return context.commands().dispatch(writeValues, params, kValueCount / 64);
                              });
                addReadback(graph, seen);
                requireOk(graph.execute(frame));
            });
            return readValues(gpu, *readback, kValueCount);
        };

        bool previousValid = true;
        const uint64_t size = kValueCount * sizeof(uint32_t);
        std::vector<uint32_t> seen = runHistoryFrame(0, size, previousValid);
        CHECK_FALSE(previousValid);
        CHECK(seen == std::vector<uint32_t>(kValueCount, 0)); // the graph cleared the never-written version

        for (uint32_t frameIndex = 1; frameIndex <= 3; ++frameIndex) {
            CAPTURE(frameIndex);
            seen = runHistoryFrame(frameIndex, size, previousValid);
            CHECK(previousValid);
            for (uint32_t index = 0; index < kValueCount; ++index) {
                REQUIRE(seen[index] == 100 * (frameIndex - 1) + index);
            }
        }

        // A new size recreates both versions: the previous one is invalid again.
        seen = runHistoryFrame(4, size * 2, previousValid);
        CHECK_FALSE(previousValid);
        CHECK(seen == std::vector<uint32_t>(kValueCount, 0));
    });
}

TEST_CASE("graph errors stop the frame and name the problem") {
    runGpuTest([](GpuContext& gpu) {
        graph::RenderGraph graph(*gpu.resources, *gpu.pipelines, *gpu.bindless);
        const rhi::BufferDesc desc{.name = "data", .size = 64, .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT};

        // A validation error: nothing is recorded.
        runFrame(gpu, [&](const rhi::Frame& frame) {
            const graph::BufferRef data = graph.createBuffer(desc);
            graph.addPass("read too early", {use(data, Usage::ComputeRead)},
                          [](graph::PassContext&) -> Result<> { return {}; });
            const Result<> result = graph.execute(frame);
            REQUIRE_FALSE(result.has_value());
            CHECK(result.error().message.find("reads 'data'") != std::string::npos);
        });

        // A pass that fails: the error names it.
        runFrame(gpu, [&](const rhi::Frame& frame) {
            const graph::BufferRef data = graph.createBuffer(desc);
            graph.markOutput(data);
            graph.addPass("failing pass", {use(data, Usage::TransferDst)},
                          [](graph::PassContext&) -> Result<> { return makeError("out of luck"); });
            const Result<> result = graph.execute(frame);
            REQUIRE_FALSE(result.has_value());
            CHECK(result.error().message == "pass 'failing pass': out of luck");
        });

        // The graph is usable again on the next frame.
        runFrame(gpu, [&](const rhi::Frame& frame) {
            const graph::BufferRef data = graph.createBuffer(desc);
            graph.markOutput(data);
            graph.addPass("fill", {use(data, Usage::TransferDst)}, [data](graph::PassContext& context) -> Result<> {
                context.commands().fillBuffer(context.buffer(data), 7);
                return {};
            });
            requireOk(graph.execute(frame));
        });
    });
}

TEST_CASE("transient resources are freed once a frame stops declaring them") {
    runGpuTest([](GpuContext& gpu) {
        graph::RenderGraph graph(*gpu.resources, *gpu.pipelines, *gpu.bindless);
        const auto declareFill = [&graph](const rhi::Frame& frame, bool withTransient) {
            const graph::BufferRef kept =
                graph.persistentBuffer({.name = "kept", .size = 64, .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT});
            std::vector<graph::Access> accesses{use(kept, Usage::TransferDst)};
            graph::BufferRef temporary;
            if (withTransient) {
                temporary =
                    graph.createBuffer({.name = "temporary", .size = 64, .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT});
                graph.markOutput(temporary);
                accesses.push_back(use(temporary, Usage::TransferDst));
            }
            graph.addPass("fill", std::move(accesses),
                          [kept, temporary, withTransient](graph::PassContext& context) -> Result<> {
                              context.commands().fillBuffer(context.buffer(kept), 1);
                              if (withTransient) {
                                  context.commands().fillBuffer(context.buffer(temporary), 2);
                              }
                              return {};
                          });
            requireOk(graph.execute(frame));
        };

        runFrame(gpu, [&](const rhi::Frame& frame) { declareFill(frame, true); });
        CHECK(graph.pooledResourceCount() == 2);
        runFrame(gpu, [&](const rhi::Frame& frame) { declareFill(frame, true); });
        CHECK(graph.pooledResourceCount() == 2);
        CHECK(gpu.resources->bufferCount() == 2);

        runFrame(gpu, [&](const rhi::Frame& frame) { declareFill(frame, false); });
        CHECK(graph.pooledResourceCount() == 1);
        CHECK(gpu.resources->bufferCount() == 1);

        // A released persistent resource stays while frames declare it, then goes like a transient.
        graph.releasePersistent("kept");
        graph.releasePersistent("never declared");
        runFrame(gpu, [&](const rhi::Frame& frame) { declareFill(frame, false); });
        CHECK(graph.pooledResourceCount() == 1);
        runFrame(gpu, [&](const rhi::Frame& frame) {
            graph.addPass("nothing", {}, [](graph::PassContext&) -> Result<> { return {}; });
            requireOk(graph.execute(frame));
        });
        CHECK(graph.pooledResourceCount() == 0);
        requireOk(gpu.frames->waitIdle());
        CHECK(gpu.resources->bufferCount() == 0);
    });
}

TEST_CASE("passes are timed on the GPU and report their declared bytes per pixel") {
    runGpuTest([](GpuContext& gpu) {
        graph::RenderGraph graph(*gpu.resources, *gpu.pipelines, *gpu.bindless);
        constexpr uint64_t kBytes = 1U << 20U;
        const auto recordFrame = [&graph](const rhi::Frame& frame) {
            graph.setRenderExtent({.width = 256, .height = 256});
            const graph::BufferRef source =
                graph.persistentBuffer({.name = "source",
                                        .size = kBytes,
                                        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT});
            const graph::BufferRef destination = graph.persistentBuffer(
                {.name = "destination", .size = kBytes, .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT});
            graph.addPass("fill", {use(source, Usage::TransferDst)}, [source](graph::PassContext& context) -> Result<> {
                context.commands().fillBuffer(context.buffer(source), 3);
                return {};
            });
            graph.addPass("copy", {use(source, Usage::TransferSrc), use(destination, Usage::TransferDst)},
                          [source, destination](graph::PassContext& context) -> Result<> {
                              context.commands().copyBuffer(context.buffer(source), context.buffer(destination),
                                                            kBytes);
                              return {};
                          });
            requireOk(graph.execute(frame));
        };

        // Timings arrive once a frame's slot comes around again.
        for (uint32_t frame = 0; frame < rhi::kFramesInFlight; ++frame) {
            runFrame(gpu, recordFrame);
            CHECK(gpu.frames->lastTimings().empty());
        }
        runFrame(gpu, recordFrame);
        const std::vector<rhi::PassTiming>& timings = gpu.frames->lastTimings();
        REQUIRE(timings.size() == 2);
        CHECK(gpu.frames->lastTimingsFrame() == 0);
        CHECK(timings[0].name == "fill");
        CHECK(timings[0].declaredBytes == kBytes);
        CHECK(timings[1].name == "copy");
        CHECK(timings[1].declaredBytes == 2 * kBytes);
        for (const rhi::PassTiming& timing : timings) {
            CAPTURE(timing.name);
            CHECK(timing.pixels == 256 * 256);
            CHECK(timing.milliseconds >= 0.0);
            CHECK(timing.milliseconds < 100.0);
        }
    });
}

TEST_CASE("an imported buffer keeps its state across frames, and is forgotten once destroyed") {
    runGpuTest([](GpuContext& gpu) {
        const rhi::PipelineHandle writeValues = requireOk(
            gpu.pipelines->createCompute({.name = "write values", .shader = {.module = "tests.WriteValues"}}));
        graph::RenderGraph graph(*gpu.resources, *gpu.pipelines, *gpu.bindless);
        graph.setSyncMode(graph::SyncMode::Precise);
        const rhi::BufferHandle values =
            requireOk(gpu.resources->createBuffer({.name = "test imported values",
                                                   .size = kValueCount * sizeof(uint32_t),
                                                   .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT}));
        const rhi::BufferHandle readback =
            requireOk(gpu.resources->createBuffer({.name = "test imported readback",
                                                   .size = kValueCount * sizeof(uint32_t),
                                                   .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                                   .memory = rhi::MemoryUsage::Readback}));

        // Frame 1 writes the GPU-only buffer. Importing it twice gives the same reference.
        runFrame(gpu, [&](const rhi::Frame& frame) {
            const graph::BufferRef imported = graph.importBuffer(values);
            CHECK(graph.importBuffer(values).index == imported.index);
            graph.addPass("write", {use(imported, Usage::ComputeWrite)}, [&](graph::PassContext& context) -> Result<> {
                const WriteValuesParams params{
                    .output = context.buffer(imported).address, .value = 77, .count = kValueCount};
                return context.commands().dispatch(writeValues, params, kValueCount / 64);
            });
            requireOk(graph.execute(frame));
        });
        CHECK(graph.trackedResourceCount() == 1);

        // Frame 2 reads it without writing it: valid only because frame 1's write was carried over.
        runFrame(gpu, [&](const rhi::Frame& frame) {
            const graph::BufferRef source = graph.importBuffer(values);
            const graph::BufferRef target = graph.importBuffer(readback);
            graph.addPass("copy", {use(source, Usage::TransferSrc), use(target, Usage::TransferDst)},
                          [&](graph::PassContext& context) -> Result<> {
                              context.commands().copyBuffer(context.buffer(source), context.buffer(target),
                                                            kValueCount * sizeof(uint32_t));
                              return {};
                          });
            addReadback(graph, target);
            requireOk(graph.execute(frame));
        });
        const std::vector<uint32_t> read = readValues(gpu, gpu.resources->buffer(readback), kValueCount);
        CHECK(read[0] == 77);
        CHECK(read[kValueCount - 1] == 77 + kValueCount - 1);

        // A fresh GPU-only buffer read before any write is an error, as for any resource.
        const rhi::BufferHandle unwritten = requireOk(gpu.resources->createBuffer(
            {.name = "test unwritten", .size = 256, .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT}));
        runFrame(gpu, [&](const rhi::Frame& frame) {
            const graph::BufferRef source = graph.importBuffer(unwritten);
            const graph::BufferRef target = graph.importBuffer(readback);
            graph.addPass("copy unwritten", {use(source, Usage::TransferSrc), use(target, Usage::TransferDst)},
                          [](graph::PassContext&) -> Result<> { return {}; });
            const Result<> executed = graph.execute(frame);
            REQUIRE_FALSE(executed.has_value());
            CHECK(executed.error().message.find("test unwritten") != std::string::npos);
        });

        gpu.resources->destroy(values);
        gpu.resources->destroy(unwritten);
        runFrame(gpu, [&](const rhi::Frame& frame) { requireOk(graph.execute(frame)); });
        CHECK(graph.trackedResourceCount() == 1); // only the readback buffer is left
    });
}

// The video memory check (decision 0231): a sizing graph collects a frame's resources without creating any, and the
// graph frees what that frame won't keep before it runs. A persistent resource stays, a resized one goes, and a history
// pair released this way starts over.
TEST_CASE("a sizing graph creates nothing, and the graph releases what the sized frame doesn't keep") {
    runGpuTest([](GpuContext& gpu) {
        graph::RenderGraph graph(*gpu.resources, *gpu.pipelines, *gpu.bindless);
        const auto declare = [](graph::RenderGraph& target, uint32_t side, bool withHistory) {
            const graph::BufferRef kept =
                target.persistentBuffer({.name = "kept", .size = 64, .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT});
            const graph::ImageRef image =
                target.createImage({.name = "sized",
                                    .format = VK_FORMAT_R16G16B16A16_SFLOAT,
                                    .extent = {.width = side, .height = side},
                                    .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT});
            target.markOutput(image);
            std::vector<graph::Access> accesses{use(kept, Usage::TransferDst), use(image, Usage::TransferDst)};
            graph::HistoryBuffer history;
            if (withHistory) {
                history =
                    target.historyBuffer({.name = "history", .size = 256, .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT});
                accesses.push_back(use(history.current, Usage::TransferDst));
            }
            target.addPass("fill", std::move(accesses),
                           [kept, image, history, withHistory](graph::PassContext& context) -> Result<> {
                               context.commands().fillBuffer(context.buffer(kept), 1);
                               context.commands().clearImage(context.image(image), VkClearColorValue{});
                               if (withHistory) {
                                   context.commands().fillBuffer(context.buffer(history.current), 2);
                               }
                               return {};
                           });
            return history.previousValid;
        };
        runFrame(gpu, [&](const rhi::Frame& frame) {
            CHECK_FALSE(declare(graph, 16, true));
            requireOk(graph.execute(frame));
        });
        runFrame(gpu, [&](const rhi::Frame& frame) {
            CHECK(declare(graph, 16, true));
            requireOk(graph.execute(frame));
        });
        requireOk(gpu.frames->waitIdle());
        const size_t buffers = gpu.resources->bufferCount();
        const size_t images = gpu.resources->imageCount();

        graph::RenderGraph sizing(*gpu.resources, *gpu.pipelines, *gpu.bindless, graph::GraphMode::Sizing);
        static_cast<void>(declare(sizing, 32, false));
        const std::vector<graph::ResourceFootprint> next = requireOk(sizing.takeSizing());
        CHECK(next.size() == 2);
        CHECK(gpu.resources->bufferCount() == buffers);
        CHECK(gpu.resources->imageCount() == images);

        const graph::MemoryProjection projection = graph::projectMemory(graph.footprint(), next);
        CHECK(projection.kept == 64);
        CHECK(projection.freeable == (16 * 16 * 8) + (2 * 256));
        CHECK(projection.added == 32 * 32 * 8);
        CHECK(graph.releaseUnmatched(next) == projection.freeable);
        CHECK(graph.pooledResourceCount() == 1);
        requireOk(gpu.frames->waitIdle());
        CHECK(gpu.resources->bufferCount() == buffers - 2);
        CHECK(gpu.resources->imageCount() == images - 1);

        // The history pair starts over; the persistent buffer kept its contents.
        runFrame(gpu, [&](const rhi::Frame& frame) {
            CHECK_FALSE(declare(graph, 32, true));
            requireOk(graph.execute(frame));
        });
    });
}

// The address audit: a pass writing through a pointer it doesn't declare, right after another pass wrote the same
// buffer, gets no barrier in precise mode, and the audit names both passes. When the pass also declares a read of
// something the first pass wrote, that dependency's barrier is global and orders the pointer too.
TEST_CASE("the address audit reports a pointer no barrier orders, and not one another dependency's barrier covers") {
    runGpuTest([](GpuContext& gpu) {
        const rhi::PipelineHandle writeValues = requireOk(
            gpu.pipelines->createCompute({.name = "write values", .shader = {.module = "tests.WriteValues"}}));
        graph::RenderGraph graph(*gpu.resources, *gpu.pipelines, *gpu.bindless);
        graph.setSyncMode(graph::SyncMode::Precise);
        graph.setCheckAddresses(true);
        const auto frame = [&](bool declaresDependency) {
            runFrame(gpu, [&](const rhi::Frame& frame) {
                const auto values = [&](const char* name) {
                    const graph::BufferRef buffer =
                        graph.createBuffer({.name = name, .size = kValueCount * sizeof(uint32_t)});
                    graph.markOutput(buffer);
                    return buffer;
                };
                const graph::BufferRef shared = values("shared");
                const graph::BufferRef other = values("other");
                const graph::BufferRef own = values("own");
                const auto write = [&](graph::PassContext& context, graph::BufferRef target) {
                    const WriteValuesParams params{
                        .output = context.buffer(target).address, .value = 1, .count = kValueCount};
                    return context.commands().dispatch(writeValues, params, kValueCount / 64);
                };
                graph.addPass("first writer", {use(shared, Usage::ComputeWrite), use(other, Usage::ComputeWrite)},
                              [&, shared, other](graph::PassContext& context) -> Result<> {
                                  if (auto written = write(context, shared); !written) {
                                      return written;
                                  }
                                  return write(context, other);
                              });
                std::vector<graph::Access> accesses{use(own, Usage::ComputeWrite)};
                if (declaresDependency) {
                    accesses.push_back(use(other, Usage::ComputeRead));
                }
                graph.addPass("stray writer", std::move(accesses),
                              [&, own, shared](graph::PassContext& context) -> Result<> {
                                  if (auto written = write(context, own); !written) {
                                      return written;
                                  }
                                  return write(context, shared); // undeclared
                              });
                requireOk(graph.execute(frame));
            });
        };
        frame(true);
        CHECK(graph.addressFindings().empty());
        frame(false);
        REQUIRE(graph.addressFindings().size() == 1);
        const std::string& finding = *graph.addressFindings().begin();
        CHECK(finding.find("'stray writer'") != std::string::npos);
        CHECK(finding.find("'shared'") != std::string::npos);
        CHECK(finding.find("'first writer'") != std::string::npos);
    });
}
