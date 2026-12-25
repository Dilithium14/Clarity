#include "GpuContext.h"
#include "rhi/BindlessSet.h"
#include "rhi/FrameScheduler.h"
#include "rhi/PipelineLibrary.h"
#include "rhi/ResourceManager.h"

#include <doctest/doctest.h>

#include <filesystem>
#include <fstream>
#include <memory>
#include <string>

using namespace vcpt;
using vcpt::test::GpuContext;
using vcpt::test::requireOk;
using vcpt::test::runFrame;
using vcpt::test::runGpuTest;

namespace {

const rhi::ComputePipelineDesc kWriteValues{
    .name = "test write values",
    .shader = {.module = "tests.WriteValues"},
};

std::filesystem::path scratchFile(const std::string& name) {
    const std::filesystem::path directory = std::filesystem::temp_directory_path() / "vcpt_gpu_tests";
    std::filesystem::create_directories(directory);
    const std::filesystem::path path = directory / name;
    std::filesystem::remove(path);
    return path;
}

} // namespace

TEST_CASE("compute pipelines share the global layout") {
    runGpuTest([](GpuContext& gpu) {
        const rhi::PipelineHandle handle = requireOk(gpu.pipelines->createCompute(kWriteValues));
        const rhi::ComputePipeline& pipeline = gpu.pipelines->pipeline(handle);
        CHECK(pipeline.pipeline != VK_NULL_HANDLE);
        CHECK(pipeline.desc.name == "test write values");
        CHECK_FALSE(pipeline.dependencies.empty());
        CHECK(gpu.pipelines->layout() != VK_NULL_HANDLE);
    });
}

TEST_CASE("the same pipeline asked for twice is built once") {
    runGpuTest([](GpuContext& gpu) {
        const rhi::PipelineHandle first = requireOk(gpu.pipelines->createCompute(kWriteValues));
        const rhi::PipelineHandle second = requireOk(gpu.pipelines->createCompute(kWriteValues));
        CHECK(first == second);
        rhi::ComputePipelineDesc renamed = kWriteValues;
        renamed.name = "test write values, another pass";
        const rhi::PipelineHandle third = requireOk(gpu.pipelines->createCompute(renamed));
        CHECK(third != first);
        CHECK(gpu.pipelines->pipeline(third).pipeline != gpu.pipelines->pipeline(first).pipeline);
    });
}

TEST_CASE("a shader that doesn't compile leaves no pipeline and reports why") {
    runGpuTest([](GpuContext& gpu) {
        const auto result = gpu.pipelines->createCompute({.name = "missing", .shader = {.module = "tests.Missing"}});
        REQUIRE_FALSE(result.has_value());
        CHECK(result.error().message.find("tests.Missing") != std::string::npos);
    });
}

TEST_CASE("the pipeline cache is saved, reloaded, and dropped when it isn't valid") {
    const std::filesystem::path cacheFile = scratchFile("pipeline_cache.bin");
    runGpuTest([&](GpuContext& gpu) {
        {
            auto library = requireOk(
                rhi::PipelineLibrary::create(gpu.device, *gpu.frames, *gpu.bindless, *gpu.compiler, cacheFile));
            CHECK_FALSE(library->loadedCache());
            requireOk(library->createCompute(kWriteValues));
            requireOk(library->saveCache());
        }
        REQUIRE(std::filesystem::exists(cacheFile));
        const auto cacheBytes = std::ifstream(cacheFile, std::ios::binary | std::ios::ate).tellg();
        CHECK(cacheBytes > static_cast<std::streamoff>(sizeof(VkPipelineCacheHeaderVersionOne)));

        {
            auto library = requireOk(
                rhi::PipelineLibrary::create(gpu.device, *gpu.frames, *gpu.bindless, *gpu.compiler, cacheFile));
            CHECK(library->loadedCache());
            requireOk(library->createCompute(kWriteValues));
        }

        // A valid cache grown past the limit (here padded, its header intact) is dropped too, and the run that drops
        // it saves a small one again.
        std::filesystem::resize_file(cacheFile, rhi::PipelineLibrary::kMaxCacheBytes + 1);
        {
            auto library = requireOk(
                rhi::PipelineLibrary::create(gpu.device, *gpu.frames, *gpu.bindless, *gpu.compiler, cacheFile));
            CHECK_FALSE(library->loadedCache());
            requireOk(library->createCompute(kWriteValues));
            requireOk(library->saveCache());
        }
        CHECK(std::filesystem::file_size(cacheFile) < rhi::PipelineLibrary::kMaxCacheBytes);

        std::ofstream(cacheFile, std::ios::binary | std::ios::trunc) << "not a pipeline cache";
        auto library =
            requireOk(rhi::PipelineLibrary::create(gpu.device, *gpu.frames, *gpu.bindless, *gpu.compiler, cacheFile));
        CHECK_FALSE(library->loadedCache());
    });
    std::filesystem::remove(cacheFile);
}

TEST_CASE("images get bindless slots, and the slots are reused once their frames retire") {
    runGpuTest([](GpuContext& gpu) {
        const rhi::ImageDesc desc{
            .name = "test bindless image",
            .format = VK_FORMAT_R16G16B16A16_SFLOAT,
            .extent = {.width = 8, .height = 8},
            .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
        };
        const rhi::ImageHandle first = requireOk(gpu.resources->createImage(desc));
        const uint32_t sampledSlot = gpu.resources->image(first).sampledSlot;
        const uint32_t storageSlot = gpu.resources->image(first).storageSlot;
        CHECK(sampledSlot != 0);
        CHECK(storageSlot != 0);
        CHECK(gpu.bindless->sampledImageCount() == 1);
        CHECK(gpu.bindless->storageImageCount() == 1);

        // A sampled-only image has no storage slot.
        const rhi::ImageHandle sampledOnly =
            requireOk(gpu.resources->createImage({.name = "test sampled only",
                                                  .format = desc.format,
                                                  .extent = desc.extent,
                                                  .usage = VK_IMAGE_USAGE_SAMPLED_BIT}));
        CHECK(gpu.resources->image(sampledOnly).sampledSlot != 0);
        CHECK(gpu.resources->image(sampledOnly).storageSlot == 0);

        // Destroyed slots stay taken until the frames that might use them retire.
        gpu.resources->destroy(first);
        CHECK(gpu.bindless->sampledImageCount() == 2);
        for (uint32_t frame = 0; frame <= rhi::kFramesInFlight; ++frame) {
            runFrame(gpu);
        }
        CHECK(gpu.bindless->sampledImageCount() == 1);
        CHECK(gpu.bindless->storageImageCount() == 0);

        const rhi::ImageHandle reused = requireOk(gpu.resources->createImage(desc));
        CHECK(gpu.resources->image(reused).sampledSlot == sampledSlot);
        CHECK(gpu.resources->image(reused).storageSlot == storageSlot);
    });
}
