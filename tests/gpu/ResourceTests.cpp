#include "GpuContext.h"
#include "core/Math.h"
#include "rhi/FrameScheduler.h"
#include "rhi/ResourceManager.h"
#include "rhi/TransientAllocator.h"

#include <doctest/doctest.h>

#include <cstring>
#include <optional>
#include <string>

using namespace vcpt;
using vcpt::test::GpuContext;
using vcpt::test::requireOk;
using vcpt::test::runFrame;
using vcpt::test::runGpuTest;

TEST_CASE("buffers get device addresses, and mapped memory when the CPU uses them") {
    runGpuTest([](GpuContext& gpu) {
        rhi::ResourceManager& resources = *gpu.resources;
        const rhi::BufferHandle gpuOnly = requireOk(resources.createBuffer(
            {.name = "test gpu-only", .size = 1U << 20U, .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT}));
        const rhi::BufferHandle upload = requireOk(resources.createBuffer({.name = "test upload",
                                                                           .size = 4096,
                                                                           .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                                                           .memory = rhi::MemoryUsage::Upload}));
        const rhi::BufferHandle readback = requireOk(resources.createBuffer({.name = "test readback",
                                                                             .size = 4096,
                                                                             .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                                                             .memory = rhi::MemoryUsage::Readback}));

        CHECK(resources.bufferCount() == 3);
        for (const rhi::BufferHandle handle : {gpuOnly, upload, readback}) {
            const rhi::Buffer& buffer = resources.buffer(handle);
            CAPTURE(buffer.desc.name);
            CHECK(buffer.address != 0);
            CHECK((buffer.desc.usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) != 0);
        }
        CHECK(resources.buffer(gpuOnly).mapped == nullptr);
        CHECK(resources.buffer(upload).mapped != nullptr);
        CHECK(resources.buffer(readback).mapped != nullptr);
        requireOk(resources.flush(resources.buffer(upload)));
        requireOk(resources.invalidate(resources.buffer(readback)));
    });
}

TEST_CASE("images get a view over every mip") {
    runGpuTest([](GpuContext& gpu) {
        const rhi::ImageHandle handle = requireOk(gpu.resources->createImage({
            .name = "test image",
            .format = VK_FORMAT_R16G16B16A16_SFLOAT,
            .extent = {.width = 256, .height = 128},
            .mipLevels = 3,
            .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        }));
        const rhi::Image& image = gpu.resources->image(handle);
        CHECK(image.image != VK_NULL_HANDLE);
        CHECK(image.view != VK_NULL_HANDLE);
        CHECK(image.desc.mipLevels == 3);
        CHECK(image.desc.extent.width == 256);
    });
}

TEST_CASE("destroyed resources go stale at once and are freed once their frames retire") {
    runGpuTest([](GpuContext& gpu) {
        rhi::ResourceManager& resources = *gpu.resources;
        const rhi::BufferHandle buffer = requireOk(resources.createBuffer(
            {.name = "test doomed buffer", .size = 256, .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT}));
        const rhi::ImageHandle image = requireOk(resources.createImage({.name = "test doomed image",
                                                                        .format = VK_FORMAT_R8G8B8A8_UNORM,
                                                                        .extent = {.width = 16, .height = 16},
                                                                        .usage = VK_IMAGE_USAGE_SAMPLED_BIT}));
        runFrame(gpu);

        resources.destroy(buffer);
        resources.destroy(image);
        CHECK(resources.findBuffer(buffer) == nullptr);
        CHECK(resources.findImage(image) == nullptr);
        CHECK(resources.bufferCount() == 0);
        CHECK(resources.imageCount() == 0);
        CHECK(gpu.frames->pendingDestructionCount() == 2);

        // Destroying through a stale handle does nothing.
        resources.destroy(buffer);
        CHECK(gpu.frames->pendingDestructionCount() == 2);

        for (uint32_t frame = 0; frame <= rhi::kFramesInFlight; ++frame) {
            runFrame(gpu);
        }
        CHECK(gpu.frames->pendingDestructionCount() == 0);
    });
}

// Out of device memory: a buffer larger than any heap is an error naming it, and the device carries on.
TEST_CASE("a buffer too large for memory is an error that names it, and the device carries on") {
    runGpuTest([](GpuContext& gpu) {
        constexpr uint64_t kTooLarge = uint64_t{64} << 30; // 64 GiB: past the device heap and the host's
        const auto buffer = gpu.resources->createBuffer({.name = "oversized buffer", .size = kTooLarge});
        REQUIRE_FALSE(buffer.has_value());
        CHECK(buffer.error().message.find("oversized buffer") != std::string::npos);
        CHECK(buffer.error().message.find("OUT_OF") != std::string::npos);
        const auto after = gpu.resources->createBuffer({.name = "small buffer", .size = 256});
        REQUIRE(after.has_value());
        gpu.resources->destroy(*after);
    });
}

TEST_CASE("invalid descriptions are errors that name the resource") {
    runGpuTest([](GpuContext& gpu) {
        const auto buffer = gpu.resources->createBuffer({.name = "empty buffer", .size = 0});
        REQUIRE_FALSE(buffer.has_value());
        CHECK(buffer.error().message.find("empty buffer") != std::string::npos);

        const auto image = gpu.resources->createImage(
            {.name = "empty image", .format = VK_FORMAT_R8G8B8A8_UNORM, .usage = VK_IMAGE_USAGE_SAMPLED_BIT});
        REQUIRE_FALSE(image.has_value());
        CHECK(image.error().message.find("empty image") != std::string::npos);
    });
}

TEST_CASE("the transient allocator hands out aligned addresses and resets with its frame slot") {
    runGpuTest([](GpuContext& gpu) {
        uint64_t firstAddress = 0;
        runFrame(gpu, [&](const rhi::Frame& frame) {
            rhi::TransientAllocator& transient = *frame.transient;
            CHECK(transient.used() == 0);
            CHECK(transient.capacity() == rhi::kTransientBytes);

            const auto a = requireOk(transient.allocate(4));
            const auto b = requireOk(transient.allocate(24));
            firstAddress = a.address;
            CHECK(a.address % rhi::TransientAllocator::kAlignment == 0);
            CHECK(b.address == a.address + rhi::TransientAllocator::kAlignment);
            CHECK(b.cpu == a.cpu + rhi::TransientAllocator::kAlignment);

            const float4x4 matrix = toFloat4x4(makeTranslation({1.0F, 2.0F, 3.0F}));
            const VkDeviceAddress pushed = requireOk(transient.push(matrix));
            CHECK(pushed == a.address + 3 * rhi::TransientAllocator::kAlignment);
            float4x4 copy;
            std::memcpy(&copy, a.cpu + (pushed - a.address), sizeof(copy));
            CHECK(copy == matrix);

            const auto tooBig = transient.allocate(rhi::kTransientBytes);
            REQUIRE_FALSE(tooBig.has_value());
            CHECK(tooBig.error().message.find("can't fit") != std::string::npos);
            CHECK_FALSE(transient.allocate(0).has_value());
        });

        // The other slot starts empty, and the first slot is empty again when it comes back around.
        for (uint32_t frame = 1; frame <= rhi::kFramesInFlight; ++frame) {
            runFrame(gpu, [&](const rhi::Frame& f) {
                CHECK(f.transient->used() == 0);
                const auto allocation = requireOk(f.transient->allocate(8));
                if (f.slot == 0) {
                    CHECK(allocation.address == firstAddress);
                }
            });
        }
    });
}
