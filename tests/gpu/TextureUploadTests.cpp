// Block-compressed textures with every mip level, uploaded through the render graph and read back texel by texel on
// the GPU, against the cooker's own decode of the same KTX2 file.

#include "GpuContext.h"
#include "cooker/TextureCooking.h"
#include "graph/RenderGraph.h"
#include "rhi/CommandList.h"
#include "rhi/Formats.h"
#include "rhi/FrameScheduler.h"
#include "rhi/PipelineLibrary.h"
#include "rhi/ResourceManager.h"
#include "shared/TestStructs.h"

#include <doctest/doctest.h>
#include <ktx.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace vcpt;
using graph::Usage;
using shared::ReadTextureParams;
using vcpt::test::GpuContext;
using vcpt::test::requireOk;
using vcpt::test::runFrame;
using vcpt::test::runGpuTest;

namespace {

// The sRGB transfer function, encoding: the GPU decodes sRGB textures to linear, and the comparison happens in the
// stored (encoded) values. Source: IEC 61966-2-1:1999.
float linearToSrgb(float linear) {
    return linear <= 0.0031308F ? linear * 12.92F : (1.055F * std::pow(linear, 1.0F / 2.4F)) - 0.055F;
}

struct KtxDeleter {
    void operator()(ktxTexture2* texture) const { ktxTexture2_Destroy(texture); }
};

// The level data of a KTX2 file, Zstd inflated, packed level after level at 16-byte offsets.
struct Levels {
    std::vector<std::byte> bytes;
    std::vector<rhi::BufferImageRegion> regions;
};

Levels readLevels(std::span<const std::byte> ktx2) {
    ktxTexture2* raw = nullptr;
    REQUIRE(ktxTexture2_CreateFromMemory(reinterpret_cast<const ktx_uint8_t*>(ktx2.data()), ktx2.size(),
                                         KTX_TEXTURE_CREATE_LOAD_IMAGE_DATA_BIT, &raw) == KTX_SUCCESS);
    const std::unique_ptr<ktxTexture2, KtxDeleter> texture(raw);
    Levels levels;
    for (ktx_uint32_t level = 0; level < texture->numLevels; ++level) {
        ktx_size_t offset = 0;
        REQUIRE(ktxTexture_GetImageOffset(ktxTexture(texture.get()), level, 0, 0, &offset) == KTX_SUCCESS);
        const ktx_size_t size = ktxTexture_GetImageSize(ktxTexture(texture.get()), level);
        const size_t start = (levels.bytes.size() + 15) / 16 * 16;
        levels.bytes.resize(start + size);
        std::memcpy(levels.bytes.data() + start, texture->pData + offset, size);
        levels.regions.push_back({.bufferOffset = start, .mipLevel = level});
    }
    return levels;
}

} // namespace

TEST_CASE("block-compressed textures upload every mip and read back as the cooker encoded them") {
    // Differences are measured in 8-bit codes of the stored values. A wrong offset, level or format would be off by
    // tens of codes; what's left is decoder precision:
    // - BC7 decodes to exact 8-bit values; only the GPU's sRGB decode (converted back here) adds error.
    // - BC4 and BC5 interpolate their endpoints. The cooker's reference decode (DirectXTex) follows the formula and
    //   rounds to 8 bits; the GPU doesn't follow it exactly. Measured on the RTX 4060 Ti: in a six-value-mode block
    //   with endpoints 18 and 52, the formula gives 31.6 (DirectXTex: 32), the GPU 30.70.
    struct Case {
        const char* name = "";
        tools::TextureSettings settings;
        bool srgb = false;
        float toleranceCodes = 0.0F;
    };
    const Case testCase = [] {
        Case chosen{.name = "BC7 sRGB",
                    .settings = {.usage = scene::TextureUsage::BaseColor},
                    .srgb = true,
                    .toleranceCodes = 0.6F};
        SUBCASE("BC7 sRGB") {}
        SUBCASE("BC5") {
            chosen = Case{.name = "BC5",
                          .settings = {.usage = scene::TextureUsage::MetallicRoughness},
                          .srgb = false,
                          .toleranceCodes = 3.0F};
        }
        return chosen;
    }();
    CAPTURE(testCase.name);

    tools::DecodedImage image{.width = 16, .height = 16, .rgba8 = std::vector<uint8_t>(size_t{16} * 16 * 4)};
    for (uint32_t y = 0; y < 16; ++y) {
        for (uint32_t x = 0; x < 16; ++x) {
            const size_t texel = ((size_t{y} * 16) + x) * 4;
            image.rgba8[texel] = static_cast<uint8_t>(x * 17);
            image.rgba8[texel + 1] = static_cast<uint8_t>(y * 17);
            image.rgba8[texel + 2] = static_cast<uint8_t>((x + y) * 8);
            image.rgba8[texel + 3] = 255;
        }
    }
    const std::vector<std::byte> ktx2 = requireOk(tools::cookTexture(image, testCase.settings));
    const tools::CookedTexture expected = requireOk(tools::readCookedTexture(ktx2));
    const Levels levels = readLevels(ktx2);
    REQUIRE(levels.regions.size() == 5);

    runGpuTest([&](GpuContext& gpu) {
        const rhi::PipelineHandle readTexture = requireOk(
            gpu.pipelines->createCompute({.name = "read texture", .shader = {.module = "tests.ReadTexture"}}));
        graph::RenderGraph graph(*gpu.resources, *gpu.pipelines, *gpu.bindless);
        graph.setSyncMode(graph::SyncMode::Precise);

        const auto format = static_cast<VkFormat>(expected.vkFormat);
        const rhi::ImageHandle texture = requireOk(gpu.resources->createImage({
            .name = "test cooked texture",
            .format = format,
            .extent = {.width = 16, .height = 16},
            .mipLevels = 5,
            .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        }));
        const rhi::BufferHandle staging =
            requireOk(gpu.resources->createBuffer({.name = "test texture staging",
                                                   .size = levels.bytes.size(),
                                                   .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                                   .memory = rhi::MemoryUsage::Upload}));
        std::memcpy(gpu.resources->buffer(staging).mapped, levels.bytes.data(), levels.bytes.size());
        requireOk(gpu.resources->flush(gpu.resources->buffer(staging)));
        // The staged bytes are exactly the image's footprint, level by level (padding aside).
        uint64_t footprint = 0;
        for (uint32_t level = 0; level < 5; ++level) {
            footprint += rhi::mipLevelBytes(format, {.width = 16, .height = 16}, level);
        }
        CHECK(footprint == rhi::imageBytes(format, {.width = 16, .height = 16}, 5));

        std::vector<rhi::BufferHandle> outputs;
        for (uint32_t level = 0; level < 5; ++level) {
            const VkExtent2D extent = rhi::mipExtent({.width = 16, .height = 16}, level);
            outputs.push_back(
                requireOk(gpu.resources->createBuffer({.name = "test level " + std::to_string(level),
                                                       .size = uint64_t{extent.width} * extent.height * sizeof(float4),
                                                       .memory = rhi::MemoryUsage::Readback})));
        }

        runFrame(gpu, [&](const rhi::Frame& frame) {
            const graph::BufferRef source = graph.importBuffer(staging);
            const graph::ImageRef target = graph.importImage(texture);
            graph.addPass("upload texture", {use(source, Usage::TransferSrc), use(target, Usage::TransferDst)},
                          [&](graph::PassContext& context) -> Result<> {
                              context.commands().copyBufferToImage(context.buffer(source), context.image(target),
                                                                   levels.regions);
                              return {};
                          });
            for (uint32_t level = 0; level < 5; ++level) {
                const graph::BufferRef output = graph.importBuffer(outputs[level]);
                graph.addPass("read level " + std::to_string(level),
                              {use(target, Usage::ComputeSampled), use(output, Usage::ComputeWrite)},
                              [&, level, output](graph::PassContext& context) -> Result<> {
                                  const VkExtent2D extent = rhi::mipExtent({.width = 16, .height = 16}, level);
                                  const ReadTextureParams params{
                                      .output = context.buffer(output).address,
                                      .texture = context.image(target).sampledSlot,
                                      .mipLevel = level,
                                      .size = {extent.width, extent.height},
                                  };
                                  return context.commands().dispatch(readTexture, params, (extent.width + 7) / 8,
                                                                     (extent.height + 7) / 8);
                              });
                graph.addPass("readback level " + std::to_string(level), {use(output, Usage::HostRead)},
                              [](graph::PassContext&) -> Result<> { return {}; });
            }
            requireOk(graph.execute(frame));
        });
        requireOk(gpu.frames->waitIdle());

        for (uint32_t level = 0; level < 5; ++level) {
            CAPTURE(level);
            const rhi::Buffer& output = gpu.resources->buffer(outputs[level]);
            requireOk(gpu.resources->invalidate(output));
            const tools::CookedLevel& reference = expected.levels[level];
            std::vector<float4> texels(reference.texels.size());
            std::memcpy(texels.data(), output.mapped, texels.size() * sizeof(float4));
            float worstCodes = 0.0F;
            for (size_t i = 0; i < texels.size(); ++i) {
                for (size_t c = 0; c < 2; ++c) {
                    const float stored = testCase.srgb ? linearToSrgb(texels[i][c]) : texels[i][c];
                    worstCodes = std::max(worstCodes, std::abs(stored - reference.texels[i][c]) * 255.0F);
                }
            }
            INFO("worst difference ", worstCodes, " codes");
            CHECK(worstCodes <= testCase.toleranceCodes);
        }
    });
}
