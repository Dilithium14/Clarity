#include "rhi/Formats.h"

#include <doctest/doctest.h>

#include <optional>

using namespace vcpt::rhi;

namespace {

// The block of a format texelBlock knows; an empty block (0 bytes) fails the test.
TexelBlock knownBlock(VkFormat format) {
    const std::optional<TexelBlock> block = texelBlock(format);
    CHECK(block.has_value());
    return block.value_or(TexelBlock{.width = 0, .height = 0, .bytes = 0});
}

} // namespace

TEST_CASE("texel blocks of the formats the renderer uses") {
    CHECK(knownBlock(VK_FORMAT_R8G8B8A8_UNORM).bytes == 4U);
    CHECK(knownBlock(VK_FORMAT_B10G11R11_UFLOAT_PACK32).bytes == 4U);
    CHECK(knownBlock(VK_FORMAT_R16G16B16A16_SFLOAT).bytes == 8U);
    CHECK(knownBlock(VK_FORMAT_R32G32B32A32_SFLOAT).bytes == 16U);
    CHECK(knownBlock(VK_FORMAT_R8G8B8A8_UNORM).width == 1U);
    // The cooker's formats (decision 0007): 4x4 blocks of 16 bytes.
    for (const VkFormat format : {VK_FORMAT_BC7_SRGB_BLOCK, VK_FORMAT_BC5_UNORM_BLOCK, VK_FORMAT_BC6H_UFLOAT_BLOCK}) {
        const TexelBlock block = knownBlock(format);
        CHECK(block.width == 4U);
        CHECK(block.height == 4U);
        CHECK(block.bytes == 16U);
    }
    CHECK(knownBlock(VK_FORMAT_BC4_UNORM_BLOCK).bytes == 8U);
    CHECK_FALSE(texelBlock(VK_FORMAT_ASTC_4x4_UNORM_BLOCK).has_value());
}

TEST_CASE("image bytes count every mip, rounding each dimension down to at least 1") {
    // 4x4 + 2x2 + 1x1 texels.
    CHECK(imageBytes(VK_FORMAT_R8G8B8A8_UNORM, {.width = 4, .height = 4}, 3) == 84);
    // 8x2 + 4x1 + 2x1 + 1x1 texels.
    CHECK(imageBytes(VK_FORMAT_R8G8B8A8_UNORM, {.width = 8, .height = 2}, 4) == 92);
    CHECK(imageBytes(VK_FORMAT_R16G16B16A16_SFLOAT, {.width = 2560, .height = 1440}, 1) == 29491200);
}

TEST_CASE("block-compressed levels take whole blocks, down to the 1x1 level") {
    // 16x16 BC7: 4x4 blocks, then 2x2, then one block each for 4x4, 2x2 and 1x1.
    CHECK(mipLevelBytes(VK_FORMAT_BC7_SRGB_BLOCK, {.width = 16, .height = 16}, 0) == 256);
    CHECK(mipLevelBytes(VK_FORMAT_BC7_SRGB_BLOCK, {.width = 16, .height = 16}, 1) == 64);
    CHECK(mipLevelBytes(VK_FORMAT_BC7_SRGB_BLOCK, {.width = 16, .height = 16}, 4) == 16);
    CHECK(imageBytes(VK_FORMAT_BC7_SRGB_BLOCK, {.width = 16, .height = 16}, 5) == 256 + 64 + 16 + 16 + 16);
    // 1024x1024 BC5 with its full chain of 11 levels.
    CHECK(imageBytes(VK_FORMAT_BC5_UNORM_BLOCK, {.width = 1024, .height = 1024}, 11) ==
          (1048576 + 262144 + 65536 + 16384 + 4096 + 1024 + 256 + 64 + 16 + 16 + 16));
    // A size that isn't a multiple of the block rounds up: 6x5 is 2x2 blocks.
    CHECK(mipLevelBytes(VK_FORMAT_BC7_UNORM_BLOCK, {.width = 6, .height = 5}, 0) == 64);
    CHECK(mipExtent({.width = 6, .height = 5}, 2).width == 1U);
    CHECK(mipExtent({.width = 6, .height = 5}, 2).height == 1U);
}
