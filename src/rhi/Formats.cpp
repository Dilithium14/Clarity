#include "rhi/Formats.h"

#include <algorithm>

namespace vcpt::rhi {

std::optional<TexelBlock> texelBlock(VkFormat format) {
    const auto texel = [](uint32_t bytes) {
        return TexelBlock{.width = 1, .height = 1, .bytes = bytes};
    };
    switch (format) {
    case VK_FORMAT_R8_UNORM:
    case VK_FORMAT_R8_UINT:
        return texel(1);
    case VK_FORMAT_R8G8_UNORM:
    case VK_FORMAT_R16_SFLOAT:
    case VK_FORMAT_R16_UNORM:
    case VK_FORMAT_R16_UINT:
        return texel(2);
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_R8G8B8A8_SRGB:
    case VK_FORMAT_B8G8R8A8_UNORM:
    case VK_FORMAT_B8G8R8A8_SRGB:
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
    case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32:
    case VK_FORMAT_R16G16_SFLOAT:
    case VK_FORMAT_R16G16_UNORM:
    case VK_FORMAT_R32_SFLOAT:
    case VK_FORMAT_R32_UINT:
    case VK_FORMAT_D32_SFLOAT:
        return texel(4);
    case VK_FORMAT_R16G16B16A16_SFLOAT:
    case VK_FORMAT_R16G16B16A16_UNORM:
    case VK_FORMAT_R32G32_SFLOAT:
    case VK_FORMAT_R32G32_UINT:
        return texel(8);
    case VK_FORMAT_R32G32B32A32_SFLOAT:
    case VK_FORMAT_R32G32B32A32_UINT:
        return texel(16);
    // BC1 and BC4 pack a 4x4 block into 8 bytes; BC2, BC3, BC5, BC6H and BC7 into 16.
    case VK_FORMAT_BC4_UNORM_BLOCK:
    case VK_FORMAT_BC4_SNORM_BLOCK:
        return TexelBlock{.width = 4, .height = 4, .bytes = 8};
    case VK_FORMAT_BC5_UNORM_BLOCK:
    case VK_FORMAT_BC5_SNORM_BLOCK:
    case VK_FORMAT_BC6H_UFLOAT_BLOCK:
    case VK_FORMAT_BC6H_SFLOAT_BLOCK:
    case VK_FORMAT_BC7_UNORM_BLOCK:
    case VK_FORMAT_BC7_SRGB_BLOCK:
        return TexelBlock{.width = 4, .height = 4, .bytes = 16};
    default:
        return std::nullopt;
    }
}

VkExtent2D mipExtent(VkExtent2D extent, uint32_t mipLevel) {
    return {.width = std::max(1U, extent.width >> mipLevel), .height = std::max(1U, extent.height >> mipLevel)};
}

uint64_t mipLevelBytes(VkFormat format, VkExtent2D extent, uint32_t mipLevel) {
    const std::optional<TexelBlock> block = texelBlock(format);
    if (!block) {
        return 0;
    }
    const VkExtent2D level = mipExtent(extent, mipLevel);
    const uint64_t columns = (level.width + block->width - 1) / block->width;
    const uint64_t rows = (level.height + block->height - 1) / block->height;
    return columns * rows * block->bytes;
}

uint64_t imageBytes(VkFormat format, VkExtent2D extent, uint32_t mipLevels) {
    uint64_t total = 0;
    for (uint32_t mip = 0; mip < mipLevels; ++mip) {
        total += mipLevelBytes(format, extent, mip);
    }
    return total;
}

} // namespace vcpt::rhi
