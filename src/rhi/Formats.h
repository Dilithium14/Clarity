#pragma once

#include "rhi/Vulkan.h"

#include <cstdint>
#include <optional>

namespace vcpt::rhi {

// A format's texel block: 1x1 for uncompressed formats, 4x4 for BC. Images are stored as whole blocks, so a mip level
// whose size isn't a multiple of the block still takes whole blocks.
struct TexelBlock {
    uint32_t width = 1;
    uint32_t height = 1;
    uint32_t bytes = 0;
};

// The block of a color or depth format the renderer uses, or nullopt for formats not listed yet.
// Source: Vulkan specification, "Compatible Formats" (texel block size and extent tables).
std::optional<TexelBlock> texelBlock(VkFormat format);

// Bytes in one mip level of a 2D image, as tightly packed rows of blocks (what a buffer-to-image copy reads).
// 0 for formats texelBlock doesn't know.
uint64_t mipLevelBytes(VkFormat format, VkExtent2D extent, uint32_t mipLevel);

// Bytes in a 2D image with every mip level: the footprint the render graph declares for its traffic estimate.
uint64_t imageBytes(VkFormat format, VkExtent2D extent, uint32_t mipLevels);

// The extent of one mip level: each dimension halved per level, down to 1.
VkExtent2D mipExtent(VkExtent2D extent, uint32_t mipLevel);

} // namespace vcpt::rhi
