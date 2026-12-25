#pragma once

// Reads the cooker's KTX2 textures for upload: the format, the size, and every mip level's blocks, Zstd inflated.
// libktx parses and checks the header; the levels inflate here, straight from the file into the caller's memory
// (decision 0194). The upload goes through the RHI and the render graph, never ktxTexture_VkUpload, which makes its
// own Vulkan calls (decision 0007).

#include "core/Error.h"
#include "rhi/Vulkan.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

struct ktxTexture2; // NOLINT(readability-identifier-naming): libktx's type

namespace vcpt::scene {

struct Ktx2Level {
    // Into the inflated data: a multiple of the format's block size and of 4, as vkCmdCopyBufferToImage needs (KTX2's
    // level alignment, section 3.9.7).
    uint64_t offset = 0;
    uint64_t size = 0;
};

struct Ktx2Image {
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<Ktx2Level> levels; // mip 0 first
    std::vector<std::byte> data;   // every level's blocks, ready to stage
};

// The largest texture side the reader accepts: what every desktop GPU supports (maxImageDimension2D).
inline constexpr uint32_t kMaxKtx2Dimension = 16384;

// A KTX2 file whose header and level index are read and checked, its blocks not yet inflated: open() is cheap, and
// load() inflates them into memory the caller chose (a staging buffer), so textures decode on several threads at once
// without a buffer of their own each. Only 2D textures with one layer and one face, in a format rhi::texelBlock knows,
// from 1 to kMaxKtx2Dimension texels a side, with 1 to a whole chain of mip levels, each the size the format and extent
// imply. The file must outlive it.
class Ktx2Texture {
public:
    static Result<Ktx2Texture> open(std::span<const std::byte> file);

    VkFormat format() const { return m_format; }
    uint32_t width() const { return m_width; }
    uint32_t height() const { return m_height; }
    uint32_t levelCount() const { return m_levelCount; }
    // What load() writes: every level inflated, mip 0 first, each at a multiple of the format's block size and of 4.
    uint64_t dataBytes() const { return m_dataBytes; }

    // Inflates every level into `destination`, at least dataBytes() long, and returns where each level went, mip 0
    // first. Once per texture; different textures may load at once.
    Result<std::vector<Ktx2Level>> load(std::span<std::byte> destination);

private:
    struct Deleter {
        void operator()(ktxTexture2* texture) const;
    };
    // A level's blocks in the file: Zstd frames when m_zstd, the blocks themselves otherwise.
    struct Source {
        uint64_t offset = 0;
        uint64_t length = 0;
    };
    std::unique_ptr<ktxTexture2, Deleter> m_texture;
    std::span<const std::byte> m_file;
    std::vector<Source> m_sources;   // mip 0 first
    std::vector<Ktx2Level> m_levels; // where load() puts each level
    bool m_zstd = false;
    VkFormat m_format = VK_FORMAT_UNDEFINED;
    uint32_t m_width = 0;
    uint32_t m_height = 0;
    uint32_t m_levelCount = 0;
    uint64_t m_dataBytes = 0;
};

// open() and load() into a buffer of its own.
Result<Ktx2Image> readKtx2(std::span<const std::byte> file);

} // namespace vcpt::scene
