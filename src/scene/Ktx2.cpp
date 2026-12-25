#include "scene/Ktx2.h"

#include "rhi/Formats.h"

#include <ktx.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <memory>
#include <numeric>
#include <optional>
#include <utility>
#include <zstd.h>

namespace vcpt::scene {

namespace {

template <typename T>
T readField(std::span<const std::byte> file, size_t offset) {
    T value{};
    std::memcpy(&value, file.data() + offset, sizeof(T));
    return value;
}

// Whether a range of `length` bytes at `offset` lies inside a file of `size` bytes, without overflow.
bool insideFile(uint64_t offset, uint64_t length, size_t size) {
    return offset <= size && length <= size - offset;
}

// The file's layout, checked before libktx reads it: libktx 4.4.2 trusts the level index's byte ranges, and a level
// whose byteOffset points past the file made its zstd inflation read from 0xffffffffffffffff (found by
// tests/fuzz/Ktx2Fuzzer.cpp). Every range in the index must lie inside the file, and the header must describe an image
// the renderer uploads, each level's uncompressed size exactly what the format and extent imply, which also bounds what
// inflation allocates. Source: Khronos, "KTX File Format Specification, Version 2.0", sections 3.1 to 3.10 (the
// header's fields, the index, the level index).
Result<> checkLayout(std::span<const std::byte> file) {
    constexpr size_t kHeaderBytes = 80; // identifier, nine 32-bit fields, the 32-byte index
    constexpr size_t kLevelBytes = 24;  // byteOffset, byteLength, uncompressedByteLength
    if (file.size() < kHeaderBytes) {
        return makeError("{} bytes is too short for a KTX2 header", file.size());
    }
    const auto format = static_cast<VkFormat>(readField<uint32_t>(file, 12));
    const auto width = readField<uint32_t>(file, 20);
    const auto height = readField<uint32_t>(file, 24);
    const auto depth = readField<uint32_t>(file, 28);
    const auto layerCount = readField<uint32_t>(file, 32);
    const auto faceCount = readField<uint32_t>(file, 36);
    const uint32_t levelCount = std::max(readField<uint32_t>(file, 40), 1U); // 0: one level, mips to generate
    const auto scheme = readField<uint32_t>(file, 44);
    if (!rhi::texelBlock(format).has_value()) {
        return makeError("VkFormat {} isn't one the renderer uploads", static_cast<uint32_t>(format));
    }
    if (width == 0 || height == 0 || width > kMaxKtx2Dimension || height > kMaxKtx2Dimension) {
        return makeError("{} x {} texels is outside 1 to {} a side", width, height, kMaxKtx2Dimension);
    }
    const auto fullChain = static_cast<uint32_t>(std::bit_width(std::max(width, height)));
    if (levelCount > fullChain) {
        return makeError("{} mip levels, where a {} x {} image has 1 to {}", levelCount, width, height, fullChain);
    }
    // Single 2D textures only, said before libktx sees the counts: it walks every layer and face.
    if (depth != 0 || layerCount > 1 || faceCount != 1) {
        return makeError("depth {}, {} layers and {} faces: only single 2D textures are supported", depth, layerCount,
                         faceCount);
    }
    if (scheme != KTX_SS_NONE && scheme != KTX_SS_ZSTD) {
        return makeError("supercompression scheme {} isn't one the cooker writes (none or Zstd)", scheme);
    }
    if (!insideFile(kHeaderBytes, uint64_t{levelCount} * kLevelBytes, file.size()) ||
        !insideFile(readField<uint32_t>(file, 48), readField<uint32_t>(file, 52), file.size()) ||
        !insideFile(readField<uint32_t>(file, 56), readField<uint32_t>(file, 60), file.size()) ||
        !insideFile(readField<uint64_t>(file, 64), readField<uint64_t>(file, 72), file.size())) {
        return makeError("the level index or a data block runs past the file's {} bytes", file.size());
    }
    // The data format descriptor (section 3.10, and the Khronos Data Format Specification 1.3, section 5): its total
    // size, then blocks of an 8-byte header (vendor and type, version and the block's size) and their contents. A block
    // of size 0 kept libktx walking the descriptor forever (the fuzzer's third find); the first block is the basic one,
    // at least its 24 bytes.
    const uint64_t dfdOffset = readField<uint32_t>(file, 48);
    const uint64_t dfdEnd = dfdOffset + readField<uint32_t>(file, 52); // inside the file, checked above
    if (dfdEnd - dfdOffset < 4 + 24 || readField<uint32_t>(file, dfdOffset) != dfdEnd - dfdOffset) {
        return makeError("the data format descriptor's {} bytes don't hold its total size and a basic block",
                         dfdEnd - dfdOffset);
    }
    for (uint64_t block = dfdOffset + 4; block < dfdEnd;) {
        if (dfdEnd - block < 8) {
            return makeError("the data format descriptor ends inside a block's header at byte {}", block);
        }
        const uint32_t blockSize = readField<uint32_t>(file, block + 4) >> 16;
        const bool basic = block == dfdOffset + 4;
        if (blockSize < (basic ? 24U : 8U) || blockSize > dfdEnd - block ||
            (basic && readField<uint32_t>(file, block) != 0)) {
            return makeError("the data format descriptor's block at byte {} ({} bytes) isn't whole", block, blockSize);
        }
        block += blockSize;
    }
    // The levels' data follows every other block, smallest level first (section 3.9): libktx sizes its buffer as level
    // 0's end less the last level's start, so a level 0 placed before the others asked it for -123 bytes (the fuzzer's
    // second find).
    uint64_t metadataEnd = kHeaderBytes + (uint64_t{levelCount} * kLevelBytes);
    metadataEnd = std::max(metadataEnd, uint64_t{readField<uint32_t>(file, 48)} + readField<uint32_t>(file, 52));
    metadataEnd = std::max(metadataEnd, uint64_t{readField<uint32_t>(file, 56)} + readField<uint32_t>(file, 60));
    metadataEnd = std::max(metadataEnd, readField<uint64_t>(file, 64) + readField<uint64_t>(file, 72));
    uint64_t nextStart = file.size(); // where the next larger level's data starts, walking down from level 0
    for (uint32_t level = 0; level < levelCount; ++level) {
        const size_t entry = kHeaderBytes + (size_t{level} * kLevelBytes);
        const auto offset = readField<uint64_t>(file, entry);
        const auto length = readField<uint64_t>(file, entry + 8);
        const auto uncompressed = readField<uint64_t>(file, entry + 16);
        const uint64_t expected = rhi::mipLevelBytes(format, {.width = width, .height = height}, level);
        if (!insideFile(offset, length, file.size()) || uncompressed != expected ||
            (scheme == KTX_SS_NONE && length != expected)) {
            return makeError(
                "level {} claims {} bytes at offset {} ({} uncompressed) in a {}-byte file, where its size "
                "implies {}",
                level, length, offset, uncompressed, file.size(), expected);
        }
        if (offset < metadataEnd || offset + length > nextStart) {
            return makeError(
                "level {}'s data at {} to {} isn't after the metadata (ending at {}) and before level {}'s", level,
                offset, offset + length, metadataEnd, level == 0 ? 0 : level - 1);
        }
        nextStart = offset;
    }
    return {};
}

} // namespace

void Ktx2Texture::Deleter::operator()(ktxTexture2* texture) const {
    ktxTexture2_Destroy(texture);
}

Result<Ktx2Texture> Ktx2Texture::open(std::span<const std::byte> file) {
    if (const Result<> checked = checkLayout(file); !checked) {
        return makeError("not a readable KTX2 file: {}", checked.error().message);
    }
    ktxTexture2* raw = nullptr;
    if (const KTX_error_code error = ktxTexture2_CreateFromMemory(reinterpret_cast<const ktx_uint8_t*>(file.data()),
                                                                  file.size(), KTX_TEXTURE_CREATE_NO_FLAGS, &raw);
        error != KTX_SUCCESS) {
        return makeError("not a readable KTX2 file: {}", ktxErrorString(error));
    }
    Ktx2Texture texture;
    texture.m_texture.reset(raw);
    if (raw->numDimensions != 2 || raw->numLayers != 1 || raw->numFaces != 1 || raw->isArray) {
        return makeError("only single 2D textures are supported ({}D, {} layers, {} faces)", raw->numDimensions,
                         raw->numLayers, raw->numFaces);
    }
    texture.m_format = static_cast<VkFormat>(raw->vkFormat);
    texture.m_width = raw->baseWidth;
    texture.m_height = raw->baseHeight;
    texture.m_levelCount = raw->numLevels;
    if (!rhi::texelBlock(texture.m_format).has_value()) {
        return makeError("VkFormat {} isn't one the renderer uploads", raw->vkFormat);
    }
    // The dimensions and levels go to vkCreateImage as they are: within every desktop GPU's maxImageDimension2D, and
    // a whole mip chain at most. A level count of 0 (KTX2's "generate the mips") gives no level to upload.
    if (texture.m_width == 0 || texture.m_height == 0 || texture.m_width > kMaxKtx2Dimension ||
        texture.m_height > kMaxKtx2Dimension) {
        return makeError("{} x {} texels is outside 1 to {} a side", texture.m_width, texture.m_height,
                         kMaxKtx2Dimension);
    }
    const auto fullChain = static_cast<uint32_t>(std::bit_width(std::max(texture.m_width, texture.m_height)));
    if (texture.m_levelCount == 0 || texture.m_levelCount > fullChain) {
        return makeError("{} mip levels, where a {} x {} image has 1 to {}", texture.m_levelCount, texture.m_width,
                         texture.m_height, fullChain);
    }
    // Where each level's blocks are in the file and where load() puts them. checkLayout bounded both: every range
    // lies inside the file, and each level's uncompressed size is the one the format and extent imply.
    constexpr size_t kHeaderBytes = 80;
    constexpr size_t kLevelBytes = 24;
    const std::optional<rhi::TexelBlock> block = rhi::texelBlock(texture.m_format);
    if (!block) {
        return makeError("VkFormat {} isn't one the renderer uploads", raw->vkFormat);
    }
    const uint64_t alignment = std::lcm(std::max(block->bytes, 1U), 4U);
    texture.m_file = file;
    texture.m_zstd = readField<uint32_t>(file, 44) == KTX_SS_ZSTD;
    uint64_t end = 0;
    for (uint32_t level = 0; level < texture.m_levelCount; ++level) {
        const size_t entry = kHeaderBytes + (size_t{level} * kLevelBytes);
        texture.m_sources.push_back(
            {.offset = readField<uint64_t>(file, entry), .length = readField<uint64_t>(file, entry + 8)});
        const uint64_t offset = (end + alignment - 1) / alignment * alignment;
        const uint64_t size =
            rhi::mipLevelBytes(texture.m_format, {.width = texture.m_width, .height = texture.m_height}, level);
        texture.m_levels.push_back({.offset = offset, .size = size});
        end = offset + size;
    }
    texture.m_dataBytes = end;
    return texture;
}

// Each level's Zstd frame inflates straight from the file into its place in `destination`, through one decompression
// context. libktx's ktxTexture2_LoadImageData first copied the whole texture's compressed data into a fresh heap block
// (texture2.c, ktxTexture2_loadImageDataInt): with every texture loading at once, those copies' new pages took most of
// a package's upload (decision 0194). Source: Khronos, "KTX File Format Specification, Version 2.0", section 3.9 (the
// level index), and Zstandard's zstd.h (ZSTD_decompressDCtx: a whole frame into a buffer of its known size).
Result<std::vector<Ktx2Level>> Ktx2Texture::load(std::span<std::byte> destination) {
    if (destination.size() < m_dataBytes) {
        return makeError("{} bytes can't hold the texture's {}", destination.size(), m_dataBytes);
    }
    const auto freeContext = [](ZSTD_DCtx* context) {
        ZSTD_freeDCtx(context);
    };
    std::unique_ptr<ZSTD_DCtx, decltype(freeContext)> context(m_zstd ? ZSTD_createDCtx() : nullptr, freeContext);
    if (m_zstd && context == nullptr) {
        return makeError("couldn't create a Zstd decompression context");
    }
    for (uint32_t level = 0; level < m_levelCount; ++level) {
        const std::span<const std::byte> source = m_file.subspan(m_sources[level].offset, m_sources[level].length);
        const std::span<std::byte> target = destination.subspan(m_levels[level].offset, m_levels[level].size);
        if (!m_zstd) {
            std::memcpy(target.data(), source.data(), target.size()); // checkLayout: the same length
            continue;
        }
        const size_t written =
            ZSTD_decompressDCtx(context.get(), target.data(), target.size(), source.data(), source.size());
        if (ZSTD_isError(written) != 0U) {
            return makeError("level {}'s blocks didn't inflate: {}", level, ZSTD_getErrorName(written));
        }
        if (written != target.size()) {
            return makeError("level {} inflated to {} bytes, where its size is {}", level, written, target.size());
        }
    }
    return m_levels;
}

Result<Ktx2Image> readKtx2(std::span<const std::byte> file) {
    auto texture = Ktx2Texture::open(file);
    if (!texture) {
        return std::unexpected(texture.error());
    }
    Ktx2Image image{.format = texture->format(), .width = texture->width(), .height = texture->height()};
    image.data.resize(texture->dataBytes());
    auto levels = texture->load(image.data);
    if (!levels) {
        return makeError("not a readable KTX2 file: {}", levels.error().message);
    }
    image.levels = std::move(*levels);
    return image;
}

} // namespace vcpt::scene
