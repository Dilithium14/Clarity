#pragma once

// Texture cooking: decoded image in, KTX2 with a full BC-compressed mip chain out
// (the design notes, "Mesh and texture cooking"; decision 0007).

#include "core/Error.h"
#include "core/Math.h"
#include "scene/Package.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace vcpt::tools {

// A decoded source image, always four channels. 8-bit images keep their bytes; Radiance .hdr images decode to float.
struct DecodedImage {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint8_t> rgba8; // 8-bit sources: width * height * 4
    std::vector<float> rgba32f; // .hdr sources: width * height * 4, linear
    bool isHdr() const { return !rgba32f.empty(); }
};

// PNG, JPEG or Radiance .hdr, through stb_image.
Result<DecodedImage> decodeImage(std::span<const std::byte> encoded);

// An emission image as linear RGB, the values the sampler returns for its cooked format: 8-bit sources decode from
// sRGB (BC7 sRGB, or BC6H cooked from sRGB), Radiance .hdr sources are linear already (negative and non-finite values
// become 0). Rows run from the top, so texel (x, y) covers u in [x, x + 1] / width and v in [y, y + 1] / height.
struct LinearImage {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<float3> texels;
};
LinearImage linearEmission(const DecodedImage& image);

// How hard DirectXTex's BC7 encoder searches (decision 0010). Measured on 1024x1024 Sponza textures with mips, one
// thread, release build: Quick takes 16-20 s at 39.7-43.3 dB RGB PSNR; Max takes 390-600 s at 43.8-45.0 dB.
enum class Bc7Quality : uint8_t {
    Quick, // mode 6 only (TEX_COMPRESS_BC7_QUICK): the default, for every cook during development
    Max,   // DirectXTex's full default search (modes 1 and 3 to 7), for final cooks
};

// What a texture is cooked as. The same image used in two roles is cooked once per role.
struct TextureSettings {
    scene::TextureUsage usage = scene::TextureUsage::BaseColor;
    // Base color of an alpha-masked material: each mip's alpha is scaled so the fraction of texels passing this
    // cutoff matches mip 0.
    std::optional<float> alphaCoverageCutoff;
    bool hdr = false;                          // emission that needs HDR range: BC6H instead of BC7 sRGB
    Bc7Quality bc7Quality = Bc7Quality::Quick; // only affects BC7 roles

    // Identifies the settings in the texture cache key.
    std::string key() const;
};

// The format each role cooks to, as a VkFormat value:
// base color BC7 sRGB (alpha kept); metallic-roughness BC5 (R = metallic from glTF's B, G = roughness from glTF's G);
// normal BC5 (unit x and y mapped to [0, 1], z reconstructed when sampled); emission BC7 sRGB, or BC6H unsigned float;
// normal spread BC4 (sqrt(1 - r), r each mip texel's mean normal length before renormalizing); anisotropy BC5 (the
// direction in glTF's R and G, [0, 1] to [-1, 1], made unit and times the strength in its B, mapped back to [0, 1]).
uint32_t cookedVkFormat(const TextureSettings& settings);

// Builds the full mip chain (box filter, in linear space for sRGB data, renormalized for normal maps, alpha coverage
// preserved when asked), BC-compresses every level, and writes KTX2 with Zstd supercompression.
Result<std::vector<std::byte>> cookTexture(const DecodedImage& image, const TextureSettings& settings);

// A cooked texture read back and decompressed, for tests and inspection: every level as linear-or-stored RGBA float
// (sRGB formats decode to sRGB-encoded values, as stored).
struct CookedLevel {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<float4> texels;
};
struct CookedTexture {
    uint32_t vkFormat = 0;
    bool zstd = false;
    std::vector<CookedLevel> levels;
};
Result<CookedTexture> readCookedTexture(std::span<const std::byte> ktx2);

// Bumped whenever cookTexture's output changes for the same input and settings. It's separate from kCookerVersion so
// that mesh or scene changes don't throw away cooked textures.
constexpr uint32_t kTextureCookVersion = 1;

// Cooked textures on disk, keyed by a hash of the source bytes, the settings and kTextureCookVersion. DirectXTex's
// BC7 encoder takes about a minute of CPU time per 1024x1024 texture (Sponza: about 5 minutes on 16 threads, cold);
// a cache hit takes a file read. Safe for concurrent cooker processes:
// entries are written to a unique temporary name, then renamed.
class TextureCache {
public:
    // An empty directory disables the cache.
    explicit TextureCache(std::filesystem::path directory) : m_directory(std::move(directory)) {}

    static uint64_t key(std::span<const std::byte> source, const TextureSettings& settings);

    std::optional<std::vector<std::byte>> find(uint64_t key) const;
    // Failing to store isn't an error: the next cook just encodes again.
    void store(uint64_t key, std::span<const std::byte> ktx2) const;

private:
    std::filesystem::path entryPath(uint64_t key) const;

    std::filesystem::path m_directory;
};

} // namespace vcpt::tools
