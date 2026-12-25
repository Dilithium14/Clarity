#include "cooker/TextureCooking.h"

#include <ktx.h>
#include <vulkan/vulkan_core.h>

#include <DirectXPackedVector.h>
#include <DirectXTex.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <stb_image.h>
#include <thread>
#include <utility>

namespace vcpt::tools {

namespace {

// Zstd level for the KTX2 supercompression. BC blocks compress only modestly whatever the level; 10 keeps writing
// fast, and the texture cache means it's paid once per texture anyway.
constexpr uint32_t kZstdLevel = 10;

struct KtxDeleter {
    void operator()(ktxTexture2* texture) const { ktxTexture2_Destroy(texture); }
};
using KtxTexture = std::unique_ptr<ktxTexture2, KtxDeleter>;

// The sRGB transfer function, decoding. Source: IEC 61966-2-1:1999.
float srgbToLinear(float encoded) {
    return encoded <= 0.04045F ? encoded / 12.92F : std::pow((encoded + 0.055F) / 1.055F, 2.4F);
}

float unorm8(uint8_t value) {
    return static_cast<float>(value) / 255.0F;
}

// An 8-bit normal map component, [0, 255] to [-1, 1].
float snormFromUnorm8(uint8_t value) {
    return (static_cast<float>(value) / 127.5F) - 1.0F;
}

std::string hresultMessage(const char* what, HRESULT result) {
    return std::format("{} failed (HRESULT 0x{:08X})", what, static_cast<uint32_t>(result));
}

DXGI_FORMAT compressedFormat(const TextureSettings& settings) {
    switch (settings.usage) {
    case scene::TextureUsage::BaseColor:
        return DXGI_FORMAT_BC7_UNORM_SRGB;
    case scene::TextureUsage::MetallicRoughness:
    case scene::TextureUsage::Normal:
    case scene::TextureUsage::Anisotropy:
    case scene::TextureUsage::Coat:
        return DXGI_FORMAT_BC5_UNORM;
    case scene::TextureUsage::Emission:
        return settings.hdr ? DXGI_FORMAT_BC6H_UF16 : DXGI_FORMAT_BC7_UNORM_SRGB;
    case scene::TextureUsage::NormalSpread:
        return DXGI_FORMAT_BC4_UNORM;
    }
    return DXGI_FORMAT_UNKNOWN;
}

// Mip 0 in the format its mips are filtered in. sRGB formats make DirectXTex filter in linear space; normal maps go
// through float so the vectors can be renormalized after filtering, and their spread measured before it.
Result<DirectX::ScratchImage> baseLevel(const DecodedImage& image, const TextureSettings& settings) {
    using DirectX::ScratchImage;
    const bool hdrTarget = settings.usage == scene::TextureUsage::Emission && settings.hdr;
    if (image.isHdr() && !hdrTarget) {
        return makeError("a Radiance .hdr image can only be HDR emission (extras.emissionHdr)");
    }

    DXGI_FORMAT format = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
    const bool normals =
        settings.usage == scene::TextureUsage::Normal || settings.usage == scene::TextureUsage::NormalSpread;
    if (hdrTarget || normals) {
        format = DXGI_FORMAT_R32G32B32A32_FLOAT;
    } else if (settings.usage == scene::TextureUsage::MetallicRoughness ||
               settings.usage == scene::TextureUsage::Anisotropy || settings.usage == scene::TextureUsage::Coat) {
        format = DXGI_FORMAT_R8G8_UNORM;
    }
    ScratchImage base;
    if (const HRESULT result = base.Initialize2D(format, image.width, image.height, 1, 1); FAILED(result)) {
        return makeError("{}", hresultMessage("ScratchImage::Initialize2D", result));
    }
    const DirectX::Image& target = *base.GetImage(0, 0, 0);
    uint8_t* const pixels = target.pixels;

    const auto rows = [&](auto&& writeTexel) {
        for (size_t y = 0; y < image.height; ++y) {
            for (size_t x = 0; x < image.width; ++x) {
                writeTexel((y * image.width) + x, pixels + (y * target.rowPitch), x);
            }
        }
    };
    switch (settings.usage) {
    case scene::TextureUsage::BaseColor:
        rows([&](size_t i, uint8_t* row, size_t x) { std::memcpy(row + (x * 4), &image.rgba8[i * 4], 4); });
        break;
    case scene::TextureUsage::MetallicRoughness:
        // glTF: roughness in G, metallic in B. Cooked: metallic in R, roughness in G.
        rows([&](size_t i, uint8_t* row, size_t x) {
            row[x * 2] = image.rgba8[(i * 4) + 2];
            row[(x * 2) + 1] = image.rgba8[(i * 4) + 1];
        });
        break;
    case scene::TextureUsage::Coat:
        // glTF: the weight in R, the roughness in G, each read from its own image.
        rows([&](size_t i, uint8_t* row, size_t x) { std::memcpy(row + (x * 2), &image.rgba8[i * 4], 2); });
        break;
    case scene::TextureUsage::Anisotropy:
        // glTF: the direction in R and G, the strength in B. One vector, the direction times the strength, so the mips
        // average opposing directions toward none.
        rows([&](size_t i, uint8_t* row, size_t x) {
            float2 direction{snormFromUnorm8(image.rgba8[i * 4]), snormFromUnorm8(image.rgba8[(i * 4) + 1])};
            const float size = std::hypot(direction.x, direction.y);
            direction = size > 0.0F ? float2{direction.x / size, direction.y / size} : float2{1.0F, 0.0F};
            const float strength = unorm8(image.rgba8[(i * 4) + 2]);
            const auto stored = [&](float component) {
                return static_cast<uint8_t>(std::lround(((component * strength * 0.5F) + 0.5F) * 255.0F));
            };
            row[x * 2] = stored(direction.x);
            row[(x * 2) + 1] = stored(direction.y);
        });
        break;
    case scene::TextureUsage::Normal:
    case scene::TextureUsage::NormalSpread:
        rows([&](size_t i, uint8_t* row, size_t x) {
            float3 n{snormFromUnorm8(image.rgba8[i * 4]), snormFromUnorm8(image.rgba8[(i * 4) + 1]),
                     snormFromUnorm8(image.rgba8[(i * 4) + 2])};
            n = length(n) > 0.0F ? normalize(n) : float3{0.0F, 0.0F, 1.0F};
            const std::array<float, 4> value = {n.x, n.y, n.z, 0.0F};
            std::memcpy(row + (x * 16), value.data(), 16);
        });
        break;
    case scene::TextureUsage::Emission:
        if (hdrTarget) {
            rows([&](size_t i, uint8_t* row, size_t x) {
                std::array<float, 4> value{};
                for (size_t c = 0; c < 3; ++c) {
                    value[c] = image.isHdr() ? std::max(image.rgba32f[(i * 4) + c], 0.0F)
                                             : srgbToLinear(unorm8(image.rgba8[(i * 4) + c]));
                }
                value[3] = 1.0F;
                std::memcpy(row + (x * 16), value.data(), 16);
            });
        } else {
            // Emission has no alpha; an opaque alpha leaves BC7 all its bits for color.
            rows([&](size_t i, uint8_t* row, size_t x) {
                std::memcpy(row + (x * 4), &image.rgba8[i * 4], 3);
                row[(x * 4) + 3] = 255;
            });
        }
        break;
    }
    return base;
}

// Unit vectors again after box filtering, which shortens them; a texel whose vectors cancel out points straight up.
void renormalizeNormals(DirectX::ScratchImage& mips) {
    for (size_t level = 0; level < mips.GetMetadata().mipLevels; ++level) {
        const DirectX::Image& image = *mips.GetImage(level, 0, 0);
        for (size_t y = 0; y < image.height; ++y) {
            auto* row = reinterpret_cast<float*>(image.pixels + (y * image.rowPitch));
            for (size_t x = 0; x < image.width; ++x) {
                float* texel = row + (x * 4);
                float3 n{texel[0], texel[1], texel[2]};
                const float nLength = length(n);
                n = nLength > 1e-6F && std::isfinite(nLength) ? n / nLength : float3{0.0F, 0.0F, 1.0F};
                texel[0] = n.x;
                texel[1] = n.y;
                texel[2] = n.z;
            }
        }
    }
}

// Each mip texel's spread before renormalizing, as R8: s = sqrt(1 - r), r the length of the mean of mip 0's unit
// normals over the texel's footprint (box filtering a chain mip from mip averages them; for a size that isn't a power
// of two, approximately). r is the von Mises-Fisher lobe's mean length, which the shader turns into its concentration:
// r = coth(kappa) - 1 / kappa. The square root spends the 8 bits near r = 1, where a sharp specular lobe feels a small
// spread (s = 0.1 is 1 - r = 0.01). Mip 0 reads 0.
// Sources: Han, Sun, Ramamoorthi and Grinspun, "Frequency Domain Normal Map Filtering", SIGGRAPH 2007, equation 16;
// Toksvig, "Mipmapping Normal Maps", JGT 2005 (the mean normal's length); Google Filament,
// tools/roughness-prefilter (each texel averages mip 0's unit normals over its footprint).
Result<DirectX::ScratchImage> packNormalSpreadR8(const DirectX::ScratchImage& mips) {
    const DirectX::TexMetadata& metadata = mips.GetMetadata();
    DirectX::ScratchImage packed;
    if (const HRESULT result =
            packed.Initialize2D(DXGI_FORMAT_R8_UNORM, metadata.width, metadata.height, 1, metadata.mipLevels);
        FAILED(result)) {
        return makeError("{}", hresultMessage("ScratchImage::Initialize2D", result));
    }
    for (size_t level = 0; level < metadata.mipLevels; ++level) {
        const DirectX::Image& source = *mips.GetImage(level, 0, 0);
        const DirectX::Image& target = *packed.GetImage(level, 0, 0);
        for (size_t y = 0; y < source.height; ++y) {
            const auto* in = reinterpret_cast<const float*>(source.pixels + (y * source.rowPitch));
            uint8_t* out = target.pixels + (y * target.rowPitch);
            for (size_t x = 0; x < source.width; ++x) {
                const float r = length(float3{in[x * 4], in[(x * 4) + 1], in[(x * 4) + 2]});
                const float spread = std::isfinite(r) ? std::sqrt(std::clamp(1.0F - r, 0.0F, 1.0F)) : 1.0F;
                out[x] = static_cast<uint8_t>(std::lround(spread * 255.0F));
            }
        }
    }
    return packed;
}

// The renormalized float normals as RG8: x and y mapped from [-1, 1] to [0, 1]. z is reconstructed when sampled.
Result<DirectX::ScratchImage> packNormalsRg8(const DirectX::ScratchImage& mips) {
    const DirectX::TexMetadata& metadata = mips.GetMetadata();
    DirectX::ScratchImage packed;
    if (const HRESULT result =
            packed.Initialize2D(DXGI_FORMAT_R8G8_UNORM, metadata.width, metadata.height, 1, metadata.mipLevels);
        FAILED(result)) {
        return makeError("{}", hresultMessage("ScratchImage::Initialize2D", result));
    }
    for (size_t level = 0; level < metadata.mipLevels; ++level) {
        const DirectX::Image& source = *mips.GetImage(level, 0, 0);
        const DirectX::Image& target = *packed.GetImage(level, 0, 0);
        for (size_t y = 0; y < source.height; ++y) {
            const auto* in = reinterpret_cast<const float*>(source.pixels + (y * source.rowPitch));
            uint8_t* out = target.pixels + (y * target.rowPitch);
            for (size_t x = 0; x < source.width; ++x) {
                for (size_t c = 0; c < 2; ++c) {
                    const float unorm = std::clamp((in[(x * 4) + c] * 0.5F) + 0.5F, 0.0F, 1.0F);
                    out[(x * 2) + c] = static_cast<uint8_t>(std::lround(unorm * 255.0F));
                }
            }
        }
    }
    return packed;
}

Result<std::vector<std::byte>> writeKtx2(const DirectX::ScratchImage& compressed, uint32_t vkFormat) {
    const DirectX::TexMetadata& metadata = compressed.GetMetadata();
    ktxTextureCreateInfo info{
        .glInternalformat = 0,
        .vkFormat = vkFormat,
        .pDfd = nullptr,
        .baseWidth = static_cast<ktx_uint32_t>(metadata.width),
        .baseHeight = static_cast<ktx_uint32_t>(metadata.height),
        .baseDepth = 1,
        .numDimensions = 2,
        .numLevels = static_cast<ktx_uint32_t>(metadata.mipLevels),
        .numLayers = 1,
        .numFaces = 1,
        .isArray = KTX_FALSE,
        .generateMipmaps = KTX_FALSE,
    };
    ktxTexture2* raw = nullptr;
    if (const KTX_error_code error = ktxTexture2_Create(&info, KTX_TEXTURE_CREATE_ALLOC_STORAGE, &raw);
        error != KTX_SUCCESS) {
        return makeError("ktxTexture2_Create failed: {}", ktxErrorString(error));
    }
    const KtxTexture texture(raw);
    for (size_t level = 0; level < metadata.mipLevels; ++level) {
        const DirectX::Image& image = *compressed.GetImage(level, 0, 0);
        if (const KTX_error_code error = ktxTexture_SetImageFromMemory(
                ktxTexture(texture.get()), static_cast<ktx_uint32_t>(level), 0, 0, image.pixels, image.slicePitch);
            error != KTX_SUCCESS) {
            return makeError("ktxTexture_SetImageFromMemory failed at level {}: {}", level, ktxErrorString(error));
        }
    }
    if (const KTX_error_code error = ktxTexture2_DeflateZstd(texture.get(), kZstdLevel); error != KTX_SUCCESS) {
        return makeError("ktxTexture2_DeflateZstd failed: {}", ktxErrorString(error));
    }
    ktx_uint8_t* bytes = nullptr;
    ktx_size_t size = 0;
    if (const KTX_error_code error = ktxTexture_WriteToMemory(ktxTexture(texture.get()), &bytes, &size);
        error != KTX_SUCCESS) {
        return makeError("ktxTexture_WriteToMemory failed: {}", ktxErrorString(error));
    }
    std::vector<std::byte> file(size);
    std::memcpy(file.data(), bytes, size);
    std::free(bytes); // NOLINT(cppcoreguidelines-no-malloc): libktx allocates the output with malloc
    return file;
}

DXGI_FORMAT dxgiFromVk(uint32_t vkFormat) {
    switch (vkFormat) {
    case VK_FORMAT_BC7_SRGB_BLOCK:
        return DXGI_FORMAT_BC7_UNORM_SRGB;
    case VK_FORMAT_BC5_UNORM_BLOCK:
        return DXGI_FORMAT_BC5_UNORM;
    case VK_FORMAT_BC6H_UFLOAT_BLOCK:
        return DXGI_FORMAT_BC6H_UF16;
    case VK_FORMAT_BC4_UNORM_BLOCK:
        return DXGI_FORMAT_BC4_UNORM;
    default:
        return DXGI_FORMAT_UNKNOWN;
    }
}

uint32_t readUint32(std::span<const std::byte> bytes, size_t offset) {
    uint32_t value = 0;
    std::memcpy(&value, bytes.data() + offset, sizeof(value));
    return value;
}

} // namespace

Result<DecodedImage> decodeImage(std::span<const std::byte> encoded) {
    if (encoded.empty() || encoded.size() > static_cast<size_t>(INT_MAX)) {
        return makeError("an image of {} bytes can't be decoded", encoded.size());
    }
    const auto* data = reinterpret_cast<const stbi_uc*>(encoded.data());
    const auto size = static_cast<int>(encoded.size());
    int width = 0;
    int height = 0;
    int channels = 0;
    DecodedImage image;
    if (stbi_is_hdr_from_memory(data, size) != 0) {
        float* pixels = stbi_loadf_from_memory(data, size, &width, &height, &channels, 4);
        if (pixels == nullptr) {
            return makeError("couldn't decode the image: {}", stbi_failure_reason());
        }
        image.rgba32f.assign(pixels,
                             pixels + (size_t{static_cast<uint32_t>(width)} * static_cast<uint32_t>(height) * 4));
        stbi_image_free(pixels);
    } else {
        stbi_uc* pixels = stbi_load_from_memory(data, size, &width, &height, &channels, 4);
        if (pixels == nullptr) {
            return makeError("couldn't decode the image: {}", stbi_failure_reason());
        }
        image.rgba8.assign(pixels, pixels + (size_t{static_cast<uint32_t>(width)} * static_cast<uint32_t>(height) * 4));
        stbi_image_free(pixels);
    }
    image.width = static_cast<uint32_t>(width);
    image.height = static_cast<uint32_t>(height);
    return image;
}

LinearImage linearEmission(const DecodedImage& image) {
    LinearImage linear{.width = image.width, .height = image.height};
    const size_t count = size_t{image.width} * image.height;
    linear.texels.resize(count);
    for (size_t i = 0; i < count; ++i) {
        for (size_t c = 0; c < 3; ++c) {
            float value = 0.0F;
            if (image.isHdr()) {
                const float source = image.rgba32f[(i * 4) + c];
                value = std::isfinite(source) && source > 0.0F ? source : 0.0F;
            } else {
                value = srgbToLinear(unorm8(image.rgba8[(i * 4) + c]));
            }
            linear.texels[i][c] = value;
        }
    }
    return linear;
}

std::string TextureSettings::key() const {
    // BC7 quality is part of the key only for textures that are BC7, so a max-quality cook still reuses BC5 and BC6H.
    const bool bc7 = compressedFormat(*this) == DXGI_FORMAT_BC7_UNORM_SRGB;
    return std::format("usage={} coverage={} hdr={} bc7={}", static_cast<uint32_t>(usage),
                       alphaCoverageCutoff ? std::format("{}", *alphaCoverageCutoff) : std::string("none"), hdr,
                       bc7 ? static_cast<int>(bc7Quality) : -1);
}

uint32_t cookedVkFormat(const TextureSettings& settings) {
    switch (compressedFormat(settings)) {
    case DXGI_FORMAT_BC7_UNORM_SRGB:
        return VK_FORMAT_BC7_SRGB_BLOCK;
    case DXGI_FORMAT_BC5_UNORM:
        return VK_FORMAT_BC5_UNORM_BLOCK;
    case DXGI_FORMAT_BC6H_UF16:
        return VK_FORMAT_BC6H_UFLOAT_BLOCK;
    case DXGI_FORMAT_BC4_UNORM:
        return VK_FORMAT_BC4_UNORM_BLOCK;
    default:
        return VK_FORMAT_UNDEFINED;
    }
}

Result<std::vector<std::byte>> cookTexture(const DecodedImage& image, const TextureSettings& settings) {
    if (image.width == 0 || image.height == 0) {
        return makeError("the image is empty");
    }
    auto base = baseLevel(image, settings);
    if (!base) {
        return std::unexpected(base.error());
    }

    // Full chain down to 1x1. Box filtering, done by DirectXTex outside WIC so every platform filters the same; for
    // sRGB formats it converts to linear, filters, and converts back.
    DirectX::ScratchImage mips;
    if (const HRESULT result = DirectX::GenerateMipMaps(
            *base->GetImage(0, 0, 0), DirectX::TEX_FILTER_BOX | DirectX::TEX_FILTER_FORCE_NON_WIC, 0, mips);
        FAILED(result)) {
        return makeError("{}", hresultMessage("GenerateMipMaps", result));
    }

    // Alpha-tested foliage thins out with distance when mips average its alpha. Scaling each mip's alpha so the
    // fraction of texels passing the cutoff stays that of mip 0 keeps its coverage.
    // Source: Castaño, "Computing Alpha Mipmaps", 2010 (the-witness.net); DirectXTex ScaleMipMapsAlphaForCoverage.
    if (settings.alphaCoverageCutoff && settings.usage == scene::TextureUsage::BaseColor) {
        DirectX::ScratchImage scaled;
        HRESULT result = scaled.Initialize(mips.GetMetadata());
        if (SUCCEEDED(result)) {
            result = DirectX::ScaleMipMapsAlphaForCoverage(mips.GetImages(), mips.GetImageCount(), mips.GetMetadata(),
                                                           0, *settings.alphaCoverageCutoff, scaled);
        }
        if (FAILED(result)) {
            return makeError("{}", hresultMessage("ScaleMipMapsAlphaForCoverage", result));
        }
        mips = std::move(scaled);
    }

    if (settings.usage == scene::TextureUsage::Normal) {
        renormalizeNormals(mips);
        auto packed = packNormalsRg8(mips);
        if (!packed) {
            return std::unexpected(packed.error());
        }
        mips = std::move(*packed);
    } else if (settings.usage == scene::TextureUsage::NormalSpread) {
        auto packed = packNormalSpreadR8(mips);
        if (!packed) {
            return std::unexpected(packed.error());
        }
        mips = std::move(*packed);
    }

    DirectX::ScratchImage compressed;
    if (const HRESULT result = DirectX::Compress(
            mips.GetImages(), mips.GetImageCount(), mips.GetMetadata(), compressedFormat(settings),
            settings.bc7Quality == Bc7Quality::Quick ? DirectX::TEX_COMPRESS_BC7_QUICK : DirectX::TEX_COMPRESS_DEFAULT,
            DirectX::TEX_THRESHOLD_DEFAULT, compressed);
        FAILED(result)) {
        return makeError("{}", hresultMessage("Compress", result));
    }
    return writeKtx2(compressed, cookedVkFormat(settings));
}

Result<CookedTexture> readCookedTexture(std::span<const std::byte> ktx2) {
    // KTX2 header: the 12-byte identifier, then vkFormat at byte 12 and supercompressionScheme at byte 44.
    // Source: Khronos, "KTX File Format Specification, Version 2.0", section 3.
    constexpr size_t kHeaderSize = 80;
    if (ktx2.size() < kHeaderSize) {
        return makeError("{} bytes is too short for a KTX2 file", ktx2.size());
    }
    CookedTexture cooked{.vkFormat = readUint32(ktx2, 12), .zstd = readUint32(ktx2, 44) == KTX_SS_ZSTD};

    ktxTexture2* raw = nullptr;
    if (const KTX_error_code error =
            ktxTexture2_CreateFromMemory(reinterpret_cast<const ktx_uint8_t*>(ktx2.data()), ktx2.size(),
                                         KTX_TEXTURE_CREATE_LOAD_IMAGE_DATA_BIT, &raw);
        error != KTX_SUCCESS) {
        return makeError("couldn't read the KTX2 file: {}", ktxErrorString(error));
    }
    const KtxTexture texture(raw);
    const DXGI_FORMAT format = dxgiFromVk(cooked.vkFormat);
    if (format == DXGI_FORMAT_UNKNOWN) {
        return makeError("VkFormat {} isn't one the cooker writes", cooked.vkFormat);
    }

    for (ktx_uint32_t level = 0; level < texture->numLevels; ++level) {
        const size_t width = std::max<size_t>(texture->baseWidth >> level, 1);
        const size_t height = std::max<size_t>(texture->baseHeight >> level, 1);
        ktx_size_t offset = 0;
        if (const KTX_error_code error = ktxTexture_GetImageOffset(ktxTexture(texture.get()), level, 0, 0, &offset);
            error != KTX_SUCCESS) {
            return makeError("level {}: {}", level, ktxErrorString(error));
        }
        DirectX::Image block{.width = width, .height = height, .format = format};
        if (const HRESULT result = DirectX::ComputePitch(format, width, height, block.rowPitch, block.slicePitch);
            FAILED(result)) {
            return makeError("{}", hresultMessage("ComputePitch", result));
        }
        block.pixels = texture->pData + offset;

        // Decompressing to the format's own uncompressed counterpart keeps sRGB values encoded, as stored.
        DirectX::ScratchImage decompressed;
        if (const HRESULT result = DirectX::Decompress(block, DXGI_FORMAT_UNKNOWN, decompressed); FAILED(result)) {
            return makeError("{}", hresultMessage("Decompress", result));
        }
        const DirectX::Image& image = *decompressed.GetImage(0, 0, 0);
        CookedLevel out{.width = static_cast<uint32_t>(width), .height = static_cast<uint32_t>(height)};
        out.texels.reserve(width * height);
        for (size_t y = 0; y < height; ++y) {
            const uint8_t* row = image.pixels + (y * image.rowPitch);
            for (size_t x = 0; x < width; ++x) {
                float4 texel{0.0F, 0.0F, 0.0F, 1.0F};
                switch (image.format) {
                case DXGI_FORMAT_R8G8B8A8_UNORM:
                case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
                    texel = float4{unorm8(row[x * 4]), unorm8(row[(x * 4) + 1]), unorm8(row[(x * 4) + 2]),
                                   unorm8(row[(x * 4) + 3])};
                    break;
                case DXGI_FORMAT_R8G8_UNORM:
                    texel = float4{unorm8(row[x * 2]), unorm8(row[(x * 2) + 1]), 0.0F, 1.0F};
                    break;
                case DXGI_FORMAT_R8_UNORM:
                    texel = float4{unorm8(row[x]), 0.0F, 0.0F, 1.0F};
                    break;
                case DXGI_FORMAT_R16G16B16A16_FLOAT: {
                    std::array<uint16_t, 4> half{};
                    std::memcpy(half.data(), row + (x * 8), 8);
                    texel = float4{DirectX::PackedVector::XMConvertHalfToFloat(half[0]),
                                   DirectX::PackedVector::XMConvertHalfToFloat(half[1]),
                                   DirectX::PackedVector::XMConvertHalfToFloat(half[2]),
                                   DirectX::PackedVector::XMConvertHalfToFloat(half[3])};
                    break;
                }
                case DXGI_FORMAT_R32G32B32A32_FLOAT:
                    std::memcpy(&texel, row + (x * 16), 16);
                    break;
                default:
                    return makeError("Decompress produced DXGI format {}, which this reader doesn't handle",
                                     static_cast<uint32_t>(image.format));
                }
                out.texels.push_back(texel);
            }
        }
        cooked.levels.push_back(std::move(out));
    }
    return cooked;
}

uint64_t TextureCache::key(std::span<const std::byte> source, const TextureSettings& settings) {
    const uint64_t sourceHash = scene::fnv1a64(source);
    const std::string identity = std::format("{:016x} {} version={}", sourceHash, settings.key(), kTextureCookVersion);
    return scene::fnv1a64(std::as_bytes(std::span(identity)));
}

std::filesystem::path TextureCache::entryPath(uint64_t key) const {
    return m_directory / std::format("{:016x}.ktx2", key);
}

std::optional<std::vector<std::byte>> TextureCache::find(uint64_t key) const {
    if (m_directory.empty()) {
        return std::nullopt;
    }
    std::ifstream file(entryPath(key), std::ios::binary);
    if (!file) {
        return std::nullopt;
    }
    std::vector<char> raw{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    if (raw.size() < 12) {
        return std::nullopt;
    }
    std::vector<std::byte> bytes(raw.size());
    std::memcpy(bytes.data(), raw.data(), raw.size());
    return bytes;
}

void TextureCache::store(uint64_t key, std::span<const std::byte> ktx2) const {
    if (m_directory.empty()) {
        return;
    }
    std::error_code error;
    std::filesystem::create_directories(m_directory, error);
    // Unique per thread and moment, so cooker processes and threads writing the same entry never share a file.
    const size_t unique = std::hash<std::thread::id>{}(std::this_thread::get_id()) ^
                          static_cast<size_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    const std::filesystem::path temporary = m_directory / std::format("{:016x}.{:x}.tmp", key, unique);
    {
        std::ofstream file(temporary, std::ios::binary | std::ios::trunc);
        file.write(reinterpret_cast<const char*>(ktx2.data()), static_cast<std::streamsize>(ktx2.size()));
        if (!file) {
            file.close();
            std::filesystem::remove(temporary, error);
            return;
        }
    }
    std::filesystem::rename(temporary, entryPath(key), error);
    if (error) {
        std::filesystem::remove(temporary, error);
    }
}

} // namespace vcpt::tools
