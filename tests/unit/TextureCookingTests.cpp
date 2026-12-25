#include "cooker/Cooker.h"
#include "cooker/TextureCooking.h"

#include <doctest/doctest.h>
#include <vulkan/vulkan_core.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

using namespace vcpt;
using namespace vcpt::scene;
using namespace vcpt::tools;

namespace {

const std::filesystem::path kGenerated = std::filesystem::path(VCPT_ASSET_DIR) / "generated";

// BC7 and BC5 reproduce smooth or flat 8-bit data to within a few codes.
constexpr float kBlockTolerance = 4.0F / 255.0F;
// A 4x4 block's average survives BC compression much better than its single texels: a block holding two independent
// gradients is off by up to 28 codes per texel in quick BC7 and 8 in max (measured on the textured quad).
constexpr float kBlockMeanTolerance = 2.0F / 255.0F;

DecodedImage solidImage(uint32_t width, uint32_t height) {
    return DecodedImage{.width = width, .height = height, .rgba8 = std::vector<uint8_t>(size_t{width} * height * 4)};
}

void setTexel(DecodedImage& image, uint32_t x, uint32_t y, std::array<uint8_t, 4> rgba) {
    const size_t first = ((size_t{y} * image.width) + x) * 4;
    std::ranges::copy(rgba, image.rgba8.begin() + static_cast<std::ptrdiff_t>(first));
}

CookedTexture cookAndRead(const DecodedImage& image, const TextureSettings& settings) {
    auto ktx2 = cookTexture(image, settings);
    REQUIRE_MESSAGE(ktx2.has_value(), (ktx2 ? std::string() : ktx2.error().message));
    auto cooked = readCookedTexture(*ktx2);
    REQUIRE_MESSAGE(cooked.has_value(), (cooked ? std::string() : cooked.error().message));
    return std::move(*cooked);
}

// The average of one 4x4 block (block coordinates) of a 16-texel-wide level.
float4 blockMean(const CookedLevel& level, uint32_t blockX, uint32_t blockY) {
    float4 sum{0.0F, 0.0F, 0.0F, 0.0F};
    for (uint32_t y = 0; y < 4; ++y) {
        for (uint32_t x = 0; x < 4; ++x) {
            sum += level.texels[((blockY * 4 + y) * level.width) + (blockX * 4) + x];
        }
    }
    return sum / 16.0F;
}

// The fraction of a level's texels that pass an alpha test at `cutoff` (glTF: opaque when alpha >= cutoff).
float coverage(const CookedLevel& level, float cutoff) {
    const auto passing = std::ranges::count_if(level.texels, [&](const float4& texel) { return texel.w >= cutoff; });
    return static_cast<float>(passing) / static_cast<float>(level.texels.size());
}

// Foliage-like alpha: value noise on a 2-texel lattice, pushed to high contrast so about 25% of texels are opaque.
// Box-filtered mips drift toward the mean alpha, below the cutoff, so without correction their coverage collapses:
// from 25% to under 2% by the 4x4 level (simulated in plain box filtering).
DecodedImage foliage(uint32_t size) {
    constexpr uint32_t kCell = 2;
    const uint32_t lattice = (size / kCell) + 1;
    std::vector<float> values(size_t{lattice} * lattice);
    uint32_t state = 12345;
    for (float& value : values) {
        state = (state * 1664525U) + 1013904223U; // Numerical Recipes LCG
        value = static_cast<float>(state >> 8) / static_cast<float>(1U << 24);
    }
    DecodedImage image = solidImage(size, size);
    for (uint32_t y = 0; y < size; ++y) {
        for (uint32_t x = 0; x < size; ++x) {
            const float fx = static_cast<float>(x % kCell) / kCell;
            const float fy = static_cast<float>(y % kCell) / kCell;
            const size_t cx = x / kCell;
            const size_t cy = y / kCell;
            const float top = std::lerp(values[(cy * lattice) + cx], values[(cy * lattice) + cx + 1], fx);
            const float bottom =
                std::lerp(values[((cy + 1) * lattice) + cx], values[((cy + 1) * lattice) + cx + 1], fx);
            const float noise = std::lerp(top, bottom, fy);
            const float alpha = std::clamp(((noise - 0.65F) * 8.0F) + 0.5F, 0.0F, 1.0F);
            setTexel(image, x, y, {40, 120, 30, static_cast<uint8_t>(std::lround(alpha * 255.0F))});
        }
    }
    return image;
}

} // namespace

TEST_CASE("each texture role cooks to its BC format with a full Zstd-compressed mip chain") {
    auto scene = cookGltf(kGenerated / "textured_quad.gltf");
    REQUIRE_MESSAGE(scene.has_value(), (scene ? std::string() : scene.error().message));
    const Package& p = scene->package;
    const Material& m = p.materials[0];

    const auto read = [&](uint32_t index) {
        REQUIRE(index < p.textures.size());
        auto cooked = readCookedTexture(p.textures[index].ktx2);
        REQUIRE_MESSAGE(cooked.has_value(), (cooked ? std::string() : cooked.error().message));
        CHECK(cooked->zstd);
        // 16x16 down to 1x1.
        REQUIRE(cooked->levels.size() == 5);
        for (size_t level = 0; level < 5; ++level) {
            CHECK(cooked->levels[level].width == (16U >> level));
            CHECK(cooked->levels[level].height == (16U >> level));
        }
        return std::move(*cooked);
    };

    // Where each channel lands, checked on 4x4 block averages. A block at (bx, by) covers texels 4bx to 4bx + 3, so a
    // channel holding 17x averages 17 (4bx + 1.5).
    const auto ramp = [](uint32_t block) {
        return 17.0F * ((4.0F * static_cast<float>(block)) + 1.5F) / 255.0F;
    };
    const std::array<std::pair<uint32_t, uint32_t>, 4> blocks = {std::pair{0U, 0U}, std::pair{3U, 0U},
                                                                 std::pair{0U, 3U}, std::pair{2U, 1U}};

    // Base color: the generator's PNG is (17x, 17y, 128), stored sRGB-encoded as BC7 sRGB.
    const CookedTexture base = read(m.baseColorTexture);
    CHECK(base.vkFormat == VK_FORMAT_BC7_SRGB_BLOCK);
    for (const auto [bx, by] : blocks) {
        CAPTURE(bx);
        CAPTURE(by);
        const float4 mean = blockMean(base.levels[0], bx, by);
        CHECK(std::abs(mean.x - ramp(bx)) <= kBlockMeanTolerance);
        CHECK(std::abs(mean.y - ramp(by)) <= kBlockMeanTolerance);
        CHECK(std::abs(mean.z - (128.0F / 255.0F)) <= kBlockMeanTolerance);
    }

    // Metallic-roughness: glTF's B (metallic, 17y) lands in R and G (roughness, 17x) stays in G.
    const CookedTexture metallicRoughness = read(m.metallicRoughnessTexture);
    CHECK(metallicRoughness.vkFormat == VK_FORMAT_BC5_UNORM_BLOCK);
    for (const auto [bx, by] : blocks) {
        CAPTURE(bx);
        CAPTURE(by);
        const float4 mean = blockMean(metallicRoughness.levels[0], bx, by);
        CHECK(std::abs(mean.x - ramp(by)) <= kBlockMeanTolerance);
        CHECK(std::abs(mean.y - ramp(bx)) <= kBlockMeanTolerance);
    }

    // Normal: flat (0, 0, 1) stores x and y at the middle of the range, on every level.
    const CookedTexture normal = read(m.normalTexture);
    CHECK(normal.vkFormat == VK_FORMAT_BC5_UNORM_BLOCK);
    for (const CookedLevel& level : normal.levels) {
        for (const float4& texel : level.texels) {
            CHECK(std::abs(texel.x - 0.5F) <= kBlockTolerance);
            CHECK(std::abs(texel.y - 0.5F) <= kBlockTolerance);
        }
    }

    // Emission (255, 128, 0) without the HDR flag: BC7 sRGB.
    const CookedTexture emission = read(m.emissionTexture);
    CHECK(emission.vkFormat == VK_FORMAT_BC7_SRGB_BLOCK);
    const float4 glow = emission.levels[0].texels[0];
    CHECK(std::abs(glow.x - 1.0F) <= kBlockTolerance);
    CHECK(std::abs(glow.y - (128.0F / 255.0F)) <= kBlockTolerance);
    CHECK(glow.z <= kBlockTolerance);
    CHECK(glow.w >= 1.0F - kBlockTolerance); // set opaque so BC7 spends no bits on it; nothing reads it
}

TEST_CASE("mips of sRGB data are filtered in linear space") {
    // A one-texel black and white checker. Its average is linear 0.5, which sRGB encodes as 0.735 (188), not 0.5.
    DecodedImage checker = solidImage(4, 4);
    for (uint32_t y = 0; y < 4; ++y) {
        for (uint32_t x = 0; x < 4; ++x) {
            const uint8_t value = (x + y) % 2 == 0 ? 255 : 0;
            setTexel(checker, x, y, {value, value, value, 255});
        }
    }
    const CookedTexture cooked = cookAndRead(checker, {.usage = TextureUsage::BaseColor});
    REQUIRE(cooked.levels.size() == 3);
    const float expected = 1.055F * std::pow(0.5F, 1.0F / 2.4F) - 0.055F;
    for (const float4& texel : cooked.levels[1].texels) {
        CHECK(std::abs(texel.x - expected) <= kBlockTolerance);
    }
}

TEST_CASE("normal map mips are renormalized") {
    // Alternating (0.6, 0, 0.8) and (0, 0.6, 0.8). Each 2x2 average is (0.3, 0.3, 0.8), 0.906 long; renormalized,
    // x and y are 0.331 (stored 0.666) instead of 0.3 (stored 0.65).
    DecodedImage tilted = solidImage(4, 4);
    for (uint32_t y = 0; y < 4; ++y) {
        for (uint32_t x = 0; x < 4; ++x) {
            const bool alongX = (x + y) % 2 == 0;
            const auto encode = [](float v) {
                return static_cast<uint8_t>(std::lround((v + 1.0F) * 127.5F));
            };
            setTexel(tilted, x, y, {encode(alongX ? 0.6F : 0.0F), encode(alongX ? 0.0F : 0.6F), encode(0.8F), 255});
        }
    }
    const CookedTexture cooked = cookAndRead(tilted, {.usage = TextureUsage::Normal});
    REQUIRE(cooked.levels.size() == 3);
    const float renormalized = 0.3F / std::sqrt((0.3F * 0.3F) + (0.3F * 0.3F) + (0.8F * 0.8F));
    for (const float4& texel : cooked.levels[1].texels) {
        CHECK(std::abs(texel.x - ((renormalized * 0.5F) + 0.5F)) <= 2.0F / 255.0F);
        CHECK(std::abs(texel.y - ((renormalized * 0.5F) + 0.5F)) <= 2.0F / 255.0F);
    }
}

// the design notes, step 1: the spread is sqrt(1 - r), r the length of the mean of mip 0's unit
// normals over a texel's footprint, before the normal mips renormalize it away.
TEST_CASE("normal map mips keep their spread") {
    // The renormalization test's pattern: every texel of mips 1 and 2 averages (0.6, 0, 0.8) and (0, 0.6, 0.8) to
    // (0.3, 0.3, 0.8), r = sqrt(0.82).
    DecodedImage tilted = solidImage(4, 4);
    const auto encode = [](float v) {
        return static_cast<uint8_t>(std::lround((v + 1.0F) * 127.5F));
    };
    for (uint32_t y = 0; y < 4; ++y) {
        for (uint32_t x = 0; x < 4; ++x) {
            const bool alongX = (x + y) % 2 == 0;
            setTexel(tilted, x, y, {encode(alongX ? 0.6F : 0.0F), encode(alongX ? 0.0F : 0.6F), encode(0.8F), 255});
        }
    }
    const CookedTexture cooked = cookAndRead(tilted, {.usage = TextureUsage::NormalSpread});
    CHECK(cooked.vkFormat == VK_FORMAT_BC4_UNORM_BLOCK);
    REQUIRE(cooked.levels.size() == 3);
    for (const float4& texel : cooked.levels[0].texels) {
        CHECK(texel.x <= 1.0F / 255.0F); // unit normals: no spread
    }
    // The 8-bit source's normals are within half a code of the pattern's, which moves r by under 0.003.
    const float expected = std::sqrt(1.0F - std::sqrt(0.82F));
    for (size_t level = 1; level < 3; ++level) {
        CAPTURE(level);
        for (const float4& texel : cooked.levels[level].texels) {
            CHECK(std::abs(texel.x - expected) <= kBlockTolerance);
        }
    }

    // A flat map spreads nowhere, at any level.
    DecodedImage flat = solidImage(8, 8);
    for (uint32_t y = 0; y < 8; ++y) {
        for (uint32_t x = 0; x < 8; ++x) {
            setTexel(flat, x, y, {128, 128, 255, 255});
        }
    }
    for (const CookedLevel& level : cookAndRead(flat, {.usage = TextureUsage::NormalSpread}).levels) {
        for (const float4& texel : level.texels) {
            CHECK(texel.x <= 1.0F / 255.0F);
        }
    }
}

// KHR_materials_anisotropy's direction (red, green) and strength (blue) become one vector, so a mip averages opposite
// directions toward no stretch instead of toward a strong one between them.
TEST_CASE("anisotropy textures hold the direction times the strength, and average as vectors") {
    DecodedImage brushed = solidImage(4, 4);
    for (uint32_t y = 0; y < 4; ++y) {
        for (uint32_t x = 0; x < 4; ++x) {
            // Mip 0's halves: along +x at strength 1, along +y at strength 0.4.
            const bool left = x < 2;
            setTexel(brushed, x, y,
                     {left ? uint8_t{255} : uint8_t{128}, left ? uint8_t{128} : uint8_t{255},
                      left ? uint8_t{255} : uint8_t{102}, 255});
        }
    }
    const CookedTexture cooked = cookAndRead(brushed, {.usage = TextureUsage::Anisotropy});
    CHECK(cooked.vkFormat == VK_FORMAT_BC5_UNORM_BLOCK);
    REQUIRE(cooked.levels.size() == 3);
    const auto vector = [](const float4& texel) {
        return float2{(texel.x * 2.0F) - 1.0F, (texel.y * 2.0F) - 1.0F};
    };
    const float2 strong = vector(cooked.levels[1].texels[0]);
    CHECK(std::abs(strong.x - 1.0F) <= 0.03F);
    CHECK(std::abs(strong.y) <= 0.03F);
    const float2 weak = vector(cooked.levels[1].texels[1]);
    CHECK(std::abs(weak.x) <= 0.03F);
    CHECK(std::abs(weak.y - 0.4F) <= 0.03F);
    const float2 both = vector(cooked.levels[2].texels[0]);
    CHECK(std::abs(both.x - 0.5F) <= 0.03F);
    CHECK(std::abs(both.y - 0.2F) <= 0.03F);
}

// KHR_materials_clearcoat reads its weight from red and its roughness from green, each texture's own.
TEST_CASE("clear coat textures keep red and green as they are") {
    const DecodedImage coat = [] {
        DecodedImage image = solidImage(4, 4);
        for (uint32_t y = 0; y < 4; ++y) {
            for (uint32_t x = 0; x < 4; ++x) {
                setTexel(image, x, y, {204, 51, 255, 255});
            }
        }
        return image;
    }();
    const CookedTexture cooked = cookAndRead(coat, {.usage = TextureUsage::Coat});
    CHECK(cooked.vkFormat == VK_FORMAT_BC5_UNORM_BLOCK);
    for (const CookedLevel& level : cooked.levels) {
        CHECK(std::abs(level.texels[0].x - 0.8F) <= 0.01F);
        CHECK(std::abs(level.texels[0].y - 0.2F) <= 0.01F);
    }
}

TEST_CASE("alpha-masked base color keeps its coverage down the mip chain") {
    constexpr float kCutoff = 0.5F;
    const DecodedImage leaves = foliage(64);
    const CookedTexture scaled =
        cookAndRead(leaves, {.usage = TextureUsage::BaseColor, .alphaCoverageCutoff = kCutoff});
    const CookedTexture plain = cookAndRead(leaves, {.usage = TextureUsage::BaseColor});
    REQUIRE(scaled.levels.size() == 7);

    const float reference = coverage(scaled.levels[0], kCutoff);
    INFO("mip 0 coverage ", reference);
    CHECK(reference > 0.15F);
    CHECK(reference < 0.35F);
    float worstPlain = 0.0F;
    // Down to 8x8. At 4x4 the 16 texels can only approximate a fraction coarsely, and DirectXTex's subsampled
    // coverage estimate lands at 12.5% there (unscaled: 0%).
    for (size_t level = 1; level <= 3; ++level) {
        CAPTURE(level);
        const float withScaling = coverage(scaled.levels[level], kCutoff);
        const float without = coverage(plain.levels[level], kCutoff);
        INFO("coverage with scaling ", withScaling, ", without ", without);
        CHECK(std::abs(withScaling - reference) <= 0.1F);
        worstPlain = std::max(worstPlain, std::abs(without - reference));
    }
    // Without the correction the coverage does drift, so the check above means something.
    CHECK(worstPlain > 0.15F);
}

TEST_CASE("max BC7 quality is at least as accurate as quick") {
    const DecodedImage leaves = foliage(64);
    const auto error = [&](Bc7Quality quality) {
        const CookedTexture cooked = cookAndRead(leaves, {.usage = TextureUsage::BaseColor, .bc7Quality = quality});
        double sum = 0.0;
        for (size_t i = 0; i < cooked.levels[0].texels.size(); ++i) {
            for (size_t c = 0; c < 4; ++c) {
                const double difference = (cooked.levels[0].texels[i][c] * 255.0) - leaves.rgba8[(i * 4) + c];
                sum += difference * difference;
            }
        }
        return sum;
    };
    const double quick = error(Bc7Quality::Quick);
    const double max = error(Bc7Quality::Max);
    INFO("squared error: quick ", quick, ", max ", max);
    CHECK(max <= quick);
}

TEST_CASE("HDR emission cooks to BC6H in linear float") {
    DecodedImage bright{.width = 8, .height = 8};
    bright.rgba32f.resize(size_t{8} * 8 * 4);
    for (size_t i = 0; i < 64; ++i) {
        bright.rgba32f[(i * 4) + 0] = 20.0F;
        bright.rgba32f[(i * 4) + 1] = 2.5F;
        bright.rgba32f[(i * 4) + 2] = 0.125F;
        bright.rgba32f[(i * 4) + 3] = 1.0F;
    }
    const CookedTexture hdr = cookAndRead(bright, {.usage = TextureUsage::Emission, .hdr = true});
    CHECK(hdr.vkFormat == VK_FORMAT_BC6H_UFLOAT_BLOCK);
    const float4 texel = hdr.levels[0].texels[0];
    CHECK(texel.x == doctest::Approx(20.0F).epsilon(0.02));
    CHECK(texel.y == doctest::Approx(2.5F).epsilon(0.02));
    CHECK(texel.z == doctest::Approx(0.125F).epsilon(0.05));

    // An 8-bit source flagged HDR is decoded from sRGB to linear first: 128 is 0.2158.
    DecodedImage orange = solidImage(4, 4);
    for (uint32_t y = 0; y < 4; ++y) {
        for (uint32_t x = 0; x < 4; ++x) {
            setTexel(orange, x, y, {255, 128, 0, 255});
        }
    }
    const CookedTexture linear = cookAndRead(orange, {.usage = TextureUsage::Emission, .hdr = true});
    CHECK(linear.levels[0].texels[0].x == doctest::Approx(1.0F).epsilon(0.02));
    CHECK(linear.levels[0].texels[0].y == doctest::Approx(0.2158F).epsilon(0.02));

    // A float image anywhere but HDR emission is an error, not a silent clamp.
    CHECK_FALSE(cookTexture(bright, {.usage = TextureUsage::BaseColor}).has_value());
}

TEST_CASE("the texture cache serves what was cooked, keyed by source and settings") {
    const std::filesystem::path cache = std::filesystem::temp_directory_path() / "vcpt_texture_cache_tests";
    std::filesystem::remove_all(cache);

    auto first = cookGltf(kGenerated / "textured_quad.gltf", {.textureCache = cache});
    REQUIRE(first.has_value());
    CHECK(first->stats.texturesCooked == 5); // four images, the normal map's also as its spread
    CHECK(first->stats.texturesFromCache == 0);

    auto second = cookGltf(kGenerated / "textured_quad.gltf", {.textureCache = cache});
    REQUIRE(second.has_value());
    CHECK(second->stats.texturesCooked == 0);
    CHECK(second->stats.texturesFromCache == 5);
    CHECK(serialize(first->package) == serialize(second->package));

    const std::vector<std::byte> source(64, std::byte{7});
    const uint64_t key = TextureCache::key(source, {.usage = TextureUsage::BaseColor});
    CHECK(key != TextureCache::key(source, {.usage = TextureUsage::BaseColor, .alphaCoverageCutoff = 0.5F}));
    CHECK(key != TextureCache::key(source, {.usage = TextureUsage::Emission}));
    CHECK(key != TextureCache::key(std::vector<std::byte>(64, std::byte{8}), {.usage = TextureUsage::BaseColor}));
    // BC7 quality keys BC7 roles only, so a max-quality cook still reuses cached BC5 textures.
    CHECK(key != TextureCache::key(source, {.usage = TextureUsage::BaseColor, .bc7Quality = Bc7Quality::Max}));
    CHECK(TextureCache::key(source, {.usage = TextureUsage::Normal}) ==
          TextureCache::key(source, {.usage = TextureUsage::Normal, .bc7Quality = Bc7Quality::Max}));
    std::filesystem::remove_all(cache);
}

TEST_CASE("the alpha-cutout material's texture cooks with coverage, and garbage images are refused") {
    auto scene = cookGltf(kGenerated / "alpha_quad.gltf");
    REQUIRE(scene.has_value());
    const Package& p = scene->package;
    REQUIRE(p.textures.size() == 1);
    CHECK(p.materials[0].baseColorTexture == 0);
    auto cooked = readCookedTexture(p.textures[0].ktx2);
    REQUIRE(cooked.has_value());
    // The 8x8 checker of 2x2 cells: half the texels are opaque.
    CHECK(coverage(cooked->levels[0], 0.5F) == doctest::Approx(0.5F));

    const std::string text = "not an image";
    CHECK_FALSE(decodeImage(std::as_bytes(std::span(text))).has_value());
}
