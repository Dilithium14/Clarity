#include "cooker/EmissionAverage.h"
#include "cooker/TextureCooking.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

using namespace vcpt;
using namespace vcpt::tools;

namespace {

// A small odd-sized image (so wrapping can't hide behind a power of two) of random linear values in [0, 4).
LinearImage randomImage(uint32_t width, uint32_t height, uint32_t seed) {
    LinearImage image{.width = width, .height = height};
    uint32_t state = seed;
    const auto next = [&state] {
        state = (state * 1664525U) + 1013904223U; // Numerical Recipes LCG
        return static_cast<float>(state >> 8) / static_cast<float>(1U << 22);
    };
    image.texels.resize(size_t{width} * height);
    for (float3& texel : image.texels) {
        texel = float3{next(), next(), next()};
    }
    return image;
}

// The brute-force oracle: the nearest texel (wrapped) at n uniformly random points of the triangle, by Turk's square
// root map, with the standard error of their mean per channel.
struct Estimate {
    std::array<double, 3> mean{};
    std::array<double, 3> standardError{};
};
Estimate supersample(const LinearImage& image, const std::array<float2, 3>& uvs, uint32_t n) {
    uint64_t state = 0x9E3779B97F4A7C15ULL;
    const auto uniform = [&state] {
        state = (state * 6364136223846793005ULL) + 1442695040888963407ULL; // Knuth's MMIX LCG
        return static_cast<double>(state >> 11) * 0x1p-53;
    };
    std::array<double, 3> sum{};
    std::array<double, 3> squares{};
    for (uint32_t i = 0; i < n; ++i) {
        const double s = std::sqrt(uniform());
        const double t = uniform();
        const double b1 = s * (1.0 - t);
        const double b2 = s * t;
        const double u = uvs[0].x + (b1 * (double{uvs[1].x} - uvs[0].x)) + (b2 * (double{uvs[2].x} - uvs[0].x));
        const double v = uvs[0].y + (b1 * (double{uvs[1].y} - uvs[0].y)) + (b2 * (double{uvs[2].y} - uvs[0].y));
        const auto wrap = [](double coordinate, uint32_t size) {
            const double x = coordinate * size;
            const auto index = static_cast<int64_t>(std::floor(x - (std::floor(x / size) * size)));
            return static_cast<size_t>(std::clamp<int64_t>(index, 0, int64_t{size} - 1));
        };
        const float3& texel = image.texels[(wrap(v, image.height) * image.width) + wrap(u, image.width)];
        for (size_t c = 0; c < 3; ++c) {
            sum[c] += texel[c];
            squares[c] += double{texel[c]} * texel[c];
        }
    }
    Estimate estimate;
    for (size_t c = 0; c < 3; ++c) {
        estimate.mean[c] = sum[c] / n;
        const double variance = std::max(0.0, (squares[c] / n) - (estimate.mean[c] * estimate.mean[c]));
        estimate.standardError[c] = std::sqrt(variance / n);
    }
    return estimate;
}

// `cookedSamples` is 0 where averageOverUvTriangle clips texels exactly, else the points of its Monte Carlo estimate,
// whose own standard error then joins the oracle's.
void checkAgainstSupersampling(const LinearImage& image, const std::array<float2, 3>& uvs, uint32_t cookedSamples = 0) {
    constexpr uint32_t kSamples = 1U << 20;
    const float3 average = averageOverUvTriangle(image, uvs);
    const Estimate estimate = supersample(image, uvs, kSamples);
    for (size_t c = 0; c < 3; ++c) {
        CAPTURE(c);
        double error = estimate.standardError[c];
        if (cookedSamples > 0) {
            const double variance = error * error * kSamples;
            error = std::sqrt((error * error) + (variance / cookedSamples));
        }
        INFO("cooked ", average[c], ", supersampled ", estimate.mean[c], " ± ", estimate.standardError[c],
             ", combined standard error ", error);
        // 5 standard errors: a few dozen checks pass by chance with near certainty.
        CHECK(std::abs(average[c] - estimate.mean[c]) <= (5.0 * error) + 1e-5);
    }
}

// averageOverUvTriangle's Monte Carlo points, where it samples.
constexpr uint32_t kCookedSamples = 1U << 18;

} // namespace

TEST_CASE("textured emitter averages match a brute-force supersampled average") {
    const LinearImage image = randomImage(13, 7, 2024);
    SUBCASE("inside one tile") {
        checkAgainstSupersampling(image, {float2{0.1F, 0.2F}, float2{0.9F, 0.35F}, float2{0.4F, 0.95F}});
        checkAgainstSupersampling(image, {float2{0.7F, 0.1F}, float2{0.2F, 0.6F}, float2{0.65F, 0.9F}});
    }
    SUBCASE("across tiles, with negative UVs: wrapped as the sampler repeats") {
        checkAgainstSupersampling(image, {float2{-1.3F, -0.4F}, float2{2.7F, 0.2F}, float2{0.3F, 2.1F}});
        checkAgainstSupersampling(image, {float2{-5.05F, 3.3F}, float2{-4.2F, 3.1F}, float2{-4.9F, 4.6F}});
    }
    SUBCASE("a sliver") {
        checkAgainstSupersampling(image, {float2{0.02F, 0.1F}, float2{0.98F, 0.13F}, float2{0.5F, 0.125F}});
    }
    SUBCASE("inside one texel: exactly that texel") {
        // Texel (3, 2) covers u in [3, 4] / 13 and v in [2, 3] / 7.
        const std::array<float2, 3> uvs = {float2{3.2F / 13.0F, 2.1F / 7.0F}, float2{3.9F / 13.0F, 2.2F / 7.0F},
                                           float2{3.5F / 13.0F, 2.8F / 7.0F}};
        const float3 average = averageOverUvTriangle(image, uvs);
        const float3& texel = image.texels[(2 * 13) + 3];
        for (size_t c = 0; c < 3; ++c) {
            CHECK(average[c] == doctest::Approx(texel[c]).epsilon(1e-6));
        }
    }
    SUBCASE("collinear UVs: the average along the line") {
        checkAgainstSupersampling(image, {float2{0.11F, 0.33F}, float2{0.83F, 0.61F}, float2{0.47F, 0.47F}},
                                  kCookedSamples);
    }
    SUBCASE("more texels than kMaxCoveredTexels: a Monte Carlo estimate") {
        // About 2.5e9 texels of bounds, 2.8e7 repeats of the image: the sampled path's 262,144 random points.
        checkAgainstSupersampling(image, {float2{0.0F, 0.0F}, float2{5000.0F, 300.0F}, float2{200.0F, 9000.0F}},
                                  kCookedSamples);
    }
    SUBCASE("non-finite UVs: the whole image's average") {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const float3 average = averageOverUvTriangle(image, {float2{0.0F, 0.0F}, float2{nan, 0.5F}, float2{1, 1}});
        const float3 mean = std::accumulate(image.texels.begin(), image.texels.end(), float3{}) /
                            static_cast<float>(image.texels.size());
        for (size_t c = 0; c < 3; ++c) {
            CHECK(average[c] == doctest::Approx(mean[c]).epsilon(1e-5));
        }
    }
}

TEST_CASE("emission images decode to the linear values the sampler returns") {
    DecodedImage srgb{.width = 2, .height = 1, .rgba8 = {0, 128, 255, 255, 10, 200, 64, 0}};
    const LinearImage linear = linearEmission(srgb);
    REQUIRE(linear.texels.size() == 2);
    // IEC 61966-2-1: 128 decodes to 0.2158605, 10 (in the linear segment) to 10 / 255 / 12.92.
    CHECK(linear.texels[0].x == 0.0F);
    CHECK(linear.texels[0].y == doctest::Approx(0.2158605).epsilon(1e-5));
    CHECK(linear.texels[0].z == 1.0F);
    CHECK(linear.texels[1].x == doctest::Approx(10.0 / 255.0 / 12.92).epsilon(1e-5));

    const float inf = std::numeric_limits<float>::infinity();
    DecodedImage hdr{.width = 1, .height = 1, .rgba32f = {12.5F, -1.0F, inf, 1.0F}};
    const LinearImage linearHdr = linearEmission(hdr);
    CHECK(linearHdr.texels[0] == float3{12.5F, 0.0F, 0.0F});
}
