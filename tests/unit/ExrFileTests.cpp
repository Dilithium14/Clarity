// EXR output (renderer/ExrFile): float32 layers round-trip bit for bit, channels land where readers expect them, and
// bad input fails cleanly.

#include "renderer/ExrFile.h"

#include <doctest/doctest.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <span>
#include <string>
#include <utility>
#include <vector>

using vcpt::float4;

namespace {

std::filesystem::path scratchFile(const std::string& name) {
    return std::filesystem::temp_directory_path() / ("vcpt_exr_test_" + name);
}

bool sameBits(float a, float b) {
    return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b);
}

} // namespace

TEST_CASE("EXR layers round-trip bit for bit") {
    constexpr uint32_t kWidth = 7; // odd sizes catch row and plane mix-ups
    constexpr uint32_t kHeight = 5;
    std::vector<float4> total;
    std::vector<float4> direct;
    for (uint32_t i = 0; i < kWidth * kHeight; ++i) {
        const auto f = static_cast<float>(i);
        // Every channel distinct, and values a lossy path would change: denormals, huge values, negatives, a third.
        total.push_back(float4{f, f + 0.5F, -f, 1.0F});
        direct.push_back(float4{std::numeric_limits<float>::denorm_min() * f, 3.0e38F, 1.0F / 3.0F + f, 1.0F});
    }
    const std::filesystem::path path = scratchFile("round_trip.exr");
    const std::vector<vcpt::renderer::ExrLayer> layers = {
        {.name = "", .pixels = total},
        {.name = "direct", .pixels = direct},
    };
    const vcpt::Result<> written = vcpt::renderer::writeExr(path, kWidth, kHeight, layers);
    REQUIRE_MESSAGE(written.has_value(), written.error().message);
    const auto read = vcpt::renderer::readExr(path);
    REQUIRE_MESSAGE(read.has_value(), read.error().message);
    CHECK(read->width == kWidth);
    CHECK(read->height == kHeight);
    REQUIRE(read->layers.size() == 2);
    REQUIRE(read->layer("") != nullptr);
    REQUIRE(read->layer("direct") != nullptr);
    size_t mismatches = 0;
    for (const auto& [name, source] : {std::pair{std::string(), &total}, std::pair{std::string("direct"), &direct}}) {
        const std::vector<float4>& back = *read->layer(name);
        REQUIRE(back.size() == source->size());
        for (size_t i = 0; i < back.size(); ++i) {
            const float4& a = (*source)[i];
            mismatches += sameBits(a.x, back[i].x) && sameBits(a.y, back[i].y) && sameBits(a.z, back[i].z) ? 0 : 1;
            mismatches += back[i].w == 1.0F ? 0 : 1; // no alpha written: it reads as 1
        }
    }
    CHECK(mismatches == 0);
    std::filesystem::remove(path);
}

TEST_CASE("EXR writing rejects a layer of the wrong size, and reading rejects a file that isn't EXR") {
    const std::vector<float4> pixels(6);
    const std::filesystem::path path = scratchFile("bad.exr");
    const std::vector<vcpt::renderer::ExrLayer> layers = {{.name = "", .pixels = pixels}};
    CHECK_FALSE(vcpt::renderer::writeExr(path, 4, 4, layers).has_value());

    const std::filesystem::path text = scratchFile("not_exr.exr");
    {
        std::ofstream file(text, std::ios::binary);
        file << "not an image";
        REQUIRE(file.good());
    }
    CHECK_FALSE(vcpt::renderer::readExr(text).has_value());
    CHECK_FALSE(vcpt::renderer::readExr(scratchFile("missing.exr")).has_value());
    std::filesystem::remove(text);
}
