// Paired spatial reuse's pairing textures (renderer/PairingTexture, the design notes): every pixel's
// partner's partner is the pixel itself, also where the texture tiles; no pixel is its own partner; the offsets
// spread as the paper's shuffle promises.

#include "renderer/PairingTexture.h"

#include <doctest/doctest.h>

#include <cmath>
#include <cstdint>
#include <format>

using namespace vcpt::renderer;

TEST_CASE("a pairing texture pairs every pixel with one other, both ways, tiled") {
    for (const uint32_t size : kPairingSizes) {
        const PairingTexture texture = makePairingTexture(size, kPairingSigma, size);
        REQUIRE(texture.offsets.size() == size_t{size} * size);
        const auto s = static_cast<int32_t>(size);
        uint32_t broken = 0;
        uint32_t self = 0;
        double squaresX = 0.0;
        double squaresY = 0.0;
        // Pixels across two tiles in x and y, so pairs that wrap are read as the shader reads them.
        for (int32_t y = 0; y < 2 * s; ++y) {
            for (int32_t x = 0; x < 2 * s; ++x) {
                const uint16_t here = texture.offsets[(size_t(y % s) * size) + size_t(x % s)];
                const int32_t px = x + pairingOffsetX(here);
                const int32_t py = y + pairingOffsetY(here);
                self += pairingOffsetX(here) == 0 && pairingOffsetY(here) == 0 ? 1 : 0;
                const auto wrapped = [s](int32_t v) {
                    return ((v % s) + s) % s;
                };
                const uint16_t there = texture.offsets[(size_t(wrapped(py)) * size) + size_t(wrapped(px))];
                broken += px + pairingOffsetX(there) == x && py + pairingOffsetY(there) == y ? 0 : 1;
                squaresX += double(pairingOffsetX(here)) * pairingOffsetX(here);
                squaresY += double(pairingOffsetY(here)) * pairingOffsetY(here);
            }
        }
        const double count = 4.0 * size * size;
        const double sigmaX = std::sqrt(squaresX / count);
        const double sigmaY = std::sqrt(squaresY / count);
        MESSAGE(std::format("{} x {}: deviation {:.2f} in x, {:.2f} in y (target {})", size, size, sigmaX, sigmaY,
                            kPairingSigma));
        CHECK(broken == 0);
        CHECK(self == 0);
        CHECK(std::abs(sigmaX / kPairingSigma - 1.0) < 0.05);
        CHECK(std::abs(sigmaY / kPairingSigma - 1.0) < 0.05);
    }
}
