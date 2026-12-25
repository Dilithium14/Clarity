#include "renderer/PairingTexture.h"

#include "core/Assert.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <utility>

namespace vcpt::renderer {

// The pairing texture by repeated 2 x 2 shuffles: consecutive pixels along each row share a link index; each pass
// permutes every tiled 2 x 2 block at random (every other pass offset diagonally by one, wrapping), so each index
// walks about normally with deviation σ / √2 per axis; the two pixels holding an index are partners, about σ apart.
// Source: Lin, Kettunen and Wyman, "ReSTIR PT Enhanced", PACMCGIT 9(1), 2026, section 3.1 (equation 3 for the pass
// count; long links broken by wrapping so the texture tiles).
PairingTexture makePairingTexture(uint32_t size, float sigma, uint64_t seed) {
    VCPT_ASSERT(size >= 2 && size % 2 == 0 && size <= 254); // even, and every offset fits an int8
    VCPT_ASSERT(sigma >= 0.8F);                             // one shuffle pass is the smallest spread
    const double s = sigma;
    const auto passes =
        static_cast<uint32_t>(std::floor((s * s / 2.0) + (1.46 / s) + (1.76 / (s * s)) + (0.656 / (s * s * s)) + 0.5));
    std::vector<uint32_t> links(size_t{size} * size);
    for (size_t i = 0; i < links.size(); ++i) {
        links[i] = static_cast<uint32_t>(i / 2);
    }
    std::mt19937_64 random(seed);
    std::array<uint32_t, 4> order{0, 1, 2, 3};
    for (uint32_t pass = 0; pass < passes; ++pass) {
        const uint32_t shift = pass & 1U;
        for (uint32_t by = 0; by < size; by += 2) {
            for (uint32_t bx = 0; bx < size; bx += 2) {
                std::array<size_t, 4> cells{};
                for (uint32_t c = 0; c < 4; ++c) {
                    const uint32_t x = (bx + shift + (c & 1U)) % size;
                    const uint32_t y = (by + shift + (c >> 1U)) % size;
                    cells[c] = (size_t{y} * size) + x;
                }
                std::ranges::shuffle(order, random);
                const std::array<uint32_t, 4> values{links[cells[0]], links[cells[1]], links[cells[2]],
                                                     links[cells[3]]};
                for (uint32_t c = 0; c < 4; ++c) {
                    links[cells[c]] = values[order[c]];
                }
            }
        }
    }
    // Each index's two pixels, then each pixel's offset to the other, wrapped into ±size / 2.
    constexpr uint32_t kUnseen = UINT32_MAX;
    std::vector<std::pair<uint32_t, uint32_t>> holders(links.size() / 2, {kUnseen, kUnseen});
    for (uint32_t i = 0; i < links.size(); ++i) {
        auto& [first, second] = holders[links[i]];
        (first == kUnseen ? first : second) = i;
    }
    const auto wrap = [size](int32_t delta) {
        const auto half = static_cast<int32_t>(size / 2);
        const auto whole = static_cast<int32_t>(size);
        return delta > half ? delta - whole : delta < -half ? delta + whole : delta;
    };
    PairingTexture texture{.size = size, .offsets = std::vector<uint16_t>(links.size())};
    for (const auto& [a, b] : holders) {
        const int32_t dx = wrap(static_cast<int32_t>(b % size) - static_cast<int32_t>(a % size));
        const int32_t dy = wrap(static_cast<int32_t>(b / size) - static_cast<int32_t>(a / size));
        const auto pack = [](int32_t x, int32_t y) {
            return static_cast<uint16_t>((static_cast<uint32_t>(x) & 0xFFU) |
                                         ((static_cast<uint32_t>(y) & 0xFFU) << 8U));
        };
        texture.offsets[a] = pack(dx, dy);
        texture.offsets[b] = pack(-dx, -dy);
    }
    return texture;
}

} // namespace vcpt::renderer
