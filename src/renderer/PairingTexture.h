#pragma once

// Pairing textures for paired spatial reuse (the design notes): each texel holds the offset from its pixel
// to that pixel's partner, and the partner's texel holds the way back, so where A reuses from B, B reuses from A and
// the two reuses share their shifts.

#include <array>
#include <cstdint>
#include <vector>

namespace vcpt::renderer {

// The neighbor slots' textures: one size each (the paper's), so their repeats don't line up; and the offsets'
// standard deviation per axis, matching a 30-pixel disk's mean distance (σ = √(8 / (9π)) · 30).
inline constexpr uint32_t kPairingSlots = 3;
inline constexpr std::array<uint32_t, kPairingSlots> kPairingSizes = {254, 230, 210};
inline constexpr float kPairingSigma = 16.0F;

struct PairingTexture {
    uint32_t size = 0;
    // Row by row: the offset to the partner as two int8 (x in the low byte, y in the high), wrapped into ±size / 2 so
    // the texture tiles.
    std::vector<uint16_t> offsets;
};

// A pairing texture `size` texels square (even, at most 254) whose offsets spread with standard deviation `sigma`
// (at least 0.8) per axis, from a fixed `seed`.
PairingTexture makePairingTexture(uint32_t size, float sigma, uint64_t seed);

// The offset a texel holds, unpacked.
inline int32_t pairingOffsetX(uint16_t packed) {
    return static_cast<int8_t>(packed & 0xFFU);
}
inline int32_t pairingOffsetY(uint16_t packed) {
    return static_cast<int8_t>(packed >> 8U);
}

} // namespace vcpt::renderer
