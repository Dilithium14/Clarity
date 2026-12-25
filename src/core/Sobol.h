#pragma once

// Shuffled, Owen-scrambled 4D Sobol points (the design notes, "Sampling"), on the host. The
// shaders' core.Sobol computes the same bits; tests compare the two, and host code can draw the same points.

#include "core/Math.h"

#include <cstdint>

namespace vcpt {

// The bits of the Sobol sequence's point `index` in dimension `dimension` (0 to 3), unscrambled.
uint32_t sobol(uint32_t index, uint32_t dimension);

// A nested uniform scramble of v in base 2 (Owen scrambling of v read as a binary fraction), with pbrt-v4's improved
// hash.
// Source: Burley, "Practical Hash-based Owen Scrambling", JCGT 9(4), 2020, listing 2; pbrt-v4, FastOwenScrambler
// (the hash constants by Vegdahl, "Building a Better LK Hash", 2021).
uint32_t owenScramble(uint32_t v, uint32_t seed);

// Burley's hash_combine, for per-dimension seeds.
constexpr uint32_t hashCombine(uint32_t seed, uint32_t value) {
    return seed ^ (value + (seed << 6U) + (seed >> 2U));
}

// The 4D point `index` of the shuffled scrambled Sobol sequence for `seed`: the index is shuffled by a nested uniform
// scramble, the point's four dimensions are each scrambled with their own seed, and the result maps to [0, 1).
// Source: Burley 2020, listing 3.
float4 sobol4d(uint32_t index, uint32_t seed);

// The raw 32-bit dimensions behind sobol4d, for exact comparisons.
uint4 sobol4dBits(uint32_t index, uint32_t seed);

} // namespace vcpt
