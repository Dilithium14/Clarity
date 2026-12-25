#include "core/Sobol.h"

#include <algorithm>
#include <array>
#include <cstdint>

namespace vcpt {

namespace {

// Direction numbers of Sobol dimensions 1 to 3 (dimension 0 is the radical inverse, plain bit reversal), from the
// Joe-Kuo construction as tabulated in Burley 2020's supplemental sobol.cpp. shaders/core/Sobol.slang holds the same
// table; the GPU test checks they agree bit for bit.
// Source: Joe and Kuo, "Constructing Sobol Sequences with Better Two-Dimensional Projections", SIAM J. Sci. Comput.
// 30(5), 2008.
constexpr std::array<std::array<uint32_t, 32>, 3> kDirections = {{
    {0x80000000, 0xc0000000, 0xa0000000, 0xf0000000, 0x88000000, 0xcc000000, 0xaa000000, 0xff000000,
     0x80800000, 0xc0c00000, 0xa0a00000, 0xf0f00000, 0x88880000, 0xcccc0000, 0xaaaa0000, 0xffff0000,
     0x80008000, 0xc000c000, 0xa000a000, 0xf000f000, 0x88008800, 0xcc00cc00, 0xaa00aa00, 0xff00ff00,
     0x80808080, 0xc0c0c0c0, 0xa0a0a0a0, 0xf0f0f0f0, 0x88888888, 0xcccccccc, 0xaaaaaaaa, 0xffffffff},
    {0x80000000, 0xc0000000, 0x60000000, 0x90000000, 0xe8000000, 0x5c000000, 0x8e000000, 0xc5000000,
     0x68800000, 0x9cc00000, 0xee600000, 0x55900000, 0x80680000, 0xc09c0000, 0x60ee0000, 0x90550000,
     0xe8808000, 0x5cc0c000, 0x8e606000, 0xc5909000, 0x6868e800, 0x9c9c5c00, 0xeeee8e00, 0x5555c500,
     0x8000e880, 0xc0005cc0, 0x60008e60, 0x9000c590, 0xe8006868, 0x5c009c9c, 0x8e00eeee, 0xc5005555},
    {0x80000000, 0xc0000000, 0x20000000, 0x50000000, 0xf8000000, 0x74000000, 0xa2000000, 0x93000000,
     0xd8800000, 0x25400000, 0x59e00000, 0xe6d00000, 0x78080000, 0xb40c0000, 0x82020000, 0xc3050000,
     0x208f8000, 0x51474000, 0xfbea2000, 0x75d93000, 0xa0858800, 0x914e5400, 0xdbe79e00, 0x25db6d00,
     0x58800080, 0xe54000c0, 0x79e00020, 0xb6d00050, 0x800800f8, 0xc00c0074, 0x200200a2, 0x50050093},
}};

uint32_t reverseBits(uint32_t x) {
    x = ((x & 0xaaaaaaaaU) >> 1U) | ((x & 0x55555555U) << 1U);
    x = ((x & 0xccccccccU) >> 2U) | ((x & 0x33333333U) << 2U);
    x = ((x & 0xf0f0f0f0U) >> 4U) | ((x & 0x0f0f0f0fU) << 4U);
    x = ((x & 0xff00ff00U) >> 8U) | ((x & 0x00ff00ffU) << 8U);
    return (x >> 16U) | (x << 16U);
}

// [0, 1) from 32 bits: the largest float below 1 caps it.
float toUnitFloat(uint32_t bits) {
    constexpr float kOneMinusEpsilon = 0x1.fffffep-1F;
    return std::min(static_cast<float>(bits) * 0x1p-32F, kOneMinusEpsilon);
}

} // namespace

uint32_t sobol(uint32_t index, uint32_t dimension) {
    if (dimension == 0) {
        return reverseBits(index);
    }
    uint32_t x = 0;
    for (uint32_t bit = 0; index != 0; ++bit, index >>= 1U) {
        if ((index & 1U) != 0) {
            x ^= kDirections[dimension - 1][bit];
        }
    }
    return x;
}

uint32_t owenScramble(uint32_t v, uint32_t seed) {
    v = reverseBits(v);
    v ^= v * 0x3d20adeaU;
    v += seed;
    v *= (seed >> 16U) | 1U;
    v ^= v * 0x05526c56U;
    v ^= v * 0x53a22864U;
    return reverseBits(v);
}

uint4 sobol4dBits(uint32_t index, uint32_t seed) {
    const uint32_t shuffled = owenScramble(index, seed);
    return uint4{
        owenScramble(sobol(shuffled, 0), hashCombine(seed, 0)), owenScramble(sobol(shuffled, 1), hashCombine(seed, 1)),
        owenScramble(sobol(shuffled, 2), hashCombine(seed, 2)), owenScramble(sobol(shuffled, 3), hashCombine(seed, 3))};
}

float4 sobol4d(uint32_t index, uint32_t seed) {
    const uint4 bits = sobol4dBits(index, seed);
    return float4{toUnitFloat(bits.x), toUnitFloat(bits.y), toUnitFloat(bits.z), toUnitFloat(bits.w)};
}

} // namespace vcpt
