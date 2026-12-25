// Shuffled, Owen-scrambled 4D Sobol points for the reference mode's sampling decisions (the design notes, "Sampling"). src/core/Sobol.cpp computes the same bits on the host.

// Direction numbers of Sobol dimensions 1 to 3 (dimension 0 is the radical inverse, plain bit reversal), from the
// Joe-Kuo construction as tabulated in Burley 2020's supplemental sobol.cpp, 32 per dimension: a shuffled index can
// use every bit.
// Source: Joe and Kuo, "Constructing Sobol Sequences with Better Two-Dimensional Projections", SIAM J. Sci. Comput.
// 30(5), 2008.
static const uint kSobolDirections[96] = {
    0x80000000, 0xc0000000, 0xa0000000, 0xf0000000, 0x88000000, 0xcc000000, 0xaa000000, 0xff000000,
    0x80800000, 0xc0c00000, 0xa0a00000, 0xf0f00000, 0x88880000, 0xcccc0000, 0xaaaa0000, 0xffff0000,
    0x80008000, 0xc000c000, 0xa000a000, 0xf000f000, 0x88008800, 0xcc00cc00, 0xaa00aa00, 0xff00ff00,
    0x80808080, 0xc0c0c0c0, 0xa0a0a0a0, 0xf0f0f0f0, 0x88888888, 0xcccccccc, 0xaaaaaaaa, 0xffffffff,
    0x80000000, 0xc0000000, 0x60000000, 0x90000000, 0xe8000000, 0x5c000000, 0x8e000000, 0xc5000000,
    0x68800000, 0x9cc00000, 0xee600000, 0x55900000, 0x80680000, 0xc09c0000, 0x60ee0000, 0x90550000,
    0xe8808000, 0x5cc0c000, 0x8e606000, 0xc5909000, 0x6868e800, 0x9c9c5c00, 0xeeee8e00, 0x5555c500,
    0x8000e880, 0xc0005cc0, 0x60008e60, 0x9000c590, 0xe8006868, 0x5c009c9c, 0x8e00eeee, 0xc5005555,
    0x80000000, 0xc0000000, 0x20000000, 0x50000000, 0xf8000000, 0x74000000, 0xa2000000, 0x93000000,
    0xd8800000, 0x25400000, 0x59e00000, 0xe6d00000, 0x78080000, 0xb40c0000, 0x82020000, 0xc3050000,
    0x208f8000, 0x51474000, 0xfbea2000, 0x75d93000, 0xa0858800, 0x914e5400, 0xdbe79e00, 0x25db6d00,
    0x58800080, 0xe54000c0, 0x79e00020, 0xb6d00050, 0x800800f8, 0xc00c0074, 0x200200a2, 0x50050093,
};

// The bits of the Sobol point `index` in dimension 0 to 3, unscrambled: the XOR of the direction numbers of the
// index's set bits. Fully unrolled, so once the dimension is a constant (sobol4dBits) every table index is too, and
// the table needn't live in per-thread memory.
uint sobol(uint index, uint dimension) {
    if (dimension == 0) {
        return reversebits(index);
    }
    uint x = 0;
    const uint base = (dimension - 1) * 32;
    [ForceUnroll]
    for (uint bit = 0; bit < 32; ++bit) {
        x ^= ((index >> bit) & 1u) != 0 ? kSobolDirections[base + bit] : 0u;
    }
    return x;
}

// A nested uniform scramble of v in base 2 (Owen scrambling of v read as a binary fraction).
// Source: Burley, "Practical Hash-based Owen Scrambling", JCGT 9(4), 2020, listing 2; pbrt-v4, FastOwenScrambler
// (the hash constants by Vegdahl, "Building a Better LK Hash", 2021).
uint owenScramble(uint v, uint seed) {
    v = reversebits(v);
    v ^= v * 0x3d20adeau;
    v += seed;
    v *= (seed >> 16) | 1u;
    v ^= v * 0x05526c56u;
    v ^= v * 0x53a22864u;
    return reversebits(v);
}

// Burley's hash_combine, for per-dimension seeds.
uint hashCombine(uint seed, uint value) {
    return seed ^ (value + (seed << 6) + (seed >> 2));
}

// The 4D point `index` of the shuffled scrambled Sobol sequence for `seed`, as 32-bit fractions.
// Source: Burley 2020, listing 3.
uint4 sobol4dBits(uint index, uint seed) {
    const uint shuffled = owenScramble(index, seed);
    return uint4(owenScramble(sobol(shuffled, 0), hashCombine(seed, 0)),
                 owenScramble(sobol(shuffled, 1), hashCombine(seed, 1)),
                 owenScramble(sobol(shuffled, 2), hashCombine(seed, 2)),
                 owenScramble(sobol(shuffled, 3), hashCombine(seed, 3)));
}

// The same point in [0, 1): the largest float below 1 caps each dimension.
float4 sobol4d(uint index, uint seed) {
    const float oneMinusEpsilon = asfloat(0x3f7fffffu);
    return min(float4(sobol4dBits(index, seed)) * (1.0 / 4294967296.0), oneMinusEpsilon);
}
