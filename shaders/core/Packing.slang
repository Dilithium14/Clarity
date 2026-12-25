// Compact encodings, decoded the same way as core/Packing.h encodes them on the host.

// Octahedral mapping from [-1, 1]^2 back to a unit vector.
// Source: Cigolle, Donow, Evangelakos, Mara, McGuire and Meyer, "A Survey of Efficient Representations for
// Independent Unit Vectors", JCGT 3(2), 2014, listing 1.
public float3 octahedralDecode(float2 square) {
    float3 v = float3(square, 1.0 - abs(square.x) - abs(square.y));
    if (v.z < 0.0) {
        const float2 signs = select(v.xy >= 0.0, float2(1.0), float2(-1.0));
        v.xy = (1.0 - abs(v.yx)) * signs;
    }
    return normalize(v);
}

// Vulkan's snorm rule: max(q / scale, -1).
float snorm(int quantized, float scale) {
    return max(float(quantized) / scale, -1.0);
}

// A normal packed as two octahedral snorm16 components (x in bits 0-15, y in 16-31).
public float3 unpackNormal(uint packed) {
    const int x = int(packed << 16) >> 16;
    const int y = int(packed) >> 16;
    return octahedralDecode(float2(snorm(x, 32767.0), snorm(y, 32767.0)));
}

// A tangent packed as octahedral x (16 bits), y (15 bits) and the bitangent sign in bit 31 (set: -1). Returns the
// direction in xyz and the sign in w.
public float4 unpackTangent(uint packed) {
    const int x = int(packed << 16) >> 16;
    const int y = int(packed << 1) >> 17;
    const float sign = (packed & 0x80000000u) != 0 ? -1.0 : 1.0;
    return float4(octahedralDecode(float2(snorm(x, 32767.0), snorm(y, 16383.0))), sign);
}

// Two values in [0, 1] as unorm16, the first in the low half.
public uint packTwoUnorm16(float2 value) {
    const uint2 quantized = uint2(round(saturate(value) * 65535.0));
    return quantized.x | (quantized.y << 16);
}

public float2 unpackTwoUnorm16(uint packed) {
    return float2(packed & 0xFFFFu, packed >> 16) / 65535.0;
}

// Octahedral mapping of a unit vector to [-1, 1]^2 (the inverse of octahedralDecode).
// Source: Cigolle et al. 2014, listing 1.
public float2 octahedralEncode(float3 unit) {
    const float l1 = abs(unit.x) + abs(unit.y) + abs(unit.z);
    float2 square = l1 > 0.0 ? unit.xy / l1 : float2(0.0);
    if (unit.z < 0.0) {
        const float2 signs = select(square >= 0.0, float2(1.0), float2(-1.0));
        square = (1.0 - abs(square.yx)) * signs;
    }
    return square;
}

// The encodings core/Packing.h writes on the host, rounding each component to the nearest code. (The host's cooker
// searches the four nearest codes for the best one; per frame on the GPU, nearest rounding is within about twice its
// error, under 1e-4 radians.)
public uint packNormal(float3 unit) {
    const int2 q = int2(round(clamp(octahedralEncode(unit), -1.0, 1.0) * 32767.0));
    return (uint(q.x) & 0xFFFFu) | ((uint(q.y) & 0xFFFFu) << 16);
}

public uint packTangent(float3 unit, float bitangentSign) {
    const float2 square = clamp(octahedralEncode(unit), -1.0, 1.0);
    const int x = int(round(square.x * 32767.0));
    const int y = int(round(square.y * 16383.0));
    return (uint(x) & 0xFFFFu) | ((uint(y) & 0x7FFFu) << 16) | (bitangentSign < 0.0 ? 0x80000000u : 0u);
}

// Halves through GLSL.std.450's PackHalf2x16 and UnpackHalf2x16, which work on 32-bit types: no Float16 or Int16
// capability (Slang's f32tof16 and f16tof32 lower through a 16-bit float type and need both, which the device doesn't
// enable). One conversion instruction each on the reference GPU, where the integer emulation these replace cost the
// spatial filter about 0.8 ms at 1440p (its guide unpacks four halves a tap) and the reuse passes 0.05 to 0.15 ms
// each (M9 Phase D). The rounding is the implementation's, not always the emulation's nearest-even: on the reference
// GPU the image after 150 frames differs from the emulation's by far less than a reseed does (images within the
// run-to-run floor). Callers keep values within half's range (halfSafe, kFilterHalfMax, the GI reservoir's clamp),
// since past it the result is the implementation's too.
// Two floats as halves, the first in the low 16 bits.
public uint packTwoHalves(float2 value) {
    return spirv_asm { result:$$uint = OpExtInst glsl450 PackHalf2x16 $value };
}

public float2 unpackTwoHalves(uint packed) {
    return spirv_asm { result:$$float2 = OpExtInst glsl450 UnpackHalf2x16 $packed };
}

// A float as half bits, in the low 16.
public uint floatToHalf(float value) {
    return packTwoHalves(float2(value, 0.0));
}

// The float the half bits in the low 16 of `encoded` hold.
public float halfToFloat(uint encoded) {
    return unpackTwoHalves(encoded & 0xFFFFu).x;
}
