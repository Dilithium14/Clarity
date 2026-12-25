#pragma once

// Compact encodings of unit vectors for vertex data. The cooker encodes with these, and shaders/core/Packing.slang
// decodes the same bit layouts on the GPU.

#include "core/Math.h"

#include <cstdint>

namespace vcpt {

// Octahedral mapping of a unit vector to [-1, 1]^2, and back. Decoding normalizes, so any point of the square maps
// to a unit vector.
// Source: Cigolle, Donow, Evangelakos, Mara, McGuire and Meyer, "A Survey of Efficient Representations for
// Independent Unit Vectors", JCGT 3(2), 2014, section 3.3 and listing 1.
float2 octahedralEncode(const float3& unit);
float3 octahedralDecode(const float2& square);

// A normal as two octahedral snorm16 components: x in bits 0-15, y in bits 16-31. Each component decodes as
// max(q / 32767, -1), Vulkan's snorm rule.
uint32_t packNormal(const float3& unit);
float3 unpackNormal(uint32_t packed);

struct Tangent {
    float3 direction;           // unit length
    float bitangentSign = 1.0F; // bitangent = bitangentSign * cross(normal, direction), as in MikkTSpace and glTF
};

// A tangent as octahedral snorm components: x as 16 bits in bits 0-15, y as 15 bits in bits 16-30, and the
// bitangent sign in bit 31 (set means -1). The 15-bit component decodes as max(q / 16383, -1).
uint32_t packTangent(const Tangent& tangent);
Tangent unpackTangent(uint32_t packed);

// A unit vector perpendicular to `normal`, continuous everywhere except where normal.z = -1 changes sign.
// Source: Duff, Burgess, Christensen, Hery, Kensler, Liani and Villemin, "Building an Orthonormal Basis, Revisited",
// JCGT 6(1), 2017, listing 3.
float3 perpendicularUnit(const float3& normal);

// IEEE 754 binary16 bits, rounded to nearest even; past the largest half, infinity. The GPU decodes them with
// unpackTwoHalves (shaders/core/Packing.slang).
// Source: Giesen, "Half to float done quic", 2013, float_to_half_fast3_rtne (public domain).
uint16_t floatToHalf(float value);
float halfToFloat(uint16_t bits);

} // namespace vcpt
