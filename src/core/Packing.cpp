#include "core/Packing.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>

namespace vcpt {

namespace {

constexpr int32_t kSnorm16Scale = 32767;
constexpr int32_t kSnorm15Scale = 16383;
constexpr uint32_t kTangentSignBit = 0x80000000U;

float signNotZero(float value) {
    return value >= 0.0F ? 1.0F : -1.0F;
}

float snormToFloat(int32_t quantized, int32_t scale) {
    return std::max(static_cast<float>(quantized) / static_cast<float>(scale), -1.0F);
}

struct Quantized {
    int32_t x = 0;
    int32_t y = 0;
};

// Rounding each component to the nearest code isn't the most accurate choice, because the octahedral map distorts
// the square. Of the four codes around the exact position, this keeps the one whose decoded vector lies closest to
// the input.
// Source: Cigolle et al., "A Survey of Efficient Representations for Independent Unit Vectors", JCGT 3(2), 2014,
// listing 6 (the "precise" encoder).
// The listing compares cosines; in float those all round to 1 at 16-bit precision (the errors are about 1e-4 rad,
// so 1 - cos is about 1e-9), and the choice would fall to the first candidate. Distances keep their precision.
Quantized quantizeOctahedral(const float3& unit, int32_t scaleX, int32_t scaleY) {
    const float2 square = octahedralEncode(unit);
    const auto lowX = static_cast<int32_t>(std::floor(square.x * static_cast<float>(scaleX)));
    const auto lowY = static_cast<int32_t>(std::floor(square.y * static_cast<float>(scaleY)));
    Quantized best{.x = std::clamp(lowX, -scaleX, scaleX), .y = std::clamp(lowY, -scaleY, scaleY)};
    float bestDistance = std::numeric_limits<float>::infinity();
    for (int32_t dy = 0; dy <= 1; ++dy) {
        for (int32_t dx = 0; dx <= 1; ++dx) {
            const Quantized candidate{.x = std::clamp(lowX + dx, -scaleX, scaleX),
                                      .y = std::clamp(lowY + dy, -scaleY, scaleY)};
            const float3 offset =
                octahedralDecode({snormToFloat(candidate.x, scaleX), snormToFloat(candidate.y, scaleY)}) - unit;
            const float distance = dot(offset, offset);
            if (distance < bestDistance) {
                bestDistance = distance;
                best = candidate;
            }
        }
    }
    return best;
}

} // namespace

float2 octahedralEncode(const float3& unit) {
    const float l1 = std::abs(unit.x) + std::abs(unit.y) + std::abs(unit.z);
    if (!(l1 > 0.0F) || !std::isfinite(l1)) {
        return {0.0F, 0.0F};
    }
    float2 square{unit.x / l1, unit.y / l1};
    if (unit.z < 0.0F) {
        // Fold the lower hemisphere over the diagonals.
        square = float2{(1.0F - std::abs(square.y)) * signNotZero(square.x),
                        (1.0F - std::abs(square.x)) * signNotZero(square.y)};
    }
    return square;
}

float3 octahedralDecode(const float2& square) {
    float3 v{square.x, square.y, 1.0F - std::abs(square.x) - std::abs(square.y)};
    if (v.z < 0.0F) {
        const float x = (1.0F - std::abs(v.y)) * signNotZero(v.x);
        const float y = (1.0F - std::abs(v.x)) * signNotZero(v.y);
        v.x = x;
        v.y = y;
    }
    return normalize(v);
}

uint32_t packNormal(const float3& unit) {
    const Quantized q = quantizeOctahedral(unit, kSnorm16Scale, kSnorm16Scale);
    return (static_cast<uint32_t>(q.x) & 0xFFFFU) | ((static_cast<uint32_t>(q.y) & 0xFFFFU) << 16U);
}

float3 unpackNormal(uint32_t packed) {
    const auto x = static_cast<int16_t>(packed & 0xFFFFU);
    const auto y = static_cast<int16_t>(packed >> 16U);
    return octahedralDecode({snormToFloat(x, kSnorm16Scale), snormToFloat(y, kSnorm16Scale)});
}

uint32_t packTangent(const Tangent& tangent) {
    const Quantized q = quantizeOctahedral(tangent.direction, kSnorm16Scale, kSnorm15Scale);
    const uint32_t sign = tangent.bitangentSign < 0.0F ? kTangentSignBit : 0U;
    return (static_cast<uint32_t>(q.x) & 0xFFFFU) | ((static_cast<uint32_t>(q.y) & 0x7FFFU) << 16U) | sign;
}

Tangent unpackTangent(uint32_t packed) {
    const auto x = static_cast<int16_t>(packed & 0xFFFFU);
    // Bits 16-30 hold a 15-bit two's complement value: shift it to the top, then sign-extend back down.
    const int32_t y = static_cast<int32_t>(packed << 1U) >> 17;
    return Tangent{
        .direction = octahedralDecode({snormToFloat(x, kSnorm16Scale), snormToFloat(y, kSnorm15Scale)}),
        .bitangentSign = (packed & kTangentSignBit) != 0 ? -1.0F : 1.0F,
    };
}

float3 perpendicularUnit(const float3& normal) {
    const float sign = std::copysign(1.0F, normal.z);
    const float a = -1.0F / (sign + normal.z);
    const float b = normal.x * normal.y * a;
    return float3{1.0F + sign * normal.x * normal.x * a, sign * b, -sign * normal.x};
}

uint16_t floatToHalf(float value) {
    constexpr uint32_t kInfinity = 255U << 23U;
    constexpr uint32_t kHalfOverflow = (127U + 16U) << 23U;   // 2^16: rounds past the largest half
    constexpr uint32_t kSmallestNormal = (127U - 14U) << 23U; // 2^-14
    constexpr uint32_t kDenormalMagic = ((127U - 15U) + (23U - 10U) + 1U) << 23U;
    auto bits = std::bit_cast<uint32_t>(value);
    const uint32_t sign = bits & 0x80000000U;
    bits ^= sign;
    uint32_t half = 0;
    if (bits >= kHalfOverflow) {
        half = bits > kInfinity ? 0x7E00U : 0x7C00U; // NaN stays NaN; the rest is infinity
    } else if (bits < kSmallestNormal) {
        // Subnormal or zero: adding the magic number lets the FPU's own rounding shift the mantissa into place.
        const auto shifted = std::bit_cast<float>(bits) + std::bit_cast<float>(kDenormalMagic);
        half = std::bit_cast<uint32_t>(shifted) - kDenormalMagic;
    } else {
        const uint32_t odd = (bits >> 13U) & 1U;
        bits -= (127U - 15U) << 23U; // rebias the exponent
        bits += 0xFFFU + odd;        // round to nearest even
        half = bits >> 13U;
    }
    return static_cast<uint16_t>(half | (sign >> 16U));
}

float halfToFloat(uint16_t bits) {
    const float sign = (bits & 0x8000U) != 0 ? -1.0F : 1.0F;
    const auto exponent = static_cast<int>((bits >> 10U) & 0x1FU);
    const auto mantissa = static_cast<float>(bits & 0x3FFU);
    if (exponent == 0) {
        return sign * std::ldexp(mantissa, -24);
    }
    if (exponent == 31) {
        return mantissa == 0.0F ? sign * std::numeric_limits<float>::infinity()
                                : std::numeric_limits<float>::quiet_NaN();
    }
    return sign * std::ldexp(mantissa + 1024.0F, exponent - 25);
}

} // namespace vcpt
