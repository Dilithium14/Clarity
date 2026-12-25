#include "core/Packing.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <vector>

using namespace vcpt;

namespace {

// Directions spread evenly over the sphere (a Fibonacci lattice), plus the axes and diagonals, where the octahedral
// map folds and its components hit the ends of their range.
std::vector<float3> testDirections() {
    std::vector<float3> directions;
    constexpr int kCount = 20000;
    const double golden = std::numbers::pi * (3.0 - std::sqrt(5.0));
    for (int i = 0; i < kCount; ++i) {
        const double z = 1.0 - ((2.0 * i + 1.0) / kCount);
        const double radius = std::sqrt(1.0 - (z * z));
        const double phi = golden * i;
        directions.push_back(normalize(float3{static_cast<float>(radius * std::cos(phi)),
                                              static_cast<float>(radius * std::sin(phi)), static_cast<float>(z)}));
    }
    for (const float x : {-1.0F, 0.0F, 1.0F}) {
        for (const float y : {-1.0F, 0.0F, 1.0F}) {
            for (const float z : {-1.0F, 0.0F, 1.0F}) {
                if (x != 0.0F || y != 0.0F || z != 0.0F) {
                    directions.push_back(normalize(float3{x, y, z}));
                }
            }
        }
    }
    return directions;
}

double angleBetween(const float3& a, const float3& b) {
    // atan2 of the cross and dot products stays accurate for tiny angles, where acos(dot) doesn't.
    const float3 c = cross(a, b);
    return std::atan2(static_cast<double>(length(c)), static_cast<double>(dot(a, b)));
}

// The worst-case angular error of the precise octahedral encoder with grid steps hx and hy.
// The four codes around a point include one within half a cell diagonal of it, sqrt(hx^2 + hy^2) / 2 in the
// square. The decode map stretches distances by at most 3: a step dp on the octahedron |v|_1 = 1 has length at most
// sqrt(3) |dp|, and normalizing divides by |v|_2 >= 1 / sqrt(3). The precise encoder keeps the best of the four, so
// its error is at most 3 sqrt(hx^2 + hy^2) / 2 radians. 1e-6 covers float rounding in the decode.
double octahedralErrorBound(double hx, double hy) {
    return (1.5 * std::sqrt((hx * hx) + (hy * hy))) + 1e-6;
}

} // namespace

TEST_CASE("octahedral mapping round-trips without quantization") {
    for (const float3& direction : testDirections()) {
        const float2 square = octahedralEncode(direction);
        CHECK(std::abs(square.x) <= 1.0F);
        CHECK(std::abs(square.y) <= 1.0F);
        CHECK(angleBetween(octahedralDecode(square), direction) < 1e-6);
    }
    // Every point of the square decodes to a unit vector, folds included.
    for (const float x : {-1.0F, -0.5F, 0.0F, 0.75F, 1.0F}) {
        for (const float y : {-1.0F, -0.25F, 0.0F, 0.5F, 1.0F}) {
            CHECK(length(octahedralDecode({x, y})) == doctest::Approx(1.0F).epsilon(1e-6));
        }
    }
}

TEST_CASE("packed normals stay within the octahedral error bound") {
    const double bound = octahedralErrorBound(1.0 / 32767.0, 1.0 / 32767.0);
    double worst = 0.0;
    for (const float3& direction : testDirections()) {
        worst = std::max(worst, angleBetween(unpackNormal(packNormal(direction)), direction));
    }
    INFO("worst error ", worst, " rad, bound ", bound, " rad");
    CHECK(worst <= bound);
    CHECK(worst > 0.0); // the test would be vacuous if nothing were quantized

    // The axes are exact: their codes are the ends of the range.
    CHECK(unpackNormal(packNormal({0.0F, 0.0F, 1.0F})) == float3{0.0F, 0.0F, 1.0F});
    CHECK(unpackNormal(packNormal({1.0F, 0.0F, 0.0F})) == float3{1.0F, 0.0F, 0.0F});
    CHECK(unpackNormal(packNormal({0.0F, -1.0F, 0.0F})) == float3{0.0F, -1.0F, 0.0F});
}

TEST_CASE("packed tangents keep their direction within bounds and their bitangent sign exactly") {
    const double bound = octahedralErrorBound(1.0 / 32767.0, 1.0 / 16383.0);
    double worst = 0.0;
    for (const float3& direction : testDirections()) {
        for (const float sign : {1.0F, -1.0F}) {
            const Tangent decoded = unpackTangent(packTangent({.direction = direction, .bitangentSign = sign}));
            worst = std::max(worst, angleBetween(decoded.direction, direction));
            CHECK(decoded.bitangentSign == sign);
        }
    }
    INFO("worst error ", worst, " rad, bound ", bound, " rad");
    CHECK(worst <= bound);

    // The layout: x in bits 0-15, y in 15 bits from bit 16, the sign in bit 31. The -z pole folds to the corner
    // (1, 1) of the square, so both components are at their maximum, and a negative sign sets the top bit.
    CHECK(packTangent({.direction = {0.0F, 0.0F, -1.0F}, .bitangentSign = 1.0F}) == 0x3FFF7FFFU);
    CHECK(packTangent({.direction = {0.0F, 0.0F, -1.0F}, .bitangentSign = -1.0F}) == 0xBFFF7FFFU);
    // Negative y: -16383 in 15 bits is 0x4001, which must sign-extend on the way back.
    CHECK(packTangent({.direction = {0.0F, -1.0F, 0.0F}, .bitangentSign = 1.0F}) == 0x40010000U);
    CHECK(unpackTangent(0x40010000U).direction == float3{0.0F, -1.0F, 0.0F});
}

TEST_CASE("the perpendicular unit vector is unit length and perpendicular, poles included") {
    std::vector<float3> normals = testDirections();
    normals.push_back(float3{0.0F, 0.0F, -1.0F});
    normals.push_back(float3{0.0F, 0.0F, 1.0F});
    for (const float3& normal : normals) {
        const float3 tangent = perpendicularUnit(normal);
        CHECK(length(tangent) == doctest::Approx(1.0F).epsilon(1e-5));
        CHECK(std::abs(dot(tangent, normal)) < 1e-5F);
    }
}

TEST_CASE("halves round to nearest even, saturate to infinity, and keep subnormals") {
    CHECK(floatToHalf(0.0F) == 0x0000U);
    CHECK(floatToHalf(-0.0F) == 0x8000U);
    CHECK(floatToHalf(1.0F) == 0x3C00U);
    CHECK(floatToHalf(-2.0F) == 0xC000U);
    CHECK(floatToHalf(65504.0F) == 0x7BFFU);
    CHECK(floatToHalf(1e6F) == 0x7C00U);
    CHECK(floatToHalf(std::numeric_limits<float>::quiet_NaN()) == 0x7E00U);
    // 1 + 2^-11 is halfway between 1 and the next half: it rounds to the even one, 1; 1 + 3 * 2^-11 rounds up.
    CHECK(floatToHalf(1.0F + 0.00048828125F) == 0x3C00U);
    CHECK(floatToHalf(1.0F + 0.00146484375F) == 0x3C02U);
    // The smallest subnormal, 2^-24.
    CHECK(floatToHalf(5.9604645e-8F) == 0x0001U);
    CHECK(halfToFloat(0x0001U) == 5.9604645e-8F);
    for (const float value : {0.1F, -3.75F, 1234.5F, 6.1e-5F, 2e-6F}) {
        const float back = halfToFloat(floatToHalf(value));
        CHECK(std::abs(back - value) <= std::abs(value) * 0.001F + 6e-8F);
    }
}
