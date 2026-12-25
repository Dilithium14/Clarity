// Owen-scrambled Sobol (core/Sobol): the stratification a scrambled Sobol sequence must keep, and independence across
// seeds.

#include "core/Sobol.h"

#include <doctest/doctest.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <vector>

using namespace vcpt;

namespace {

uint32_t dimension(const uint4& bits, uint32_t d) {
    return d == 0 ? bits.x : d == 1 ? bits.y : d == 2 ? bits.z : bits.w;
}

// Whether `points` (32-bit fractions) put exactly one point in each interval [k / n, (k + 1) / n), n = points.size(),
// a power of two.
bool stratified1d(const std::vector<uint32_t>& points) {
    const auto n = static_cast<uint32_t>(points.size());
    const int bits = std::countr_zero(n);
    std::vector<int> counts(n, 0);
    for (const uint32_t p : points) {
        ++counts[bits == 0 ? 0 : p >> (32 - bits)];
    }
    for (const int c : counts) {
        if (c != 1) {
            return false;
        }
    }
    return true;
}

} // namespace

TEST_CASE("unscrambled Sobol: dimension 0 is the radical inverse, and the others start as the direction numbers") {
    CHECK(sobol(0, 0) == 0);
    CHECK(sobol(1, 0) == 0x80000000U);
    CHECK(sobol(2, 0) == 0x40000000U);
    CHECK(sobol(3, 0) == 0xc0000000U);
    for (uint32_t d = 0; d < 4; ++d) {
        CHECK(sobol(0, d) == 0);
        CHECK(sobol(1, d) == 0x80000000U); // every dimension's first direction number is 1/2
    }
}

TEST_CASE("scrambled Sobol: every dimension puts one point in each interval of every power-of-two block") {
    for (const uint32_t seed : {0U, 1U, 0x9e3779b9U, 123456789U}) {
        for (int m = 0; m <= 12; ++m) {
            const uint32_t n = 1U << static_cast<uint32_t>(m);
            for (uint32_t block = 0; block < 3; ++block) {
                for (uint32_t d = 0; d < 4; ++d) {
                    std::vector<uint32_t> points;
                    points.reserve(n);
                    for (uint32_t i = 0; i < n; ++i) {
                        points.push_back(dimension(sobol4dBits((block * n) + i, seed), d));
                    }
                    CAPTURE(seed);
                    CAPTURE(m);
                    CAPTURE(block);
                    CAPTURE(d);
                    CHECK(stratified1d(points));
                }
            }
        }
    }
}

TEST_CASE("scrambled Sobol: dimensions 0 and 1 form a (0, m, 2)-net in every power-of-two block") {
    // Every elementary interval 2^-a by 2^-b with a + b = m holds exactly one of the 2^m points.
    for (const uint32_t seed : {0U, 77U, 0xdeadbeefU}) {
        for (int m = 1; m <= 10; ++m) {
            const uint32_t n = 1U << static_cast<uint32_t>(m);
            std::vector<uint4> points;
            points.reserve(n);
            for (uint32_t i = 0; i < n; ++i) {
                points.push_back(sobol4dBits(n + i, seed)); // the second block, not just the first
            }
            for (int a = 0; a <= m; ++a) {
                const int b = m - a;
                std::vector<int> counts(n, 0);
                for (const uint4& p : points) {
                    const uint32_t x = a == 0 ? 0 : p.x >> (32 - a);
                    const uint32_t y = b == 0 ? 0 : p.y >> (32 - b);
                    ++counts[(x << b) | y];
                }
                bool one = true;
                for (const int c : counts) {
                    one = one && c == 1;
                }
                CAPTURE(seed);
                CAPTURE(m);
                CAPTURE(a);
                CHECK(one);
            }
        }
    }
}

TEST_CASE("scrambled Sobol: points lie in [0, 1), and different seeds give uncorrelated sequences") {
    constexpr uint32_t kCount = 4096;
    double sumA = 0.0;
    double sumB = 0.0;
    double sumAB = 0.0;
    double sumAA = 0.0;
    double sumBB = 0.0;
    uint32_t equal = 0;
    for (uint32_t i = 0; i < kCount; ++i) {
        const float4 a = sobol4d(i, 1);
        const float4 b = sobol4d(i, 2);
        for (const float v : {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w}) {
            CHECK(v >= 0.0F);
            CHECK(v < 1.0F);
        }
        sumA += a.x;
        sumB += b.x;
        sumAB += static_cast<double>(a.x) * b.x;
        sumAA += static_cast<double>(a.x) * a.x;
        sumBB += static_cast<double>(b.x) * b.x;
        equal += a.x == b.x ? 1 : 0;
    }
    const double n = kCount;
    const double correlation =
        (sumAB - (sumA * sumB / n)) / std::sqrt((sumAA - (sumA * sumA / n)) * (sumBB - (sumB * sumB / n)));
    CHECK(std::abs(correlation) < 0.05);
    CHECK(equal < 4);
    // Each dimension's mean is 1/2 to within the stratification: one point per 1/4096 interval.
    CHECK(sumA / n == doctest::Approx(0.5).epsilon(1e-3));
}
