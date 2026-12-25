// ReSTIR's reservoir on the host (core/Reservoir; the design notes, step 3): selection in proportion to the
// resampling weights, unbiased estimates through W in Bitterli's 1/M form and with MIS weights, combining reservoirs
// equal in distribution to streaming both candidate sets, the 16-byte packing, and the solid-angle to area conversion.

#include "common/Statistics.h"
#include "core/Reservoir.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <random>
#include <vector>

using namespace vcpt;

namespace {

// A uniform float in [0, 1) from 24 random bits.
float unit(std::mt19937& random) {
    return static_cast<float>(random() >> 8U) * 0x1p-24F;
}

struct Candidate {
    float targetPdf = 0.0F;
    float weight = 0.0F;
};

// Candidates from (p̂, resampling weight) pairs.
std::vector<Candidate> makeCandidates(std::initializer_list<std::array<float, 2>> pairs) {
    std::vector<Candidate> candidates;
    candidates.reserve(pairs.size());
    for (const std::array<float, 2>& pair : pairs) {
        candidates.push_back({.targetPdf = pair[0], .weight = pair[1]});
    }
    return candidates;
}

// Streams `candidates` (emitter i is candidate first + i) into `reservoir`.
void streamAll(Reservoir& reservoir, const std::vector<Candidate>& candidates, uint32_t first, std::mt19937& random) {
    for (uint32_t i = 0; i < candidates.size(); ++i) {
        streamCandidate(reservoir, first + i, {0.0F, 0.0F}, candidates[i].targetPdf, candidates[i].weight,
                        unit(random));
    }
}

// The probability of selecting each candidate: its weight over the sum of the positive finite ones.
std::vector<double> selectionPmf(const std::vector<Candidate>& candidates) {
    double total = 0.0;
    for (const Candidate& c : candidates) {
        total += c.weight > 0.0F && std::isfinite(c.weight) ? c.weight : 0.0;
    }
    std::vector<double> pmf;
    pmf.reserve(candidates.size());
    for (const Candidate& c : candidates) {
        pmf.push_back(c.weight > 0.0F && std::isfinite(c.weight) ? c.weight / total : 0.0);
    }
    return pmf;
}

void checkFrequencies(const std::vector<double>& observed, const std::vector<double>& pmf, double samples,
                      double level) {
    std::vector<double> expected;
    expected.reserve(pmf.size());
    for (const double p : pmf) {
        expected.push_back(p * samples);
    }
    const test::ChiSquareResult result = test::chiSquareTest(observed, expected, level);
    INFO(result.message);
    CHECK_FALSE(result.rejected);
}

struct Estimate {
    double mean = 0.0;
    double standardError = 0.0;
};

Estimate estimate(const std::vector<double>& values) {
    double sum = 0.0;
    double sumSquares = 0.0;
    for (const double v : values) {
        sum += v;
        sumSquares += v * v;
    }
    const auto n = static_cast<double>(values.size());
    const double mean = sum / n;
    return {.mean = mean, .standardError = std::sqrt(std::max(0.0, (sumSquares / n) - (mean * mean)) / (n - 1.0))};
}

// The 1D test integrand and target of the unbiasedness tests: f(x) = x² + 0.1 on [0, 1], whose integral is 13/30, and
// a target that is positive wherever f is but not proportional to it.
float integrand(float x) {
    return (x * x) + 0.1F;
}
float target(float x) {
    return x + 0.05F;
}
constexpr double kIntegral = 13.0 / 30.0;

// The solid angle of the triangle (a, b, c) seen from the origin.
// Source: Van Oosterom and Strackee, "The Solid Angle of a Plane Triangle", IEEE Trans. Biomed. Eng. 30(2), 1983.
double solidAngle(const float3& a, const float3& b, const float3& c) {
    const double la = length(a);
    const double lb = length(b);
    const double lc = length(c);
    const double numerator = std::abs(dot(a, cross(b, c)));
    const double denominator = (la * lb * lc) + (dot(a, b) * lc) + (dot(a, c) * lb) + (dot(b, c) * la);
    return 2.0 * std::atan2(numerator, denominator);
}

} // namespace

TEST_CASE("streaming selects each candidate in proportion to its resampling weight") {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float infinity = std::numeric_limits<float>::infinity();
    // Zero, NaN, infinite and negative weights count toward M and are never selected.
    const std::vector<Candidate> candidates = makeCandidates({{1.0F, 1.0F},
                                                              {1.0F, 2.0F},
                                                              {1.0F, 3.0F},
                                                              {0.0F, 0.0F},
                                                              {1.0F, 4.0F},
                                                              {1.0F, nan},
                                                              {1.0F, 5.0F},
                                                              {1.0F, infinity},
                                                              {1.0F, -1.0F},
                                                              {1.0F, 0.5F},
                                                              {1.0F, 1e-3F}});
    constexpr uint32_t kTrials = 200000;
    std::mt19937 random(7);
    std::vector<double> observed(candidates.size(), 0.0);
    uint32_t invalid = 0;
    uint32_t wrongCounts = 0;
    for (uint32_t t = 0; t < kTrials; ++t) {
        Reservoir reservoir;
        streamAll(reservoir, candidates, 0, random);
        wrongCounts += reservoir.count == candidates.size() ? 0 : 1;
        if (!reservoir.valid) {
            ++invalid;
            continue;
        }
        observed[reservoir.emitter] += 1.0;
    }
    CHECK(invalid == 0);
    CHECK(wrongCounts == 0);
    checkFrequencies(observed, selectionPmf(candidates), kTrials, 1e-3);

    Reservoir empty;
    streamAll(empty, makeCandidates({{1.0F, 0.0F}, {1.0F, nan}}), 0, random);
    CHECK_FALSE(empty.valid);
    CHECK(empty.count == 2);
    CHECK(empty.weightSum == 0.0F);
}

TEST_CASE("f(y) W is an unbiased estimate with 1/M weights") {
    for (const uint32_t candidateCount : {1U, 4U, 32U}) {
        CAPTURE(candidateCount);
        constexpr uint32_t kTrials = 100000;
        std::mt19937 random(11 + candidateCount);
        std::vector<double> values;
        std::vector<float> xs(candidateCount);
        for (uint32_t t = 0; t < kTrials; ++t) {
            Reservoir reservoir;
            for (uint32_t i = 0; i < candidateCount; ++i) {
                xs[i] = unit(random); // source density p = 1
                streamCandidate(reservoir, i, {0.0F, 0.0F}, target(xs[i]), target(xs[i]), unit(random));
            }
            finalizeReservoir(reservoir, static_cast<float>(reservoir.count));
            values.push_back(reservoir.valid ? integrand(xs[reservoir.emitter]) * reservoir.contributionWeight : 0.0);
        }
        const Estimate e = estimate(values);
        CAPTURE(e.mean);
        CAPTURE(e.standardError);
        CHECK(std::abs(e.mean - kIntegral) < 4.5 * e.standardError);
        CHECK(e.standardError < 2e-3);
    }
}

TEST_CASE("f(y) W is an unbiased estimate with MIS weights between two strategies") {
    // Three candidates from p1 = 1 and one from p2 = 2x, each with the balance heuristic over all four candidates'
    // strategies: weight = p̂ / (3 p1 + p2), normalization 1 (generalized RIS: the MIS weights sum to 1). This is the
    // form step 4 uses for light candidates plus the BSDF candidate.
    constexpr uint32_t kTrials = 100000;
    std::mt19937 random(23);
    std::vector<double> values;
    std::array<float, 4> xs{};
    for (uint32_t t = 0; t < kTrials; ++t) {
        Reservoir reservoir;
        for (uint32_t i = 0; i < 4; ++i) {
            xs[i] = i < 3 ? unit(random) : std::sqrt(unit(random));
            const float mixture = 3.0F + (2.0F * xs[i]);
            streamCandidate(reservoir, i, {0.0F, 0.0F}, target(xs[i]), target(xs[i]) / mixture, unit(random));
        }
        finalizeReservoir(reservoir, 1.0F);
        values.push_back(reservoir.valid ? integrand(xs[reservoir.emitter]) * reservoir.contributionWeight : 0.0);
    }
    const Estimate e = estimate(values);
    CAPTURE(e.mean);
    CAPTURE(e.standardError);
    CHECK(std::abs(e.mean - kIntegral) < 4.5 * e.standardError);
}

TEST_CASE("combining two reservoirs equals streaming both candidate sets") {
    const std::vector<Candidate> first =
        makeCandidates({{0.5F, 1.0F}, {2.0F, 0.25F}, {1.0F, 3.0F}, {0.0F, 0.0F}, {4.0F, 2.0F}});
    const std::vector<Candidate> second = makeCandidates({{1.5F, 0.75F}, {3.0F, 6.0F}, {0.25F, 0.5F}, {1.0F, 1.0F}});
    std::vector<Candidate> both = first;
    both.insert(both.end(), second.begin(), second.end());
    double totalWeight = 0.0;
    for (const Candidate& c : both) {
        totalWeight += c.weight;
    }
    const auto secondFirst = static_cast<uint32_t>(first.size());

    constexpr uint32_t kTrials = 200000;
    std::mt19937 random(31);
    std::vector<double> combinedCounts(both.size(), 0.0);
    std::vector<double> streamedCounts(both.size(), 0.0);
    uint32_t weightMismatches = 0;
    uint32_t wrongCounts = 0;
    uint32_t invalid = 0;
    for (uint32_t t = 0; t < kTrials; ++t) {
        Reservoir a;
        streamAll(a, first, 0, random);
        finalizeReservoir(a, static_cast<float>(a.count));
        Reservoir b;
        streamAll(b, second, secondFirst, random);
        finalizeReservoir(b, static_cast<float>(b.count));
        // Through the packed form, as reservoirs cross passes.
        a = unpackReservoir(packReservoir(a));
        b = unpackReservoir(packReservoir(b));
        Reservoir combined;
        combineReservoir(combined, a, a.valid ? both[a.emitter].targetPdf : 0.0F, unit(random));
        combineReservoir(combined, b, b.valid ? both[b.emitter].targetPdf : 0.0F, unit(random));
        finalizeReservoir(combined, static_cast<float>(combined.count));
        wrongCounts += combined.count == both.size() ? 0 : 1;
        if (!combined.valid) {
            ++invalid;
            continue;
        }
        combinedCounts[combined.emitter] += 1.0;
        // W is the one streaming would give the same sample: Σw / (M p̂(y)).
        const double expectedWeight =
            totalWeight / (static_cast<double>(both.size()) * both[combined.emitter].targetPdf);
        weightMismatches += std::abs(combined.contributionWeight - expectedWeight) <= 1e-5 * expectedWeight ? 0 : 1;

        Reservoir streamed;
        streamAll(streamed, both, 0, random);
        finalizeReservoir(streamed, static_cast<float>(streamed.count));
        if (!streamed.valid) {
            ++invalid;
            continue;
        }
        streamedCounts[streamed.emitter] += 1.0;
    }
    CHECK(invalid == 0);
    CHECK(wrongCounts == 0);
    CHECK(weightMismatches == 0);
    const std::vector<double> pmf = selectionPmf(both);
    checkFrequencies(combinedCounts, pmf, kTrials, 1e-3);
    checkFrequencies(streamedCounts, pmf, kTrials, 1e-3);
}

TEST_CASE("a reservoir whose sample was dropped still adds its M when combined") {
    std::mt19937 random(37);
    Reservoir a;
    streamAll(a, makeCandidates({{1.0F, 2.0F}, {2.0F, 1.0F}}), 0, random);
    finalizeReservoir(a, static_cast<float>(a.count));
    Reservoir occluded;
    streamAll(occluded, makeCandidates({{1.0F, 5.0F}, {1.0F, 5.0F}, {1.0F, 5.0F}}), 2, random);
    finalizeReservoir(occluded, static_cast<float>(occluded.count));
    dropSample(occluded);
    CHECK(occluded.count == 3);
    CHECK(occluded.contributionWeight == 0.0F);

    Reservoir combined;
    combineReservoir(combined, a, a.targetPdf, unit(random));
    CHECK_FALSE(combineReservoir(combined, occluded, 1.0F, 0.0F));
    finalizeReservoir(combined, static_cast<float>(combined.count));
    REQUIRE(combined.valid);
    CHECK(combined.emitter == a.emitter);
    CHECK(combined.count == 5);
    // The occluded candidates' weight is gone and their M stays: W = w_sum(a) / (5 p̂(y)).
    CHECK(combined.contributionWeight == doctest::Approx(3.0 / (5.0 * a.targetPdf)).epsilon(1e-6));
}

TEST_CASE("finalizing drops samples whose weight isn't finite and positive") {
    Reservoir empty;
    finalizeReservoir(empty, 1.0F);
    CHECK_FALSE(empty.valid);
    CHECK(empty.contributionWeight == 0.0F);

    Reservoir zeroTarget;
    streamCandidate(zeroTarget, 0, {0.0F, 0.0F}, 0.0F, 1.0F, 0.5F);
    REQUIRE(zeroTarget.valid);
    finalizeReservoir(zeroTarget, 1.0F);
    CHECK_FALSE(zeroTarget.valid);
    CHECK(zeroTarget.count == 1);

    Reservoir zeroNormalization;
    streamCandidate(zeroNormalization, 0, {0.0F, 0.0F}, 1.0F, 1.0F, 0.5F);
    finalizeReservoir(zeroNormalization, 0.0F);
    CHECK_FALSE(zeroNormalization.valid);

    // Weights that overflow the sum: never a NaN or infinite W.
    Reservoir overflow;
    streamCandidate(overflow, 0, {0.0F, 0.0F}, 1.0F, 3e38F, 0.5F);
    streamCandidate(overflow, 1, {0.0F, 0.0F}, 1.0F, 3e38F, 0.5F);
    finalizeReservoir(overflow, static_cast<float>(overflow.count));
    CHECK_FALSE(overflow.valid);
    CHECK(overflow.contributionWeight == 0.0F);
}

TEST_CASE("the packed reservoir keeps the emitter, barycentrics, W, M and age") {
    for (const uint32_t emitter : {0U, 1U, 12345U, kReservoirEmitterMask}) {
        for (const float weight : {1e-30F, 0.375F, 7.25F, 3e38F}) {
            Reservoir reservoir;
            reservoir.valid = true;
            reservoir.emitter = emitter;
            reservoir.barycentrics = quantizeBarycentrics({0.3F, 0.6F});
            reservoir.contributionWeight = weight;
            reservoir.count = 180;
            reservoir.age = 7;
            const uint4 packed = packReservoir(reservoir);
            CHECK((packed.x & kReservoirValidBit) != 0);
            const Reservoir unpacked = unpackReservoir(packed);
            CHECK(unpacked.valid);
            CHECK(unpacked.emitter == emitter);
            CHECK(unpacked.barycentrics == reservoir.barycentrics);
            CHECK(std::bit_cast<uint32_t>(unpacked.contributionWeight) == std::bit_cast<uint32_t>(weight));
            CHECK(unpacked.count == 180);
            CHECK(unpacked.age == 7);
            CHECK(unpacked.targetPdf == 0.0F);
            CHECK(unpacked.weightSum == 0.0F);
        }
    }

    SUBCASE("M and the age saturate at 16 bits") {
        Reservoir reservoir;
        reservoir.valid = true;
        reservoir.count = 70000;
        reservoir.age = 0xFFFFFFFFU;
        const Reservoir unpacked = unpackReservoir(packReservoir(reservoir));
        CHECK(unpacked.count == kReservoirMaxCount);
        CHECK(unpacked.age == kReservoirMaxCount);
    }

    SUBCASE("a reservoir without a sample keeps only M and the age") {
        Reservoir reservoir;
        reservoir.emitter = 99;
        reservoir.barycentrics = {.x = 0.5F, .y = 0.5F};
        reservoir.contributionWeight = 2.0F;
        reservoir.count = 20;
        reservoir.age = 3;
        const uint4 packed = packReservoir(reservoir);
        CHECK(packed == uint4{0U, 0U, 0U, 20U | (3U << 16U)});
        const Reservoir unpacked = unpackReservoir(packed);
        CHECK_FALSE(unpacked.valid);
        CHECK(unpacked.count == 20);
        CHECK(unpacked.age == 3);
        CHECK(unpacked.contributionWeight == 0.0F);
    }
}

TEST_CASE("barycentrics quantize to unorm16 within a code and a half, never past the triangle's edge") {
    constexpr int kSteps = 997;
    constexpr float kCode = 1.0F / 65535.0F;
    float worstError = 0.0F;
    float worstOutside = 0.0F;
    uint32_t notIdempotent = 0;
    uint32_t codesPastEdge = 0;
    for (int i = 0; i <= kSteps; ++i) {
        for (int j = 0; i + j <= kSteps; ++j) {
            const float2 b{.x = static_cast<float>(i) / kSteps, .y = static_cast<float>(j) / kSteps};
            const uint32_t packed = packBarycentrics(b);
            codesPastEdge += (packed & 0xFFFFU) + (packed >> 16U) <= 0xFFFFU ? 0 : 1;
            const float2 q = unpackBarycentrics(packed);
            worstError = std::max({worstError, std::abs(q.x - b.x), std::abs(q.y - b.y)});
            worstOutside = std::max(worstOutside, q.x + q.y - 1.0F);
            notIdempotent += quantizeBarycentrics(q) == q ? 0 : 1;
        }
    }
    CHECK(codesPastEdge == 0);
    CHECK(worstError <= 1.5F * kCode);
    CHECK(worstOutside <= 1e-7F);
    CHECK(notIdempotent == 0);
    // Out-of-range inputs clamp.
    CHECK(unpackBarycentrics(packBarycentrics({-0.5F, 2.0F})) == float2{0.0F, 1.0F});
    CHECK(unpackBarycentrics(packBarycentrics({1.0F, 1.0F})) == float2{1.0F, 0.0F});
}

TEST_CASE("the solid-angle to area conversion") {
    const float3 origin{0.0F, 0.0F, 0.0F};

    SUBCASE("it inverts the area-to-solid-angle conversion of uniform area sampling") {
        // A density of 1 / A in area is d² / (A |cos θ_y|) in solid angle (core.Lights' emitterPdf).
        const float3 point{0.3F, -0.2F, 2.0F};
        const float3 normal{0.0F, 0.6F, -0.8F};
        const float3 toOrigin = origin - point;
        const float distanceSquared = dot(toOrigin, toOrigin);
        const float cosine = std::abs(dot(normal, toOrigin)) / std::sqrt(distanceSquared);
        constexpr float kArea = 0.37F;
        const float solidAnglePdf = distanceSquared / (kArea * cosine);
        CHECK(solidAngleToAreaPdf(solidAnglePdf, origin, point, normal) == doctest::Approx(1.0 / kArea).epsilon(1e-6));
        // |cos θ_y|: the back side converts the same.
        CHECK(solidAngleToAreaPdf(solidAnglePdf, origin, point, -normal) == doctest::Approx(1.0 / kArea).epsilon(1e-6));
    }

    SUBCASE("uniform solid-angle sampling of a triangle integrates to 1 over its area") {
        const float3 p0{-0.4F, 0.1F, 1.0F};
        const float3 p1{0.7F, -0.3F, 1.4F};
        const float3 p2{0.1F, 0.9F, 0.8F};
        const float3 edgeCross = cross(p1 - p0, p2 - p0);
        const float area = 0.5F * length(edgeCross);
        const float3 normal = edgeCross * (1.0F / length(edgeCross));
        const auto solidAnglePdf = static_cast<float>(1.0 / solidAngle(p0, p1, p2));
        // Midpoint rule over a grid of the unit square folded onto the triangle (uniform in area).
        constexpr int kGrid = 1000;
        double sum = 0.0;
        for (int i = 0; i < kGrid; ++i) {
            for (int j = 0; j < kGrid; ++j) {
                float u = (static_cast<float>(i) + 0.5F) / kGrid;
                float v = (static_cast<float>(j) + 0.5F) / kGrid;
                if (u + v > 1.0F) {
                    u = 1.0F - u;
                    v = 1.0F - v;
                }
                const float3 point = p0 + ((p1 - p0) * u) + ((p2 - p0) * v);
                sum += solidAngleToAreaPdf(solidAnglePdf, origin, point, normal);
            }
        }
        CHECK(sum * area / (kGrid * kGrid) == doctest::Approx(1.0).epsilon(1e-3));
    }

    SUBCASE("degenerate inputs give zero") {
        const float3 normal{0.0F, 0.0F, 1.0F};
        CHECK(solidAngleToAreaPdf(1.0F, origin, origin, normal) == 0.0F);
        CHECK(solidAngleToAreaPdf(std::numeric_limits<float>::quiet_NaN(), origin, float3{0.0F, 0.0F, 1.0F}, normal) ==
              0.0F);
        CHECK(solidAngleToAreaPdf(std::numeric_limits<float>::infinity(), origin, float3{0.0F, 0.0F, 1.0F}, normal) ==
              0.0F);
        // Grazing: the light's plane contains the origin.
        CHECK(solidAngleToAreaPdf(1.0F, origin, float3{1.0F, 0.0F, 0.0F}, normal) == 0.0F);
    }
}
