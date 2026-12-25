// The light BVH on the host (scene/LightBvh; the design notes, step 1): the tree's structure, cone
// unions, exact PMFs against an enumeration of the walk, sampling against the PMF (the plan's selection agreement
// test), normalization, conservative importance, and the depth limit.

#include "common/RandomEmitters.h"
#include "common/Statistics.h"
#include "scene/LightBvh.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <random>
#include <vector>

using namespace vcpt;
using shared::GpuLightNode;
using test::boundsOf;
using test::randomEmitters;
using test::randomPoints;
using test::randomUnit;
using test::ShadingPoint;
using test::TestEmitter;

namespace {

constexpr float kPi = std::numbers::pi_v<float>;

// The angle between unit vectors, accurate near 0 and π, where acos of a float dot product is off by up to 3·10⁻⁴.
double angleBetween(const float3& a, const float3& b) {
    const double d = dot(a, b);
    const float3 other = d < 0.0 ? a + b : b - a;
    const double half = std::min(1.0, static_cast<double>(length(other)) / 2.0);
    return d < 0.0 ? std::numbers::pi - (2.0 * std::asin(half)) : 2.0 * std::asin(half);
}

// The cone's half angle, from its stored cosine.
double coneAngle(float cosTheta) {
    return std::acos(std::clamp(static_cast<double>(cosTheta), -1.0, 1.0));
}

// The probability of reaching each leaf, and of a dead end, by visiting every branch of the walk with the same float
// arithmetic as sampleLightBvh.
void enumerate(const std::vector<GpuLightNode>& nodes, uint32_t index, const ShadingPoint& p, double probability,
               std::vector<double>& leaves, double& deadEnds) {
    const GpuLightNode& node = nodes[index];
    if ((node.flags & VCPT_LIGHT_NODE_LEAF) != 0) {
        if (index == 0 && !(scene::lightNodeImportance(node, p.position, p.normal) > 0.0F)) {
            deadEnds += probability;
        } else {
            leaves[node.index] += probability;
        }
        return;
    }
    const float left = scene::lightNodeImportance(nodes[index + 1], p.position, p.normal);
    const float right = scene::lightNodeImportance(nodes[node.index], p.position, p.normal);
    const float sum = left + right;
    if (!(sum > 0.0F)) {
        deadEnds += probability;
        return;
    }
    if (left > 0.0F) {
        enumerate(nodes, index + 1, p, probability * (left / sum), leaves, deadEnds);
    }
    if (right > 0.0F) {
        enumerate(nodes, node.index, p, probability * (right / sum), leaves, deadEnds);
    }
}

// Whether the triangle sends light to the point: some point on it is in front of an emitting face, within θ_e of its
// normal, and above the receiver's horizon, all by a margin. Checked at the corners and a grid of interior points.
bool reallyContributes(const TestEmitter& e, const ShadingPoint& p) {
    const float3 edgeCross = cross(e.corners[1] - e.corners[0], e.corners[2] - e.corners[0]);
    const float3 normal = edgeCross / length(edgeCross);
    constexpr int kSteps = 8;
    for (int i = 0; i <= kSteps; ++i) {
        for (int j = 0; i + j <= kSteps; ++j) {
            const float b1 = static_cast<float>(i) / kSteps;
            const float b2 = static_cast<float>(j) / kSteps;
            const float3 y = (e.corners[0] * (1.0F - b1 - b2)) + (e.corners[1] * b1) + (e.corners[2] * b2);
            const float3 toPoint = p.position - y;
            const float distance = length(toPoint);
            if (!(distance > 1e-4F)) {
                continue;
            }
            float cosLight = dot(normal, toPoint) / distance;
            if (e.bounds.twoSided) {
                cosLight = std::abs(cosLight);
            }
            const bool emits = cosLight > std::max(e.bounds.cosThetaE, 0.0F) + 1e-3F;
            const bool above = (p.normal == float3{}) || dot(p.normal, -toPoint) / distance > 1e-3F;
            if (emits && above) {
                return true;
            }
        }
    }
    return false;
}

} // namespace

TEST_CASE("the light BVH holds every powered emitter once, inside bounds that contain its children") {
    const std::vector<TestEmitter> emitters = randomEmitters(500, 11);
    const auto bvh = scene::buildLightBvh(boundsOf(emitters));
    REQUIRE(bvh.has_value());
    uint32_t powered = 0;
    for (const TestEmitter& e : emitters) {
        powered += e.bounds.power > 0.0F ? 1 : 0;
    }
    REQUIRE(bvh->nodes.size() == (2 * powered) - 1);
    CHECK(bvh->depth < 64);

    // Each emitter's trail leads to its own leaf; unpowered emitters have no leaf.
    std::vector<int> leafCount(emitters.size(), 0);
    for (const GpuLightNode& node : bvh->nodes) {
        if ((node.flags & VCPT_LIGHT_NODE_LEAF) != 0) {
            ++leafCount[node.index];
        }
    }
    for (size_t e = 0; e < emitters.size(); ++e) {
        CAPTURE(e);
        CHECK(leafCount[e] == (emitters[e].bounds.power > 0.0F ? 1 : 0));
        if (leafCount[e] == 0) {
            continue;
        }
        uint32_t index = 0;
        uint32_t depth = 0;
        while ((bvh->nodes[index].flags & VCPT_LIGHT_NODE_LEAF) == 0) {
            const uint2 trail = bvh->trails[e];
            const uint32_t bit = (depth < 32 ? trail.x >> depth : trail.y >> (depth - 32)) & 1U;
            index = bit != 0 ? bvh->nodes[index].index : index + 1;
            ++depth;
        }
        CHECK(bvh->nodes[index].index == e);
    }

    // Every interior node bounds its children: box, power, cone (by angle, within rounding), θ_e and sidedness.
    for (uint32_t i = 0; i < bvh->nodes.size(); ++i) {
        const GpuLightNode& node = bvh->nodes[i];
        if ((node.flags & VCPT_LIGHT_NODE_LEAF) != 0) {
            continue;
        }
        CAPTURE(i);
        double childPower = 0.0;
        for (const uint32_t c : {i + 1, node.index}) {
            const GpuLightNode& child = bvh->nodes[c];
            CHECK(child.boundsMin.x >= node.boundsMin.x);
            CHECK(child.boundsMin.y >= node.boundsMin.y);
            CHECK(child.boundsMin.z >= node.boundsMin.z);
            CHECK(child.boundsMax.x <= node.boundsMax.x);
            CHECK(child.boundsMax.y <= node.boundsMax.y);
            CHECK(child.boundsMax.z <= node.boundsMax.z);
            CHECK(child.cosThetaE >= node.cosThetaE);
            if ((child.flags & VCPT_LIGHT_NODE_TWO_SIDED) != 0) {
                CHECK((node.flags & VCPT_LIGHT_NODE_TWO_SIDED) != 0);
            }
            const double spread = angleBetween(child.axis, node.axis) + coneAngle(child.cosThetaO);
            CHECK(std::min(spread, std::numbers::pi) <= coneAngle(node.cosThetaO) + 1e-5);
            childPower += child.power;
        }
        CHECK(node.power == doctest::Approx(childPower).epsilon(1e-5));
    }
}

TEST_CASE("a cone union holds both cones") {
    std::mt19937 random(5);
    std::uniform_real_distribution<float> angle(0.0F, kPi);
    for (int k = 0; k < 2000; ++k) {
        const scene::DirectionCone a{.axis = randomUnit(random),
                                     .cosTheta = std::cos(angle(random) * (k % 2 == 0 ? 0.1F : 1.0F))};
        const scene::DirectionCone b{.axis = randomUnit(random),
                                     .cosTheta = std::cos(angle(random) * (k % 3 == 0 ? 0.0F : 0.5F))};
        const scene::DirectionCone both = scene::coneUnion(a, b);
        CAPTURE(k);
        for (const scene::DirectionCone& c : {a, b}) {
            const double reach = angleBetween(c.axis, both.axis) + coneAngle(c.cosTheta);
            CHECK(std::min(reach, std::numbers::pi) <= coneAngle(both.cosTheta) + 1e-5);
        }
        CHECK(length(both.axis) == doctest::Approx(1.0F).epsilon(1e-5));
    }
    // Opposite axes need the whole sphere.
    const scene::DirectionCone up{.axis = {0.0F, 1.0F, 0.0F}, .cosTheta = 0.9F};
    const scene::DirectionCone down{.axis = {0.0F, -1.0F, 0.0F}, .cosTheta = 0.9F};
    CHECK(scene::coneUnion(up, down).cosTheta <= -0.99F);
}

TEST_CASE("the light BVH's PMF is the walk's exact probability, and the PMFs and dead ends sum to 1") {
    const std::vector<TestEmitter> emitters = randomEmitters(400, 21);
    const auto bvh = scene::buildLightBvh(boundsOf(emitters));
    REQUIRE(bvh.has_value());
    for (const ShadingPoint& p : randomPoints(96, 22)) {
        CAPTURE(p.position.x);
        CAPTURE(p.normal.x);
        std::vector<double> leaves(emitters.size(), 0.0);
        double deadEnds = 0.0;
        enumerate(bvh->nodes, 0, p, 1.0, leaves, deadEnds);
        double sum = 0.0;
        for (uint32_t e = 0; e < emitters.size(); ++e) {
            const float pmf = scene::lightBvhPmf(bvh->nodes, bvh->trails, p.position, p.normal, e);
            CAPTURE(e);
            CHECK(pmf == doctest::Approx(leaves[e]).epsilon(1e-4));
            if (emitters[e].bounds.power == 0.0F) {
                CHECK(pmf == 0.0F);
            }
            sum += pmf;
        }
        CHECK(sum + deadEnds == doctest::Approx(1.0).epsilon(1e-5));
        CHECK(scene::lightBvhPmf(bvh->nodes, bvh->trails, p.position, p.normal, 100000) == 0.0F);
    }
}

TEST_CASE("the light BVH samples each emitter with its PMF (selection agreement)") {
    const std::vector<TestEmitter> emitters = randomEmitters(300, 31);
    const auto bvh = scene::buildLightBvh(boundsOf(emitters));
    REQUIRE(bvh.has_value());
    const std::vector<ShadingPoint> points = randomPoints(16, 32);
    const double level = test::sidakLevel(0.01, static_cast<uint32_t>(points.size()));
    constexpr uint32_t kSamples = 50000;
    std::mt19937 random(33);
    std::uniform_real_distribution<float> unit(0.0F, 1.0F);
    for (const ShadingPoint& p : points) {
        CAPTURE(p.position.x);
        CAPTURE(p.normal.x);
        // One cell per emitter, plus one for "nothing sampled".
        std::vector<double> observed(emitters.size() + 1, 0.0);
        std::vector<double> expected(emitters.size() + 1, 0.0);
        double total = 0.0;
        for (uint32_t e = 0; e < emitters.size(); ++e) {
            expected[e] = scene::lightBvhPmf(bvh->nodes, bvh->trails, p.position, p.normal, e);
            total += expected[e];
        }
        expected.back() = std::max(0.0, 1.0 - total);
        for (double& x : expected) {
            x *= kSamples;
        }
        uint32_t pmfMismatches = 0;
        for (uint32_t k = 0; k < kSamples; ++k) {
            const auto choice =
                scene::sampleLightBvh(bvh->nodes, p.position, p.normal, std::min(unit(random), 0x1.fffffep-1F));
            if (!choice) {
                observed.back() += 1.0;
                continue;
            }
            observed[choice->emitter] += 1.0;
            // The sampler's own probability is the PMF query's, to rounding (checked on every 8th, for time).
            if (k % 8 == 0) {
                const float pmf = scene::lightBvhPmf(bvh->nodes, bvh->trails, p.position, p.normal, choice->emitter);
                if (!(std::abs(choice->pmf - pmf) <= 1e-5F * pmf)) {
                    ++pmfMismatches;
                }
            }
        }
        CHECK(pmfMismatches == 0);
        const auto possible = std::ranges::count_if(expected, [](double x) { return x > 0.0; });
        if (possible < 2) {
            // One possible outcome (one reachable emitter, or none): every sample must be it.
            CHECK(observed == expected);
            continue;
        }
        const test::ChiSquareResult result = test::chiSquareTest(observed, expected, level);
        INFO(result.message);
        CHECK_FALSE(result.rejected);
    }
}

TEST_CASE("an emitter that can light a point always has a positive PMF there") {
    const std::vector<TestEmitter> emitters = randomEmitters(400, 41);
    const auto bvh = scene::buildLightBvh(boundsOf(emitters));
    REQUIRE(bvh.has_value());
    uint32_t contributing = 0;
    for (const ShadingPoint& p : randomPoints(64, 42)) {
        for (uint32_t e = 0; e < emitters.size(); ++e) {
            if (emitters[e].bounds.power == 0.0F || !reallyContributes(emitters[e], p)) {
                continue;
            }
            ++contributing;
            CAPTURE(e);
            CAPTURE(p.position.x);
            CHECK(scene::lightBvhPmf(bvh->nodes, bvh->trails, p.position, p.normal, e) > 0.0F);
        }
    }
    CHECK(contributing > 1000); // the test saw plenty of cases
}

TEST_CASE("a distant small emitter's importance is its point-light irradiance") {
    // 0.01 m² facing +z at the origin, seen from 100 m at 30 degrees off its normal, by a receiver facing it head on.
    const std::array<float3, 3> corners = {float3{-0.1F, -0.05F, 0.0F}, float3{0.1F, -0.05F, 0.0F},
                                           float3{0.0F, 0.05F, 0.0F}};
    const auto bvh = scene::buildLightBvh(std::vector{scene::triangleLightBounds(corners, 2.0F, false)});
    REQUIRE(bvh.has_value());
    REQUIRE(bvh->nodes.size() == 1);
    const float theta = 30.0F * kPi / 180.0F;
    const float3 point{0.0F, 100.0F * std::sin(theta), 100.0F * std::cos(theta)};
    const float3 facing = -(point / length(point));
    const float expected = 2.0F * std::cos(theta) / (100.0F * 100.0F);
    CHECK(scene::lightNodeImportance(bvh->nodes[0], point, facing) == doctest::Approx(expected).epsilon(1e-3));
    // Behind it (one-sided), or with the receiver facing away, it scores nothing, and the PMF agrees.
    const float3 behind{0.0F, 0.0F, -100.0F};
    CHECK(scene::lightNodeImportance(bvh->nodes[0], behind, float3{}) == 0.0F);
    CHECK(scene::lightNodeImportance(bvh->nodes[0], point, -facing) == 0.0F);
    CHECK_FALSE(scene::sampleLightBvh(bvh->nodes, behind, float3{}, 0.5F).has_value());
    CHECK(scene::lightBvhPmf(bvh->nodes, bvh->trails, behind, float3{}, 0) == 0.0F);
    CHECK(scene::lightBvhPmf(bvh->nodes, bvh->trails, point, facing, 0) == 1.0F);
}

TEST_CASE("the light BVH stays within its trails' depth past the SAH depth limit") {
    const std::vector<TestEmitter> emitters = randomEmitters(4096, 51);
    const auto bvh = scene::buildLightBvh(boundsOf(emitters), {.sahDepthLimit = 2});
    REQUIRE(bvh.has_value());
    CHECK(bvh->depth <= 2 + 12); // median splits from depth 2 on: at most ⌈log₂ 4096⌉ more levels
    for (const ShadingPoint& p : randomPoints(8, 52)) {
        std::vector<double> leaves(emitters.size(), 0.0);
        double deadEnds = 0.0;
        enumerate(bvh->nodes, 0, p, 1.0, leaves, deadEnds);
        for (uint32_t e = 0; e < emitters.size(); e += 7) {
            CHECK(scene::lightBvhPmf(bvh->nodes, bvh->trails, p.position, p.normal, e) ==
                  doctest::Approx(leaves[e]).epsilon(1e-4));
        }
    }
}

TEST_CASE("the light BVH handles no power and rejects bounds it can't use") {
    const std::array<float3, 3> corners = {float3{0.0F, 0.0F, 0.0F}, float3{1.0F, 0.0F, 0.0F},
                                           float3{0.0F, 1.0F, 0.0F}};
    const auto empty = scene::buildLightBvh(std::vector{scene::triangleLightBounds(corners, 0.0F, false)});
    REQUIRE(empty.has_value());
    CHECK(empty->nodes.empty());
    CHECK_FALSE(scene::sampleLightBvh(empty->nodes, float3{0.0F, 0.0F, 1.0F}, float3{}, 0.5F).has_value());
    CHECK(scene::lightBvhPmf(empty->nodes, empty->trails, float3{0.0F, 0.0F, 1.0F}, float3{}, 0) == 0.0F);
    CHECK(scene::buildLightBvh(std::vector<scene::LightBounds>{})->nodes.empty());

    CHECK_FALSE(scene::buildLightBvh(std::vector{scene::triangleLightBounds(corners, -1.0F, false)}).has_value());
    CHECK_FALSE(scene::buildLightBvh(
                    std::vector{scene::triangleLightBounds(corners, std::numeric_limits<float>::quiet_NaN(), false)})
                    .has_value());
    std::array<float3, 3> bad = corners;
    bad[1].x = std::numeric_limits<float>::infinity();
    CHECK_FALSE(scene::buildLightBvh(std::vector{scene::triangleLightBounds(bad, 1.0F, false)}).has_value());
}

// A light group change refits φ (plan: Light groups, "On a change, refit the light BVH with the new powers"): the tree
// keeps its shape, so emitter IDs and trails stay valid, every node's φ becomes the sum of its leaves', an emitter at
// power 0 is never picked and has PMF 0, and the walk's probabilities stay exact. Scaling every power alike changes
// no probability.
TEST_CASE("refitting the light BVH's powers keeps its shape and never picks a dark emitter") {
    const std::vector<TestEmitter> emitters = randomEmitters(400, 31);
    const auto built = scene::buildLightBvh(boundsOf(emitters));
    REQUIRE(built.has_value());
    // Three groups: off, three times brighter, unchanged.
    std::vector<float> powers(emitters.size());
    std::vector<uint32_t> group(emitters.size());
    for (size_t e = 0; e < emitters.size(); ++e) {
        group[e] = static_cast<uint32_t>((e * 7) % 3);
        powers[e] = emitters[e].bounds.power * std::array{0.0F, 3.0F, 1.0F}[group[e]];
    }
    scene::LightBvh refit = *built;
    REQUIRE(scene::refitLightBvhPowers(refit, powers).has_value());
    REQUIRE(refit.nodes.size() == built->nodes.size());
    CHECK(refit.trails == built->trails);

    // The same shape, and each node's φ the sum over its leaves.
    std::vector<double> below(refit.nodes.size(), 0.0);
    for (size_t i = refit.nodes.size(); i-- > 0;) {
        const GpuLightNode& node = refit.nodes[i];
        const GpuLightNode& original = built->nodes[i];
        CHECK(node.boundsMin == original.boundsMin);
        CHECK(node.boundsMax == original.boundsMax);
        CHECK(node.axis == original.axis);
        CHECK(node.cosThetaO == original.cosThetaO);
        CHECK(node.cosThetaE == original.cosThetaE);
        CHECK(node.index == original.index);
        CHECK(node.flags == original.flags);
        below[i] =
            (node.flags & VCPT_LIGHT_NODE_LEAF) != 0 ? double{powers[node.index]} : below[i + 1] + below[node.index];
        CHECK(node.power == doctest::Approx(below[i]).epsilon(1e-5));
    }

    std::mt19937 random(32);
    std::uniform_real_distribution<float> uniform(0.0F, 1.0F);
    for (const ShadingPoint& p : randomPoints(64, 33)) {
        CAPTURE(p.position.x);
        std::vector<double> leaves(emitters.size(), 0.0);
        double deadEnds = 0.0;
        enumerate(refit.nodes, 0, p, 1.0, leaves, deadEnds);
        double sum = 0.0;
        for (uint32_t e = 0; e < emitters.size(); ++e) {
            const float pmf = scene::lightBvhPmf(refit.nodes, refit.trails, p.position, p.normal, e);
            CAPTURE(e);
            CHECK(pmf == doctest::Approx(leaves[e]).epsilon(1e-4));
            if (group[e] == 0) {
                CHECK(pmf == 0.0F);
            }
            sum += pmf;
        }
        CHECK(sum + deadEnds == doctest::Approx(1.0).epsilon(1e-5));
        for (int i = 0; i < 1000; ++i) {
            const auto choice = scene::sampleLightBvh(refit.nodes, p.position, p.normal, uniform(random));
            if (choice.has_value()) {
                CHECK(group[choice->emitter] != 0);
            }
        }
    }

    // Every power five times higher: the same probabilities.
    scene::LightBvh scaled = *built;
    std::vector<float> five(emitters.size());
    for (size_t e = 0; e < emitters.size(); ++e) {
        five[e] = 5.0F * emitters[e].bounds.power;
    }
    REQUIRE(scene::refitLightBvhPowers(scaled, five).has_value());
    for (const ShadingPoint& p : randomPoints(16, 34)) {
        for (uint32_t e = 0; e < emitters.size(); e += 7) {
            CHECK(scene::lightBvhPmf(scaled.nodes, scaled.trails, p.position, p.normal, e) ==
                  doctest::Approx(scene::lightBvhPmf(built->nodes, built->trails, p.position, p.normal, e))
                      .epsilon(1e-5));
        }
    }

    // Everything dark: nothing to pick anywhere.
    scene::LightBvh dark = *built;
    REQUIRE(scene::refitLightBvhPowers(dark, std::vector<float>(emitters.size(), 0.0F)).has_value());
    CHECK(dark.nodes[0].power == 0.0F);
    for (const ShadingPoint& p : randomPoints(16, 35)) {
        CHECK_FALSE(scene::sampleLightBvh(dark.nodes, p.position, p.normal, 0.5F).has_value());
        CHECK(scene::lightBvhPmf(dark.nodes, dark.trails, p.position, p.normal, 0) == 0.0F);
    }

    // Powers it can't use.
    scene::LightBvh rejected = *built;
    CHECK_FALSE(scene::refitLightBvhPowers(rejected, std::vector<float>(emitters.size() - 1, 1.0F)).has_value());
    std::vector<float> negative(emitters.size(), 1.0F);
    negative[3] = -1.0F;
    CHECK_FALSE(scene::refitLightBvhPowers(rejected, negative).has_value());
    negative[3] = std::numeric_limits<float>::quiet_NaN();
    CHECK_FALSE(scene::refitLightBvhPowers(rejected, negative).has_value());
}

// The refit's order (plan: Moving lights): every node once, the leaves first, and each interior node after both its
// children, in steps that a level-by-level GPU refit can run one after another.
TEST_CASE("the light BVH's refit order visits every node once, children before parents") {
    const std::vector<TestEmitter> emitters = randomEmitters(400, 51);
    const auto bvh = scene::buildLightBvh(boundsOf(emitters));
    REQUIRE(bvh.has_value());
    const scene::LightBvhRefitOrder order = scene::lightBvhRefitOrder(*bvh);
    REQUIRE(order.nodes.size() == bvh->nodes.size());
    std::vector<int> step(bvh->nodes.size(), -1);
    uint32_t next = 0;
    for (size_t s = 0; s < order.steps.size(); ++s) {
        CHECK(order.steps[s].x == next); // contiguous
        CHECK(order.steps[s].y > 0);
        for (uint32_t k = order.steps[s].x; k < order.steps[s].x + order.steps[s].y; ++k) {
            const uint32_t node = order.nodes[k];
            CHECK(step[node] == -1);
            step[node] = static_cast<int>(s);
            const bool leaf = (bvh->nodes[node].flags & VCPT_LIGHT_NODE_LEAF) != 0;
            CHECK(leaf == (s == 0));
        }
        next = order.steps[s].x + order.steps[s].y;
    }
    for (uint32_t i = 0; i < bvh->nodes.size(); ++i) {
        if ((bvh->nodes[i].flags & VCPT_LIGHT_NODE_LEAF) == 0) {
            CHECK(step[i] > step[i + 1]);
            CHECK(step[i] > step[bvh->nodes[i].index]);
        }
    }
    CHECK(order.steps.size() == bvh->depth + 1); // the leaves, then one step per interior depth
    CHECK(scene::lightBvhRefitOrder(scene::LightBvh{}).steps.empty());
}

// Refit to the bounds it was built from, the tree is the build's, bit for bit; refit to moved emitters (every one
// turned and shifted), its bounds stay conservative: an emitter that can light a point keeps a positive PMF there.
TEST_CASE("refitting the light BVH's bounds reproduces the build and stays conservative after a move") {
    const std::vector<TestEmitter> emitters = randomEmitters(400, 61);
    const auto built = scene::buildLightBvh(boundsOf(emitters));
    REQUIRE(built.has_value());
    scene::LightBvh same = *built;
    scene::refitLightBvhBounds(same, boundsOf(emitters));
    for (size_t i = 0; i < same.nodes.size(); ++i) {
        CAPTURE(i);
        const GpuLightNode& x = same.nodes[i];
        const GpuLightNode& y = built->nodes[i];
        CHECK(x.boundsMin == y.boundsMin);
        CHECK(x.boundsMax == y.boundsMax);
        CHECK(x.index == y.index);
        CHECK(x.power == y.power);
        CHECK(x.axis == y.axis);
        CHECK(x.cosThetaO == y.cosThetaO);
        CHECK(x.cosThetaE == y.cosThetaE);
        CHECK(x.flags == y.flags);
    }

    // Each emitter turned 50 degrees about its own axis through the origin and moved by a few meters.
    std::mt19937 random(62);
    std::vector<TestEmitter> moved = emitters;
    for (TestEmitter& e : moved) {
        const float3x4 motion =
            composeTrs(randomUnit(random) * 3.0F, quaternionFromAxisAngle(randomUnit(random), 50.0F * kPi / 180.0F),
                       float3{1.0F, 1.0F, 1.0F});
        for (float3& corner : e.corners) {
            corner = transformPoint(motion, corner);
        }
        e.bounds = scene::triangleLightBounds(e.corners, e.bounds.power, e.bounds.twoSided, e.bounds.cosThetaE);
    }
    scene::LightBvh refit = *built;
    scene::refitLightBvhBounds(refit, boundsOf(moved));
    uint32_t contributing = 0;
    for (const ShadingPoint& p : randomPoints(64, 63)) {
        for (uint32_t e = 0; e < moved.size(); ++e) {
            if (moved[e].bounds.power == 0.0F || !reallyContributes(moved[e], p)) {
                continue;
            }
            ++contributing;
            CAPTURE(e);
            CHECK(scene::lightBvhPmf(refit.nodes, refit.trails, p.position, p.normal, e) > 0.0F);
        }
    }
    CHECK(contributing > 1000);
}
