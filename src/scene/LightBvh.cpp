#include "scene/LightBvh.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <utility>

namespace vcpt::scene {

using shared::GpuLightNode;

namespace {

constexpr double kPi = std::numbers::pi;
constexpr float kOneMinusEpsilon = 0x1.fffffep-1F;
constexpr uint32_t kMaxDepth = 64; // the bit trail's width
constexpr int kBuckets = 12;

struct Double3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

Double3 toDouble(const float3& v) {
    return Double3{.x = v.x, .y = v.y, .z = v.z};
}

float3 toFloat(const Double3& v) {
    return {static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z)};
}

double dotD(const Double3& a, const Double3& b) {
    return (a.x * b.x) + (a.y * b.y) + (a.z * b.z);
}

Double3 crossD(const Double3& a, const Double3& b) {
    return Double3{.x = (a.y * b.z) - (a.z * b.y), .y = (a.z * b.x) - (a.x * b.z), .z = (a.x * b.y) - (a.y * b.x)};
}

Double3 scaleD(const Double3& v, double s) {
    return Double3{.x = v.x * s, .y = v.y * s, .z = v.z * s};
}

Double3 addD(const Double3& a, const Double3& b) {
    return Double3{.x = a.x + b.x, .y = a.y + b.y, .z = a.z + b.z};
}

Double3 subD(const Double3& a, const Double3& b) {
    return Double3{.x = a.x - b.x, .y = a.y - b.y, .z = a.z - b.z};
}

double lengthD(const Double3& v) {
    return std::sqrt(dotD(v, v));
}

double safeAcos(double c) {
    return std::acos(std::clamp(c, -1.0, 1.0));
}

// The angle between unit vectors, accurate near 0 and π.
// Source: pbrt-v4, AngleBetween.
double angleBetween(const Double3& a, const Double3& b) {
    if (dotD(a, b) < 0.0) {
        return kPi - (2.0 * std::asin(std::min(1.0, lengthD(addD(a, b)) / 2.0)));
    }
    return 2.0 * std::asin(std::min(1.0, lengthD(subD(b, a)) / 2.0));
}

// `v` rotated by `angle` about the unit `axis` (Rodrigues).
Double3 rotate(const Double3& v, const Double3& axis, double angle) {
    const double c = std::cos(angle);
    const double s = std::sin(angle);
    return addD(addD(scaleD(v, c), scaleD(crossD(axis, v), s)), scaleD(axis, dotD(axis, v) * (1.0 - c)));
}

bool finite(const float3& v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

float3 centroid(const LightBounds& b) {
    return (b.boundsMin + b.boundsMax) * 0.5F;
}

float component(const float3& v, int axis) {
    return v[static_cast<size_t>(axis)];
}

double surfaceArea(const LightBounds& b) {
    const Double3 d = toDouble(b.boundsMax - b.boundsMin);
    return 2.0 * ((d.x * d.y) + (d.y * d.z) + (d.z * d.x));
}

// The cost of a group of lights in a split: power × the orientation cone's measure × the box's surface area, × K_r,
// which discourages splitting a box across its thin side.
// Source: Conty Estevez and Kulla 2018, section 4.4; pbrt-v4, BVHLightSampler::EvaluateCost.
double splitCost(const LightBounds& b, const float3& extent, int axis) {
    const double thetaO = safeAcos(b.cosThetaO);
    const double thetaE = safeAcos(b.cosThetaE);
    const double thetaW = std::min(thetaO + thetaE, kPi);
    const double sinThetaO = std::sqrt(std::max(0.0, 1.0 - (static_cast<double>(b.cosThetaO) * b.cosThetaO)));
    const double measure =
        (2.0 * kPi * (1.0 - b.cosThetaO)) +
        (kPi / 2.0 *
         ((2.0 * thetaW * sinThetaO) - std::cos(thetaO - (2.0 * thetaW)) - (2.0 * thetaO * sinThetaO) + b.cosThetaO));
    const double widest = std::max({extent.x, extent.y, extent.z});
    const double along = component(extent, axis);
    const double kr = along > 0.0 ? widest / along : std::numeric_limits<double>::infinity();
    return b.power * measure * kr * surfaceArea(b);
}

shared::GpuLightNode makeNode(const LightBounds& b, uint32_t index, uint32_t flags) {
    return GpuLightNode{
        .boundsMin = b.boundsMin,
        .index = index,
        .boundsMax = b.boundsMax,
        .power = b.power,
        .axis = b.axis,
        .cosThetaO = b.cosThetaO,
        .cosThetaE = b.cosThetaE,
        .flags = flags | (b.twoSided ? VCPT_LIGHT_NODE_TWO_SIDED : 0U),
        .pad0 = 0,
        .pad1 = 0,
    };
}

struct Item {
    uint32_t emitter;
    LightBounds bounds;
};

class Builder {
public:
    Builder(LightBvh& bvh, const LightBvhBuildOptions& options) : m_bvh(bvh), m_options(options) {}

    // Builds items[start, end) below `trail` at `depth`, and returns the subtree's bounds.
    LightBounds build(std::span<Item> items, uint64_t trail, uint32_t depth) {
        m_bvh.depth = std::max(m_bvh.depth, depth);
        if (items.size() == 1) {
            const Item& item = items.front();
            m_bvh.nodes.push_back(makeNode(item.bounds, item.emitter, VCPT_LIGHT_NODE_LEAF));
            m_bvh.trails[item.emitter] = uint2{static_cast<uint32_t>(trail), static_cast<uint32_t>(trail >> 32U)};
            return item.bounds;
        }
        const size_t mid = split(items, depth);
        const auto nodeIndex = static_cast<uint32_t>(m_bvh.nodes.size());
        m_bvh.nodes.emplace_back();
        const LightBounds left = build(items.first(mid), trail, depth + 1);
        const auto rightIndex = static_cast<uint32_t>(m_bvh.nodes.size());
        const LightBounds right = build(items.subspan(mid), trail | (uint64_t{1} << depth), depth + 1);
        const LightBounds both = lightBoundsUnion(left, right);
        m_bvh.nodes[nodeIndex] = makeNode(both, rightIndex, 0U);
        return both;
    }

private:
    // Where to split items: the SAH's best bucket boundary above the depth limit, else (or when no boundary
    // separates the items) the median along the widest centroid axis. Always leaves both sides non-empty.
    size_t split(std::span<Item> items, uint32_t depth) const {
        constexpr float kLargest = std::numeric_limits<float>::max();
        float3 centroidMin{kLargest, kLargest, kLargest};
        float3 centroidMax{-kLargest, -kLargest, -kLargest};
        LightBounds all;
        for (const Item& item : items) {
            const float3 c = centroid(item.bounds);
            centroidMin = min(centroidMin, c);
            centroidMax = max(centroidMax, c);
            all = lightBoundsUnion(all, item.bounds);
        }
        const float3 extent = all.boundsMax - all.boundsMin;
        const float3 centroidExtent = centroidMax - centroidMin;
        const auto bucketOf = [&](const Item& item, int axis) {
            const float offset = (component(centroid(item.bounds), axis) - component(centroidMin, axis)) /
                                 component(centroidExtent, axis);
            return std::clamp(static_cast<int>(static_cast<float>(kBuckets) * offset), 0, kBuckets - 1);
        };

        if (depth < m_options.sahDepthLimit) {
            double bestCost = std::numeric_limits<double>::infinity();
            int bestAxis = -1;
            int bestBucket = -1;
            for (int axis = 0; axis < 3; ++axis) {
                if (!(component(centroidExtent, axis) > 0.0F)) {
                    continue;
                }
                std::array<LightBounds, kBuckets> buckets{};
                std::array<uint32_t, kBuckets> counts{};
                for (const Item& item : items) {
                    const int b = bucketOf(item, axis);
                    buckets[b] = lightBoundsUnion(buckets[b], item.bounds);
                    ++counts[b];
                }
                for (int boundary = 0; boundary < kBuckets - 1; ++boundary) {
                    LightBounds below;
                    LightBounds above;
                    uint32_t countBelow = 0;
                    uint32_t countAbove = 0;
                    for (int b = 0; b <= boundary; ++b) {
                        below = lightBoundsUnion(below, buckets[b]);
                        countBelow += counts[b];
                    }
                    for (int b = boundary + 1; b < kBuckets; ++b) {
                        above = lightBoundsUnion(above, buckets[b]);
                        countAbove += counts[b];
                    }
                    if (countBelow == 0 || countAbove == 0) {
                        continue;
                    }
                    const double cost = splitCost(below, extent, axis) + splitCost(above, extent, axis);
                    if (cost < bestCost) {
                        bestCost = cost;
                        bestAxis = axis;
                        bestBucket = boundary;
                    }
                }
            }
            if (bestAxis >= 0) {
                const auto above = std::ranges::partition(
                    items, [&](const Item& item) { return bucketOf(item, bestAxis) <= bestBucket; });
                const auto mid = static_cast<size_t>(above.begin() - items.begin());
                if (mid > 0 && mid < items.size()) {
                    return mid;
                }
            }
        }

        int widest = 0;
        if (centroidExtent.y > component(centroidExtent, widest)) {
            widest = 1;
        }
        if (centroidExtent.z > component(centroidExtent, widest)) {
            widest = 2;
        }
        const size_t mid = items.size() / 2;
        std::ranges::nth_element(items, items.begin() + static_cast<std::ptrdiff_t>(mid), {},
                                 [&](const Item& item) { return component(centroid(item.bounds), widest); });
        return mid;
    }

    LightBvh& m_bvh;
    const LightBvhBuildOptions& m_options;
};

// cos(θ_a − θ_b), or 1 when θ_a ≤ θ_b: the angle can't go below zero.
float cosSubClamped(float sinA, float cosA, float sinB, float cosB) {
    if (cosA > cosB) {
        return 1.0F;
    }
    return (cosA * cosB) + (sinA * sinB);
}

// sin(θ_a − θ_b), or 0 when θ_a ≤ θ_b.
float sinSubClamped(float sinA, float cosA, float sinB, float cosB) {
    if (cosA > cosB) {
        return 0.0F;
    }
    return (sinA * cosB) - (cosA * sinB);
}

float sinFromCos(float c) {
    return std::sqrt(std::max(0.0F, 1.0F - (c * c)));
}

} // namespace

LightBounds triangleLightBounds(const std::array<float3, 3>& corners, float power, bool twoSided, float cosThetaE) {
    const float3 edgeCross = cross(corners[1] - corners[0], corners[2] - corners[0]);
    const float area2 = length(edgeCross);
    return LightBounds{
        .boundsMin = min(corners[0], min(corners[1], corners[2])),
        .boundsMax = max(corners[0], max(corners[1], corners[2])),
        .axis = area2 > 0.0F ? edgeCross / area2 : float3{0.0F, 0.0F, 1.0F},
        .cosThetaO = 1.0F,
        .cosThetaE = cosThetaE,
        .power = power,
        .twoSided = twoSided,
    };
}

// Below this |a × b|, two cone axes count as parallel or opposite (within 0.0006°).
constexpr double kAlignedAxes = 1e-5;

// Source: pbrt-v4, Union(DirectionCone, DirectionCone).
DirectionCone coneUnion(const DirectionCone& a, const DirectionCone& b) {
    const Double3 axisA = toDouble(a.axis);
    const Double3 axisB = toDouble(b.axis);
    const double thetaA = safeAcos(a.cosTheta);
    const double thetaB = safeAcos(b.cosTheta);
    const double thetaD = angleBetween(axisA, axisB);
    if (std::min(thetaD + thetaB, kPi) <= thetaA) {
        return a;
    }
    if (std::min(thetaD + thetaA, kPi) <= thetaB) {
        return b;
    }
    const double thetaO = (thetaA + thetaD + thetaB) / 2.0;
    constexpr DirectionCone kSphere{.axis = {0.0F, 0.0F, 1.0F}, .cosTheta = -1.0F};
    if (thetaO >= kPi) {
        return kSphere;
    }
    // Nearly parallel or opposite axes leave the rotation's direction to rounding. pbrt-v4 rotates about whatever the
    // rounding gives, and returns the sphere only for exactly opposite axes; here nearly opposite ones give the sphere
    // and nearly equal ones a cone about the first axis wide enough for both, so passes.LightBvhRefit's float union
    // and this double one choose alike.
    const Double3 rotationAxis = crossD(axisA, axisB);
    const double rotationLength = lengthD(rotationAxis);
    if (!(rotationLength > kAlignedAxes)) {
        if (dotD(axisA, axisB) < 0.0) {
            return kSphere;
        }
        return DirectionCone{
            .axis = a.axis, .cosTheta = static_cast<float>(std::cos(std::min(std::max(thetaA, thetaB) + thetaD, kPi)))};
    }
    const Double3 axis = rotate(axisA, scaleD(rotationAxis, 1.0 / rotationLength), thetaO - thetaA);
    return DirectionCone{.axis = toFloat(scaleD(axis, 1.0 / lengthD(axis))),
                         .cosTheta = static_cast<float>(std::cos(thetaO))};
}

// Source: pbrt-v4, Union(LightBounds, LightBounds).
LightBounds lightBoundsUnion(const LightBounds& a, const LightBounds& b) {
    if (!(a.power > 0.0F)) {
        return b;
    }
    if (!(b.power > 0.0F)) {
        return a;
    }
    const DirectionCone cone =
        coneUnion({.axis = a.axis, .cosTheta = a.cosThetaO}, {.axis = b.axis, .cosTheta = b.cosThetaO});
    return LightBounds{
        .boundsMin = min(a.boundsMin, b.boundsMin),
        .boundsMax = max(a.boundsMax, b.boundsMax),
        .axis = cone.axis,
        .cosThetaO = cone.cosTheta,
        .cosThetaE = std::min(a.cosThetaE, b.cosThetaE),
        .power = a.power + b.power,
        .twoSided = a.twoSided || b.twoSided,
    };
}

Result<LightBvh> buildLightBvh(std::span<const LightBounds> emitters, const LightBvhBuildOptions& options) {
    LightBvh bvh;
    bvh.trails.assign(emitters.size(), uint2{0, 0});
    std::vector<Item> items;
    items.reserve(emitters.size());
    for (size_t i = 0; i < emitters.size(); ++i) {
        const LightBounds& b = emitters[i];
        if (!(b.power >= 0.0F) || !std::isfinite(b.power) || !finite(b.boundsMin) || !finite(b.boundsMax) ||
            !finite(b.axis)) {
            return makeError("emitter {}'s light bounds aren't finite and non-negative (power {})", i, b.power);
        }
        if (b.power > 0.0F) {
            items.push_back({.emitter = static_cast<uint32_t>(i), .bounds = b});
        }
    }
    if (items.empty()) {
        return bvh;
    }
    if (items.size() > std::numeric_limits<uint32_t>::max() / 2) {
        return makeError("{} emitters are more than a light BVH indexes", items.size());
    }
    bvh.nodes.reserve((2 * items.size()) - 1);
    Builder builder(bvh, options);
    builder.build(items, 0, 0);
    if (bvh.depth >= kMaxDepth) {
        return makeError("the light BVH reached depth {}, past its {}-bit trails", bvh.depth, kMaxDepth);
    }
    return bvh;
}

Result<> refitLightBvhPowers(LightBvh& bvh, std::span<const float> powers) {
    if (powers.size() < bvh.trails.size()) {
        return makeError("{} powers for a light BVH over {} emitters", powers.size(), bvh.trails.size());
    }
    for (size_t i = 0; i < powers.size(); ++i) {
        if (!(powers[i] >= 0.0F) || !std::isfinite(powers[i])) {
            return makeError("emitter {}'s power {} isn't finite and non-negative", i, powers[i]);
        }
    }
    // Children follow their parent (the left one right after it), so a backward pass sees them first.
    for (size_t i = bvh.nodes.size(); i-- > 0;) {
        GpuLightNode& node = bvh.nodes[i];
        if ((node.flags & VCPT_LIGHT_NODE_LEAF) != 0) {
            node.power = powers[node.index];
        } else {
            node.power = bvh.nodes[i + 1].power + bvh.nodes[node.index].power;
        }
    }
    return {};
}

LightBvhRefitOrder lightBvhRefitOrder(const LightBvh& bvh) {
    LightBvhRefitOrder order;
    if (bvh.nodes.empty()) {
        return order;
    }
    // Every node's depth, from the root down: children follow their parent.
    std::vector<uint32_t> depth(bvh.nodes.size(), 0);
    uint32_t deepest = 0;
    std::vector<uint32_t> leaves;
    for (uint32_t i = 0; i < bvh.nodes.size(); ++i) {
        const GpuLightNode& node = bvh.nodes[i];
        if ((node.flags & VCPT_LIGHT_NODE_LEAF) != 0) {
            leaves.push_back(i);
            continue;
        }
        depth[i + 1] = depth[i] + 1;
        depth[node.index] = depth[i] + 1;
        deepest = std::max(deepest, depth[i]);
    }
    order.nodes = leaves;
    order.steps.push_back(uint2{0, static_cast<uint32_t>(leaves.size())});
    for (uint32_t level = deepest + 1; level-- > 0;) {
        const auto first = static_cast<uint32_t>(order.nodes.size());
        for (uint32_t i = 0; i < bvh.nodes.size(); ++i) {
            if ((bvh.nodes[i].flags & VCPT_LIGHT_NODE_LEAF) == 0 && depth[i] == level) {
                order.nodes.push_back(i);
            }
        }
        if (order.nodes.size() > first) {
            order.steps.push_back(uint2{first, static_cast<uint32_t>(order.nodes.size()) - first});
        }
    }
    return order;
}

void refitLightBvhBounds(LightBvh& bvh, std::span<const LightBounds> emitters) {
    const auto boundsOf = [](const GpuLightNode& node) {
        return LightBounds{.boundsMin = node.boundsMin,
                           .boundsMax = node.boundsMax,
                           .axis = node.axis,
                           .cosThetaO = node.cosThetaO,
                           .cosThetaE = node.cosThetaE,
                           .power = node.power,
                           .twoSided = (node.flags & VCPT_LIGHT_NODE_TWO_SIDED) != 0};
    };
    for (size_t i = bvh.nodes.size(); i-- > 0;) {
        GpuLightNode& node = bvh.nodes[i];
        LightBounds b;
        if ((node.flags & VCPT_LIGHT_NODE_LEAF) != 0) {
            b = emitters[node.index];
            b.power = node.power;
            b.twoSided = (node.flags & VCPT_LIGHT_NODE_TWO_SIDED) != 0;
        } else {
            b = lightBoundsUnion(boundsOf(bvh.nodes[i + 1]), boundsOf(bvh.nodes[node.index]));
            b.power = bvh.nodes[i + 1].power + bvh.nodes[node.index].power;
        }
        const uint32_t flags =
            (node.flags & ~VCPT_LIGHT_NODE_TWO_SIDED) | (b.twoSided ? VCPT_LIGHT_NODE_TWO_SIDED : 0U);
        node = makeNode(b, node.index, 0);
        node.flags = flags;
    }
}

float lightNodeImportance(const GpuLightNode& node, const float3& point, const float3& normal) {
    const float3 center = (node.boundsMin + node.boundsMax) * 0.5F;
    const float3 diagonal = node.boundsMax - node.boundsMin;
    const float3 fromNode = point - center;
    const float distanceSquared = dot(fromNode, fromNode);
    const float radiusSquared = dot(diagonal, diagonal) * 0.25F;
    // Clamped so a point next to (or inside) the node doesn't blow its importance up.
    const float clampedSquared = std::max(distanceSquared, radiusSquared);
    if (!(distanceSquared > radiusSquared)) {
        // Inside the node's bounding sphere, every direction is possible: only power and distance count.
        return node.power / clampedSquared;
    }
    const float3 wi = fromNode * (1.0F / std::sqrt(distanceSquared)); // from the node toward the point

    // θ_b: the bounding sphere's angular radius seen from the point.
    const float sinThetaB = std::sqrt(radiusSquared / distanceSquared);
    const float cosThetaB = sinFromCos(sinThetaB);

    // θ': the smallest angle any emitter's normal can make with the direction to the point, past θ_o and θ_b.
    float cosThetaW = dot(node.axis, wi);
    if ((node.flags & VCPT_LIGHT_NODE_TWO_SIDED) != 0) {
        cosThetaW = std::abs(cosThetaW);
    }
    const float sinThetaW = sinFromCos(cosThetaW);
    const float sinThetaO = sinFromCos(node.cosThetaO);
    const float cosThetaX = cosSubClamped(sinThetaW, cosThetaW, sinThetaO, node.cosThetaO);
    const float sinThetaX = sinSubClamped(sinThetaW, cosThetaW, sinThetaO, node.cosThetaO);
    const float cosThetaP = cosSubClamped(sinThetaX, cosThetaX, sinThetaB, cosThetaB);
    if (cosThetaP <= node.cosThetaE) {
        return 0.0F;
    }
    float importance = node.power * cosThetaP / clampedSquared;

    // θ'_i at a surface: the smallest angle between the normal and a direction into the node's sphere. One-sided:
    // a node wholly below the horizon can't light the point.
    if (normal.x != 0.0F || normal.y != 0.0F || normal.z != 0.0F) {
        const float cosThetaI = -dot(wi, normal);
        const float cosThetaPI = cosSubClamped(sinFromCos(cosThetaI), cosThetaI, sinThetaB, cosThetaB);
        if (!(cosThetaPI > 0.0F)) {
            return 0.0F;
        }
        importance *= cosThetaPI;
    }
    return std::max(importance, 0.0F);
}

std::optional<LightChoice> sampleLightBvh(std::span<const GpuLightNode> nodes, const float3& point,
                                          const float3& normal, float u) {
    if (nodes.empty()) {
        return std::nullopt;
    }
    if ((nodes[0].flags & VCPT_LIGHT_NODE_LEAF) != 0) {
        // A single emitter: chosen wherever it can contribute.
        if (!(lightNodeImportance(nodes[0], point, normal) > 0.0F)) {
            return std::nullopt;
        }
        return LightChoice{.emitter = nodes[0].index, .pmf = 1.0F};
    }
    uint32_t index = 0;
    float pmf = 1.0F;
    while ((nodes[index].flags & VCPT_LIGHT_NODE_LEAF) == 0) {
        const uint32_t left = index + 1;
        const uint32_t right = nodes[index].index;
        const float importanceLeft = lightNodeImportance(nodes[left], point, normal);
        const float importanceRight = lightNodeImportance(nodes[right], point, normal);
        const float sum = importanceLeft + importanceRight;
        if (!(sum > 0.0F)) {
            return std::nullopt;
        }
        const float pLeft = importanceLeft / sum;
        if (u < pLeft) {
            u = std::min(u / pLeft, kOneMinusEpsilon);
            pmf *= pLeft;
            index = left;
        } else {
            const float pRight = importanceRight / sum;
            u = std::min((u - pLeft) / pRight, kOneMinusEpsilon);
            pmf *= pRight;
            index = right;
        }
    }
    return LightChoice{.emitter = nodes[index].index, .pmf = pmf};
}

float lightBvhPmf(std::span<const GpuLightNode> nodes, std::span<const uint2> trails, const float3& point,
                  const float3& normal, uint32_t emitter) {
    if (nodes.empty() || emitter >= trails.size()) {
        return 0.0F;
    }
    if ((nodes[0].flags & VCPT_LIGHT_NODE_LEAF) != 0) {
        return nodes[0].index == emitter && lightNodeImportance(nodes[0], point, normal) > 0.0F ? 1.0F : 0.0F;
    }
    const uint2 trail = trails[emitter];
    uint32_t index = 0;
    uint32_t depth = 0;
    float pmf = 1.0F;
    while ((nodes[index].flags & VCPT_LIGHT_NODE_LEAF) == 0) {
        const uint32_t left = index + 1;
        const uint32_t right = nodes[index].index;
        const float importanceLeft = lightNodeImportance(nodes[left], point, normal);
        const float importanceRight = lightNodeImportance(nodes[right], point, normal);
        const float sum = importanceLeft + importanceRight;
        if (!(sum > 0.0F)) {
            return 0.0F;
        }
        const uint32_t bit = ((depth < 32 ? trail.x : trail.y) >> (depth & 31U)) & 1U;
        pmf *= (bit != 0 ? importanceRight : importanceLeft) / sum;
        index = bit != 0 ? right : left;
        ++depth;
    }
    return nodes[index].index == emitter ? pmf : 0.0F;
}

} // namespace vcpt::scene
