#pragma once

// The emitters' light BVH, built on the host and read by shaders through shared::GpuLightNode (plan: Emissive triangle
// lighting › Light selection, the target stage; the design notes). Sampling and the PMF query live
// here too, in float as the shaders compute them: the tests' oracle for the Slang version, and the definition of what
// it must agree with.

#include "core/Error.h"
#include "core/Math.h"
#include "shared/Scene.h"

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace vcpt::scene {

// What bounds one emitter's (or a group's) contribution: where it is, which way it faces, how far past its normals it
// emits, and how much power it has.
struct LightBounds {
    float3 boundsMin{};
    float3 boundsMax{};
    float3 axis{0.0F, 0.0F, 1.0F}; // unit
    float cosThetaO = 1.0F;        // every normal is within θ_o of the axis
    float cosThetaE = 0.0F;        // emission reaches θ_e past a normal: 0 (π/2) for a diffuse emitter
    float power = 0.0F;
    bool twoSided = false;
};

// One emissive triangle's bounds: its box, its winding normal as the cone (θ_o = 0), and θ_e from `cosThetaE`.
LightBounds triangleLightBounds(const std::array<float3, 3>& corners, float power, bool twoSided,
                                float cosThetaE = 0.0F);

// The smallest cone holding both cones (axis and cos θ), as pbrt-v4's DirectionCone Union; the whole sphere has
// cos θ = −1.
struct DirectionCone {
    float3 axis{0.0F, 0.0F, 1.0F};
    float cosTheta = 1.0F;
};
DirectionCone coneUnion(const DirectionCone& a, const DirectionCone& b);

// The union of two bounds, as pbrt-v4's LightBounds Union: the box and cone hold both, θ_e is the wider, the powers
// add, and it's two-sided if either is. A bound with no power contributes nothing.
LightBounds lightBoundsUnion(const LightBounds& a, const LightBounds& b);

struct LightBvhBuildOptions {
    // Below this depth, splits are chosen by the SAH; from it on, by the median along the widest centroid axis, which
    // keeps every leaf within 64 levels (the bit trail's width) for up to 2³² emitters.
    uint32_t sahDepthLimit = 32;
};

struct LightBvh {
    std::vector<shared::GpuLightNode> nodes; // empty when no emitter has power
    // Per emitter, the choices from the root to its leaf: bit d is 1 where depth d's step went right. Emitters left
    // out of the tree (no power) have a trail of zeros, which leads to some other leaf: the PMF query checks the leaf.
    std::vector<uint2> trails;
    uint32_t depth = 0; // the deepest leaf's depth (the root is depth 0)
};

// A BVH over `emitters`, one per leaf, indexed by their position in the span. Emitters with zero power are left out.
// Fails on a negative or non-finite power or box.
// Source: Conty Estevez and Kulla, "Importance Sampling of Many Lights with Adaptive Tree Splitting", HPG 2018;
// pbrt-v4, BVHLightSampler::buildBVH and EvaluateCost (bucketed SAH with the orientation measure).
Result<LightBvh> buildLightBvh(std::span<const LightBounds> emitters, const LightBvhBuildOptions& options = {});

// Gives every leaf its emitter's power from `powers` (indexed as the build's emitters) and every interior node the sum
// of its children's, keeping the tree's shape, boxes and cones: what a light group change needs (plan: Light groups,
// "On a change, refit"). Emitter IDs and trails stay valid. A leaf may get power 0, which makes its importance 0
// everywhere, so the walk never reaches it and its PMF is 0. Emitters the build left out stay out. Fails on a
// negative or non-finite power, or a span shorter than the trails.
Result<> refitLightBvhPowers(LightBvh& bvh, std::span<const float> powers);

// The nodes in the order a refit visits them (plan: Moving lights): every leaf, then the interior nodes depth by
// depth, deepest first, so each step reads only nodes an earlier step wrote. `steps` holds (first, count) ranges of
// `nodes`: the leaves, then one per interior depth. Empty for an empty tree.
// Source: Falcor, LightBVH's per-level node lists for LightBVHRefit.
struct LightBvhRefitOrder {
    std::vector<uint32_t> nodes;
    std::vector<uint2> steps;
};
LightBvhRefitOrder lightBvhRefitOrder(const LightBvh& bvh);

// The boxes and cones refit to `emitters` (indexed as the build's), as passes.LightBvhRefit does on the GPU: each leaf
// takes its emitter's box, axis, θ_o and θ_e, keeping its power and flags; each interior node becomes the union of its
// children (lightBoundsUnion: a child without power contributes nothing), its power their sum. The shape and trails
// stay. The tests' oracle for the GPU refit.
void refitLightBvhBounds(LightBvh& bvh, std::span<const LightBounds> emitters);

// How much a node may contribute at `point`, for a receiver whose geometric normal is `normal` (one-sided: a node
// wholly below its horizon scores 0), or anywhere around the point when `normal` is zero. Zero where no emitter below
// can reach the point.
// Source: pbrt-v4, CompactLightBounds::Importance, with the distance clamp as (‖diagonal‖ / 2)² and a one-sided
// receiver (the design notes).
float lightNodeImportance(const shared::GpuLightNode& node, const float3& point, const float3& normal);

struct LightChoice {
    uint32_t emitter = 0;
    float pmf = 0.0F;
};

// An emitter chosen from the root with probability proportional to each child's importance, u rescaled at each level;
// none when every importance on the way is zero.
// Source: pbrt-v4, BVHLightSampler::Sample.
std::optional<LightChoice> sampleLightBvh(std::span<const shared::GpuLightNode> nodes, const float3& point,
                                          const float3& normal, float u);

// The probability sampleLightBvh picks `emitter` at this point: the walk along its trail, multiplying the same
// probabilities. Zero for an emitter outside the tree or one the walk can't reach.
// Source: pbrt-v4, BVHLightSampler::PMF.
float lightBvhPmf(std::span<const shared::GpuLightNode> nodes, std::span<const uint2> trails, const float3& point,
                  const float3& normal, uint32_t emitter);

} // namespace vcpt::scene
