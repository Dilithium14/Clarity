#pragma once

// Random emissive triangles and shading points for the light BVH's tests, host and GPU alike
// (the design notes, steps 1 and 2).

#include "core/Math.h"
#include "scene/LightBvh.h"

#include <array>
#include <cstdint>
#include <random>
#include <vector>

namespace vcpt::test {

struct TestEmitter {
    std::array<float3, 3> corners;
    scene::LightBounds bounds;
};

// A uniformly distributed unit vector.
float3 randomUnit(std::mt19937& random);

// Triangles of many sizes and orientations through a 20 m box, a tight cluster of small ones, some two-sided, some
// with a narrow emission cone (a profile's outer angle), and some without power.
std::vector<TestEmitter> randomEmitters(uint32_t count, uint32_t seed);

std::vector<scene::LightBounds> boundsOf(const std::vector<TestEmitter>& emitters);

struct ShadingPoint {
    float3 position;
    float3 normal; // zero: no surface
};

// Points through the same box, a quarter of them next to the cluster (so nodes are seen from inside their bounding
// spheres too), an eighth with no surface.
std::vector<ShadingPoint> randomPoints(uint32_t count, uint32_t seed);

} // namespace vcpt::test
