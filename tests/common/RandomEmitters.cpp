#include "common/RandomEmitters.h"

#include <cmath>
#include <numbers>

namespace vcpt::test {

float3 randomUnit(std::mt19937& random) {
    std::normal_distribution<float> gaussian;
    for (;;) {
        const float3 v{gaussian(random), gaussian(random), gaussian(random)};
        const float l = length(v);
        if (l > 1e-3F) {
            return v / l;
        }
    }
}

std::vector<TestEmitter> randomEmitters(uint32_t count, uint32_t seed) {
    constexpr float kDegrees = std::numbers::pi_v<float> / 180.0F;
    std::mt19937 random(seed);
    std::uniform_real_distribution<float> unit(0.0F, 1.0F);
    std::uniform_real_distribution<float> position(-10.0F, 10.0F);
    std::vector<TestEmitter> emitters;
    emitters.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        const bool clustered = i % 5 == 0;
        const float3 center = clustered ? float3{2.0F + unit(random), 1.0F + unit(random), -3.0F + unit(random)}
                                        : float3{position(random), position(random), position(random)};
        const float size = clustered ? 0.02F + (0.05F * unit(random)) : 0.05F + (1.5F * unit(random));
        TestEmitter e;
        for (float3& corner : e.corners) {
            corner = center + (randomUnit(random) * size);
        }
        const float power = i % 10 == 3 ? 0.0F : std::exp(6.0F * unit(random)) * 0.1F;
        const bool twoSided = i % 3 == 0;
        const std::array<float, 3> cones = {0.0F, std::cos(60.0F * kDegrees), std::cos(25.0F * kDegrees)};
        e.bounds = scene::triangleLightBounds(e.corners, power, twoSided, cones[i % 7 % 3]);
        emitters.push_back(e);
    }
    return emitters;
}

std::vector<scene::LightBounds> boundsOf(const std::vector<TestEmitter>& emitters) {
    std::vector<scene::LightBounds> bounds;
    bounds.reserve(emitters.size());
    for (const TestEmitter& e : emitters) {
        bounds.push_back(e.bounds);
    }
    return bounds;
}

std::vector<ShadingPoint> randomPoints(uint32_t count, uint32_t seed) {
    std::mt19937 random(seed);
    std::uniform_real_distribution<float> position(-12.0F, 12.0F);
    std::uniform_real_distribution<float> unit(0.0F, 1.0F);
    std::vector<ShadingPoint> points;
    points.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        ShadingPoint p;
        p.position = i % 4 == 0 ? float3{2.5F + unit(random), 1.5F + unit(random), -2.5F + unit(random)}
                                : float3{position(random), position(random), position(random)};
        p.normal = i % 8 == 7 ? float3{} : randomUnit(random);
        points.push_back(p);
    }
    return points;
}

} // namespace vcpt::test
