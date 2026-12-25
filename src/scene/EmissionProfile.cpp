#include "scene/EmissionProfile.h"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace vcpt::scene {

EmissionProfile emissionProfile(const Material& material) {
    if (!(material.emissionOuterAngle > 0.0F)) {
        return {};
    }
    // cos 90° computes as 6e-17, not 0: 90° is exactly 0, so a 90° outer angle bounds the BVH's cone exactly as a
    // diffuse emitter's does.
    const auto cosDegrees = [](float degrees) {
        return degrees >= 90.0F ? 0.0F
                                : static_cast<float>(std::cos(static_cast<double>(degrees) * std::numbers::pi / 180.0));
    };
    return EmissionProfile{.cosInner = cosDegrees(material.emissionInnerAngle),
                           .cosOuter = cosDegrees(material.emissionOuterAngle)};
}

float emissionProfileWeight(const EmissionProfile& profile, float cosTheta) {
    if (!profile.narrowed()) {
        return 1.0F;
    }
    const float t = std::clamp((cosTheta - profile.cosOuter) / (profile.cosInner - profile.cosOuter), 0.0F, 1.0F);
    return t * t * (3.0F - (2.0F * t));
}

double emissionProfilePower(const EmissionProfile& profile) {
    if (!profile.narrowed()) {
        return std::numbers::pi;
    }
    const double a = profile.cosOuter;
    const double b = profile.cosInner;
    return 2.0 * std::numbers::pi * (((b - a) * ((a / 2.0) + (7.0 * (b - a) / 20.0))) + ((1.0 - (b * b)) / 2.0));
}

} // namespace vcpt::scene
