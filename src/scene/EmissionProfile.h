#pragma once

// Emission profiles (plan: Emissive triangle lighting › Emission profiles; the design notes): an
// emitter's radiance narrowed into a cone around the emitting face's normal, for spotlights and flashlights. The
// shaders' core.Emission computes the same profile; these are the host's copy, for the power estimate and the tests.

#include "scene/Package.h"

namespace vcpt::scene {

// The profile as the GPU material stores it: cosines of the inner and outer angles. Equal cosines mean no profile.
struct EmissionProfile {
    float cosInner = 0.0F;
    float cosOuter = 0.0F;

    bool narrowed() const { return cosInner > cosOuter; }
};

// A material's profile from its angles in degrees; none when it has no outer angle.
EmissionProfile emissionProfile(const Material& material);

// The fraction of the radiance sent at angle θ from the emitting face's normal: 1 within the inner angle, 0 from the
// outer angle on, smoothstep between (C¹), in cos θ: smoothstep(cos θ_outer, cos θ_inner, cos θ). 1 without a profile.
float emissionProfileWeight(const EmissionProfile& profile, float cosTheta);

// Ψ = 2π ∫ p(cos θ) cos θ sin θ dθ over the hemisphere: the emitted power per unit area and radiance, which replaces
// π in the power estimate. π without a profile. With x = cos θ, a = cos θ_outer, b = cos θ_inner and x = a + (b − a) t
// in the falloff, ∫ (3t² − 2t³) x dx = (b − a)(a / 2 + 7 (b − a) / 20), so
// Ψ = 2π [(b − a)(a / 2 + 7 (b − a) / 20) + (1 − b²) / 2].
double emissionProfilePower(const EmissionProfile& profile);

} // namespace vcpt::scene
