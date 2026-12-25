// Emission profiles on the host (scene/EmissionProfile; plan: Emission profiles; the design notes,
// step 7): the profile's shape, and its power Ψ against Monte Carlo (the plan's profile power test) and quadrature.

#include "scene/EmissionProfile.h"

#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <random>
#include <utility>

using namespace vcpt;
using scene::EmissionProfile;
using scene::emissionProfile;
using scene::emissionProfilePower;
using scene::emissionProfileWeight;

namespace {

EmissionProfile profileOf(float inner, float outer) {
    return emissionProfile(scene::Material{.emissionInnerAngle = inner, .emissionOuterAngle = outer});
}

float cosDegrees(double degrees) {
    return static_cast<float>(std::cos(degrees * std::numbers::pi / 180.0));
}

} // namespace

TEST_CASE("the emission profile is 1 inside the inner angle, 0 past the outer, and smooth between") {
    const EmissionProfile spot = profileOf(15.0F, 35.0F);
    CHECK(spot.narrowed());
    CHECK(spot.cosInner == doctest::Approx(cosDegrees(15.0)));
    CHECK(spot.cosOuter == doctest::Approx(cosDegrees(35.0)));
    CHECK(emissionProfileWeight(spot, 1.0F) == 1.0F);
    CHECK(emissionProfileWeight(spot, cosDegrees(14.9)) == 1.0F);
    CHECK(emissionProfileWeight(spot, cosDegrees(35.0)) == doctest::Approx(0.0).epsilon(1e-6));
    CHECK(emissionProfileWeight(spot, cosDegrees(50.0)) == 0.0F);
    CHECK(emissionProfileWeight(spot, -0.5F) == 0.0F);
    // Halfway in cos θ, smoothstep is exactly 1/2; the falloff never rises as θ grows, and its slope vanishes at both
    // ends (C¹).
    CHECK(emissionProfileWeight(spot, 0.5F * (spot.cosInner + spot.cosOuter)) == doctest::Approx(0.5).epsilon(1e-5));
    float previous = 1.0F;
    for (int i = 0; i <= 90; ++i) {
        const float weight = emissionProfileWeight(spot, cosDegrees(i));
        CHECK(weight <= previous);
        previous = weight;
    }
    const float step = 1e-3F * (spot.cosInner - spot.cosOuter);
    CHECK(emissionProfileWeight(spot, spot.cosOuter + step) < 1e-5F);
    CHECK(1.0F - emissionProfileWeight(spot, spot.cosInner - step) < 1e-5F);

    // No profile: everything emits, at π, whatever the inner angle says.
    const EmissionProfile none = profileOf(20.0F, 0.0F);
    CHECK_FALSE(none.narrowed());
    CHECK(emissionProfileWeight(none, 0.01F) == 1.0F);
    CHECK(emissionProfilePower(none) == std::numbers::pi);
    // A 90° outer angle's cosine is exactly 0, so the light BVH's cone matches a diffuse emitter's.
    CHECK(profileOf(0.0F, 90.0F).cosOuter == 0.0F);
    // A falloff over the whole hemisphere: 2π (1)(0 + 7/20).
    CHECK(emissionProfilePower(profileOf(0.0F, 90.0F)) == doctest::Approx(0.7 * std::numbers::pi).epsilon(1e-6));
}

// Ψ = ∫ p(cos θ) cos θ dω over the hemisphere, which the closed form must match: estimated from 2²⁰ uniformly
// distributed directions (density 1 / 2π), within 5 standard errors, and by Simpson's rule in cos θ to 1e-6.
TEST_CASE("the emission profile's power matches a Monte Carlo estimate of the power it emits") {
    std::mt19937_64 random(7);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    for (const auto& [inner, outer] : {std::pair{15.0F, 35.0F}, std::pair{0.0F, 90.0F}, std::pair{0.0F, 5.0F},
                                       std::pair{80.0F, 90.0F}, std::pair{30.0F, 31.0F}, std::pair{45.0F, 85.0F}}) {
        CAPTURE(inner);
        CAPTURE(outer);
        const EmissionProfile profile = profileOf(inner, outer);
        const double psi = emissionProfilePower(profile);

        // Uniform directions on the hemisphere have cos θ uniform in [0, 1].
        constexpr uint32_t kSamples = 1U << 20U;
        double sum = 0.0;
        double sumSquares = 0.0;
        for (uint32_t i = 0; i < kSamples; ++i) {
            const auto cosTheta = static_cast<float>(uniform(random));
            const double value = 2.0 * std::numbers::pi * emissionProfileWeight(profile, cosTheta) * cosTheta;
            sum += value;
            sumSquares += value * value;
        }
        const double mean = sum / kSamples;
        const double standardError = std::sqrt(((sumSquares / kSamples) - (mean * mean)) / kSamples);
        INFO("Ψ ", psi, ", Monte Carlo ", mean, " ± ", standardError);
        CHECK(std::abs(mean - psi) <= 5.0 * standardError);

        // Simpson's rule in x = cos θ over each smooth piece.
        const auto integrand = [&](double x) {
            return 2.0 * std::numbers::pi * emissionProfileWeight(profile, static_cast<float>(x)) * x;
        };
        double quadrature = 0.0;
        const std::array<double, 4> pieces = {0.0, profile.cosOuter, profile.cosInner, 1.0};
        for (size_t piece = 0; piece + 1 < pieces.size(); ++piece) {
            const double a = pieces[piece];
            const double b = pieces[piece + 1];
            constexpr int kIntervals = 20000;
            const double h = (b - a) / kIntervals;
            double simpson = integrand(a) + integrand(b);
            for (int k = 1; k < kIntervals; ++k) {
                simpson += (k % 2 == 1 ? 4.0 : 2.0) * integrand(a + (k * h));
            }
            quadrature += simpson * h / 3.0;
        }
        CHECK(quadrature == doctest::Approx(psi).epsilon(1e-6));
    }
}
