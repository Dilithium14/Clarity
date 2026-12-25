// The independent BSDF reference against identities it must satisfy and hand-computed values, all by double-precision
// quadrature, so it can serve as the oracle for the Slang library.

#include "common/BsdfReference.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <numbers>
#include <vector>

using namespace vcpt::test::reference;

namespace {

constexpr double kPi = std::numbers::pi;

Direction spherical(double theta, double phi) {
    return {.x = std::sin(theta) * std::cos(phi), .y = std::sin(theta) * std::sin(phi), .z = std::cos(theta)};
}

// ∫ f over θ in [0, π/2], split where GGX of roughness α changes fastest (tan θ = α·10^k), so adaptive Simpson never
// steps over the peak: at α = 0.002 nearly all of D sits within 0.01 radians of the normal.
double integrateTheta(const std::function<double(double)>& f, double alpha, double epsilon) {
    std::vector<double> breaks = {0.0};
    for (int k = -2; k <= 4; ++k) {
        const double theta = std::atan(alpha * std::pow(10.0, k));
        if (theta > breaks.back() && theta < 0.5 * kPi) {
            breaks.push_back(theta);
        }
    }
    breaks.push_back(0.5 * kPi);
    double sum = 0.0;
    for (size_t i = 0; i + 1 < breaks.size(); ++i) {
        sum += integrate(f, breaks[i], breaks[i + 1], epsilon);
    }
    return sum;
}

} // namespace

TEST_CASE("reference GGX: the projected microfacet area is 1 at every roughness") {
    // ∫ D(m) cos θm dωm = 1 (Walter et al. 2007, the NDF normalization).
    for (const double alpha : {0.002, 0.05, 0.3, 1.0}) {
        CAPTURE(alpha);
        const double area = integrateTheta(
            [&](double theta) {
                return 2.0 * kPi * ggxD(spherical(theta, 0.0), alpha) * std::cos(theta) * std::sin(theta);
            },
            alpha, 1e-12);
        CHECK(area == doctest::Approx(1.0).epsilon(1e-8));
    }
}

TEST_CASE("reference GGX: the weak furnace identity holds") {
    // Heitz 2014: (1 / cos θo) ∫ D(m) G1(wo) max(0, wo · m) dm = 1 for every view direction.
    for (const double alpha : {0.05, 0.3, 1.0}) {
        for (const double thetaO : {0.0, 0.25 * kPi, 80.0 * kPi / 180.0, 89.0 * kPi / 180.0}) {
            CAPTURE(alpha);
            CAPTURE(thetaO);
            const Direction wo = spherical(thetaO, 0.0);
            const double projected = integrateTheta(
                [&](double theta) {
                    // The inner integral over φ is smooth: a fixed adaptive pass suffices.
                    return integrate(
                        [&](double phi) {
                            const Direction m = spherical(theta, phi);
                            const double cosine = (wo.x * m.x) + (wo.y * m.y) + (wo.z * m.z);
                            return ggxD(m, alpha) * std::max(cosine, 0.0) * std::sin(theta);
                        },
                        0.0, 2.0 * kPi, 1e-11);
                },
                alpha, 1e-10);
            CHECK(ggxG1(wo, alpha) * projected / wo.z == doctest::Approx(1.0).epsilon(1e-6));
        }
    }
}

TEST_CASE("reference GGX: masking is 1 head on and the height-correlated G2 lies between its bounds") {
    const Direction up{};
    CHECK(ggxLambda(up, 0.5) == 0.0);
    CHECK(ggxG1(up, 0.5) == 1.0);
    for (const double alpha : {0.002, 0.2, 1.0}) {
        const Direction wo = spherical(1.2, 0.3);
        const Direction wi = spherical(0.7, 2.0);
        const double g2 = ggxG2(wo, wi, alpha);
        // Correlated heights mask less than independent ones, and never less than either direction alone allows.
        CHECK(g2 >= ggxG1(wo, alpha) * ggxG1(wi, alpha));
        CHECK(g2 <= std::min(ggxG1(wo, alpha), ggxG1(wi, alpha)));
        // Symmetric up to the order of the additions.
        CHECK(ggxG2(wo, wi, alpha) == doctest::Approx(ggxG2(wi, wo, alpha)).epsilon(1e-15));
    }
}

TEST_CASE("reference dielectric Fresnel: normal and grazing incidence, total internal reflection, a hand value") {
    for (const double eta : {1.0, 1.33, 1.5, 2.42}) {
        const double f0 = std::pow((eta - 1.0) / (eta + 1.0), 2.0);
        CHECK(fresnelDielectric(1.0, eta) == doctest::Approx(f0).epsilon(1e-14));
        if (eta > 1.0) {
            CHECK(fresnelDielectric(0.0, eta) == doctest::Approx(1.0).epsilon(1e-14));
        }
    }
    // A matched index reflects nothing, away from exactly grazing incidence, where the formula is 0 / 0 (pbrt-v4
    // returns 1 there too).
    for (const double cosine : {1.0, 0.5, 0.01}) {
        CHECK(fresnelDielectric(cosine, 1.0) < 1e-20);
    }
    // Glass at 45 degrees: Rs = 0.0920 and Rp = 0.00847 by hand from the Fresnel equations, so R = 0.05024.
    CHECK(fresnelDielectric(std::cos(0.25 * kPi), 1.5) == doctest::Approx(0.0502396).epsilon(1e-5));
    // From inside glass (relative IOR 1 / 1.5), beyond the critical angle of 41.8 degrees: everything reflects.
    CHECK(fresnelDielectric(std::cos(60.0 * kPi / 180.0), 1.0 / 1.5) == 1.0);
    // A negative cosine means the ray arrives from the other side: the same as the inverse IOR.
    CHECK(fresnelDielectric(-0.8, 1.5) == doctest::Approx(fresnelDielectric(0.8, 1.0 / 1.5)).epsilon(1e-14));
}

TEST_CASE("reference F82-tint: never negative, even for a black F0 with no tint") {
    for (const double mu : {0.0, 0.1, 0.25, 0.5, 1.0}) {
        CHECK(fresnelF82(0.0, 0.0, mu) >= 0.0);
    }
    CHECK(fresnelF82(0.0, 0.0, 0.25) == 0.0); // the unclamped curve is -0.126 there
}

TEST_CASE("reference F82-tint: reduces to Schlick, meets its tint at 82 degrees, and averages in closed form") {
    for (const double f0 : {0.04, 0.5, 0.95, 1.0}) {
        for (const double tint : {0.0, 0.4, 1.0}) {
            CAPTURE(f0);
            CAPTURE(tint);
            CHECK(fresnelF82(f0, tint, 1.0) == doctest::Approx(f0).epsilon(1e-14));
            CHECK(fresnelF82(f0, tint, 0.0) == doctest::Approx(1.0).epsilon(1e-14));
            CHECK(fresnelF82(f0, tint, 1.0 / 7.0) ==
                  doctest::Approx(tint * fresnelSchlick(f0, 1.0 / 7.0)).epsilon(1e-12));
            if (tint == 1.0) {
                CHECK(fresnelF82(f0, tint, 0.3) == doctest::Approx(fresnelSchlick(f0, 0.3)).epsilon(1e-14));
            }
            // The closed form is the unclamped curve's average; where the curve dips below 0 it's lower than the
            // clamped curve's, as the compensation's energy bound needs.
            const auto unclamped = [&](double mu) {
                return fresnelSchlick(f0, mu) -
                       (mu * std::pow(1.0 - mu, 6.0) * (1.0 - tint) * fresnelSchlick(f0, 1.0 / 7.0) /
                        ((1.0 / 7.0) * std::pow(6.0 / 7.0, 6.0)));
            };
            const double average = integrate([&](double mu) { return 2.0 * unclamped(mu) * mu; }, 0.0, 1.0, 1e-13);
            CHECK(fresnelF82Average(f0, tint) == doctest::Approx(std::max(average, 0.0)).epsilon(1e-10));
            const double clampedAverage =
                integrate([&](double mu) { return 2.0 * fresnelF82(f0, tint, mu) * mu; }, 0.0, 1.0, 1e-13);
            CHECK(fresnelF82Average(f0, tint) <= clampedAverage + 1e-12);
        }
    }
}
