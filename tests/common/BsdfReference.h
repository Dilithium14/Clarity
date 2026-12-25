#pragma once

// An independent double-precision reference for the BSDF building blocks (the design notes, "Tests"),
// written from the papers separately from the Slang library, so a consistent mistake there can't hide behind its own
// lookup tables. Directions are unit vectors in the local shading frame, z up. Isotropic GGX only.

#include <functional>

namespace vcpt::test::reference {

struct Direction {
    double x = 0.0;
    double y = 0.0;
    double z = 1.0;
};

// GGX (Trowbridge-Reitz) normal distribution: D(m) = 1 / (π α² cos⁴θ (1 + tan²θ / α²)²), zero below the horizon.
// Source: Walter, Marschner, Li and Torrance, "Microfacet Models for Refraction through Rough Surfaces", EGSR 2007;
// pbrt-v4, TrowbridgeReitzDistribution::D.
double ggxD(const Direction& m, double alpha);

// Smith's Λ for GGX, (√(1 + α² tan²θ) − 1) / 2, and the masking terms built on it: G1 = 1 / (1 + Λ), and the
// height-correlated G2 = 1 / (1 + Λ(wo) + Λ(wi)).
// Source: Heitz, "Understanding the Masking-Shadowing Function in Microfacet-Based BRDFs", JCGT 3(2), 2014;
// pbrt-v4, TrowbridgeReitzDistribution::Lambda, G1 and G.
double ggxLambda(const Direction& w, double alpha);
double ggxG1(const Direction& w, double alpha);
double ggxG2(const Direction& wo, const Direction& wi, double alpha);

// Exact unpolarized dielectric Fresnel reflectance for incidence cosine `cosThetaI` and relative IOR `eta` (transmitted
// side over incident side); 1 under total internal reflection.
// Source: pbrt-v4, FrDielectric; Born and Wolf, "Principles of Optics", section 1.5.
double fresnelDielectric(double cosThetaI, double eta);

// A rough dielectric interface (M10 step 2): single-scattering GGX reflection and transmission for radiance, wi toward
// the light and wo toward the viewer, either side of the interface (z > 0 outside), `eta` inside over outside. Written
// from Walter et al.'s equations with the IOR on each direction's own side: the transmission is
// |wi·h||wo·h| η_o² (1 − F) G D / (|cos θi||cos θo| (η_i wi·h + η_o wo·h)²) with h = −(η_i wi + η_o wo) normalized,
// the reflection F G D / (4 |cos θi||cos θo|) with h = wi + wo normalized; h is faced outside, and a microfacet either
// direction sees from behind gives 0.
// Source: Walter, Marschner, Li and Torrance, "Microfacet Models for Refraction through Rough Surfaces", EGSR 2007,
// eqs. 16, 20 and 21.
double roughDielectric(const Direction& wi, const Direction& wo, double alpha, double eta);

// Schlick's approximation, and OpenPBR's F82-tint metal Fresnel, clamped at 0 (a dark F0 with a low tint goes
// negative), with the cosine-weighted average 2∫F(μ)μ dμ of the unclamped curve in closed form, clamped at 0:
// 2∫μ(1 − μ)⁵ dμ = 1/21 and 2∫μ²(1 − μ)⁶ dμ = 1/126.
// Source: OpenPBR Surface specification, "Metal" (after Kutz, Hasan and Edmondson, "Novel Aspects of the Adobe
// Standard Material", 2021, and Hoffman, "Fresnel Equations Considered Harmful", 2019).
double fresnelSchlick(double f0, double mu);
double fresnelF82(double f0, double tint, double mu);
double fresnelF82Average(double f0, double tint);

// Adaptive Simpson integration of f over [a, b] to absolute tolerance `epsilon`.
// Source: Lyness, "Notes on the Adaptive Simpson Quadrature Routine", JACM 16(3), 1969.
double integrate(const std::function<double(double)>& f, double a, double b, double epsilon);

} // namespace vcpt::test::reference
