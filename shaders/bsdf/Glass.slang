// Rough glass with its energy compensation (M10 step 2, the design notes, "Energy
// compensation"): bsdf.Dielectric's single-scattering lobe plus Kulla and Conty's reflection and transmission lobes,
// which return the energy single scattering loses, split between the two sides so the transmission stays reciprocal.
// Directions as bsdf.Dielectric's: local frame, z outside, either below the horizon; values for radiance. It lives apart
// from bsdf.Dielectric so the tables, which integrate that module, don't change with it.

import bsdf.Dielectric;
import bsdf.Frame;
import bsdf.Ggx;
import bsdf.Tables;
import core.Constants;

#include "shared/BsdfValidation.h"

struct RoughGlass {
    RoughDielectric lobe;
    GpuBsdfTables tables;
    uint validation; // VCPT_BSDF_VALIDATION_* bits: zero except in cross-validation renders
    // What a crossing of the surface multiplies light by (core.Scene's glassCrossingTint, M10 step 7): white for clear
    // glass. eval, pdf and sample stay scalar, the lobe's shape alone: a caller multiplies a value by filter(wi, wo),
    // so the sampling, its density and multiple importance sampling never depend on the color.
    float3 tint;

    // IOR clamped into the tables' range, as the dielectric layer's (decision 0015).
    static RoughGlass create(GpuBsdfTables tables, float roughness, float ior) {
        RoughGlass glass;
        glass.tables = tables;
        glass.validation = 0;
        glass.tint = float3(1.0);
        glass.lobe = RoughDielectric.create(roughness, ior <= 1.0 + kIndexMatched ? 1.0
                                                                                  : clamp(ior, tables.etaMin, tables.etaMax));
        return glass;
    }

    // The tint on a pair of directions: a transmission (wi and wo on opposite sides) crosses the surface once and takes
    // it, a reflection doesn't (glTF's KHR_materials_transmission and Cycles' Principled BSDF both leave reflection
    // white). The compensation's transmission lobe crosses too, so it's tinted alike.
    float3 filter(float3 wi, float3 wo) {
        return (wi.z > 0.0) == (wo.z > 0.0) ? float3(1.0) : tint;
    }

    // E_glass at |cos θ| from w's side (0 outside, 1 inside).
    float energy(float3 w) {
        return tableGlass(tables, abs(w.z), lobe.alpha, lobe.eta, w.z > 0.0 ? 0u : 1u);
    }

    float energyAverage(uint side) {
        return tableGlassAverage(tables, lobe.alpha, lobe.eta, side);
    }

    // The share of the missing energy the compensation sends across the interface, seen from `side`. Kulla and Conty
    // choose it so the transmission lobes are reciprocal, T_out (1 − E_avg,out) = η² T_in (1 − E_avg,in) (one equation
    // in two unknowns), guessing the entering side's reflected share near F_avg(η). So T_out = 1 − F_avg(η), and T_in
    // follows from the equation: T_out / (η² q), q = (1 − E_avg,in) / (1 − E_avg,out). Inside, which loses more to
    // total internal reflection (q from 1.38 to 4.95 over the tables, η² q at least 2.69), more of the missing energy
    // reflects back than F_avg(1/η) would send, as their guess implies; T_in stays under 1, the min() only guarding it.
    // Source: Kulla and Conty, "Revisiting Physically Based Shading at Imageworks", SIGGRAPH 2017 course, slides 48
    // and 49.
    float transmittedShare(uint side) {
        const float lostOut = max(1.0 - energyAverage(0), 1e-6);
        const float lostIn = max(1.0 - energyAverage(1), 1e-6);
        const float across = lobe.eta * lobe.eta * lostIn / lostOut; // η² q
        const float outward = min(1.0 - tableFresnelAverage(tables, lobe.eta), across);
        return saturate(side == 0 ? outward : outward / across);
    }

    // The compensation, for radiance: from wo's side, (1 − E(wo)) times the share of the side wi is on, times
    // (1 − E(wi)) / (π (1 − E_avg)) of wi's side, which integrates to 1 over that hemisphere; a transmission also carries
    // (η_o / η_i)².
    // Source: Kulla and Conty 2017, slides 41 to 47 (f_msR, f_msT, entering and leaving; the errata's denominator).
    float compensation(float3 wi, float3 wo) {
        if (wi.z == 0.0 || wo.z == 0.0) {
            return 0.0;
        }
        const uint sideO = wo.z > 0.0 ? 0u : 1u;
        const uint sideI = wi.z > 0.0 ? 0u : 1u;
        const float transmitted = transmittedShare(sideO);
        const float share = sideI == sideO ? 1.0 - transmitted : transmitted;
        const float lobeShape = (1.0 - energy(wi)) / (kPi * max(1.0 - energyAverage(sideI), 1e-6));
        float value = share * (1.0 - energy(wo)) * lobeShape;
        if (sideI != sideO) {
            const float etaO = sideO == 0 ? 1.0 : lobe.eta;
            const float etaI = sideI == 0 ? 1.0 : lobe.eta;
            value *= (etaO * etaO) / (etaI * etaI);
        }
        return value;
    }

    // Without compensation (the cross-validation renders), the single-scattering lobe alone.
    bool compensated() {
        return (validation & VCPT_BSDF_VALIDATION_NO_COMPENSATION) == 0;
    }

    // The single-scattering lobe; in the cross-validation renders with the separable masking-shadowing term
    // G1(wo) G1(wi), as Mitsuba 3's roughdielectric, in place of the height-correlated G2: the lobe's value times
    // G1 G1 / G2, so bsdf.Dielectric, which the tables integrate, stays as it is.
    // Source: Walter, Marschner, Li and Torrance 2007, eq. 23 (the separable Smith form); Mitsuba 3, roughdielectric.
    float single(float3 wi, float3 wo) {
        float value = lobe.eval(wi, wo);
        if ((validation & VCPT_BSDF_VALIDATION_SEPARABLE_MASKING) != 0 && value > 0.0) {
            const float2 a = float2(lobe.alpha);
            value *= ggxG1(wo, a) * ggxG1(wi, a) / ggxG2(wo, wi, a);
        }
        return value;
    }

    float eval(float3 wi, float3 wo) {
        if (lobe.smooth) {
            return 0.0;
        }
        return single(wi, wo) + (compensated() ? compensation(wi, wo) : 0.0);
    }

    // The probability of sampling the single-scattering lobe: E(wo), or 1 without compensation.
    float singleProbability(float3 wo) {
        return compensated() ? saturate(energy(wo)) : 1.0;
    }

    // The single-scattering lobe is chosen with probability E(wo), the compensation otherwise: on wi's side with its
    // share, cosine-distributed. The density is the sum over both, as for every BSDF here.
    float pdf(float3 wi, float3 wo) {
        if (lobe.smooth || wi.z == 0.0 || wo.z == 0.0) {
            return 0.0;
        }
        const float chosen = singleProbability(wo);
        if (chosen >= 1.0) {
            return lobe.pdf(wi, wo);
        }
        const float transmitted = transmittedShare(wo.z > 0.0 ? 0u : 1u);
        const float share = sameHemisphere(wi, wo) ? 1.0 - transmitted : transmitted;
        return chosen * lobe.pdf(wi, wo) + (1.0 - chosen) * share * abs(wi.z) * kInvPi;
    }

    // u.x chooses the single-scattering lobe or the compensation, then is reused (rescaled) for the lobe's own choice;
    // u.yz the direction.
    DielectricSample sample(float3 wo, float3 u) {
        if (lobe.smooth) {
            return lobe.sample(wo, u);
        }
        DielectricSample s;
        s.valid = false;
        s.delta = false;
        s.pdf = 0.0;
        s.weight = 0.0;
        s.wi = float3(0.0, 0.0, 1.0);
        if (wo.z == 0.0) {
            return s;
        }
        const float single = singleProbability(wo);
        if (u.x < single) {
            const DielectricSample chosen = lobe.sample(wo, float3(u.x / single, u.yz));
            if (!chosen.valid) {
                return s;
            }
            s.wi = chosen.wi;
        } else {
            const float transmitted = transmittedShare(wo.z > 0.0 ? 0u : 1u);
            const float v = (u.x - single) / max(1.0 - single, 1e-6);
            const float3 w = sampleCosineHemisphere(u.yz);
            const bool across = v < transmitted;
            const bool upper = (wo.z > 0.0) != across;
            s.wi = upper ? w : float3(w.xy, -w.z);
        }
        s.pdf = pdf(s.wi, wo);
        if (!(s.pdf > 0.0)) {
            return s;
        }
        s.weight = eval(s.wi, wo) * abs(s.wi.z) / s.pdf;
        s.valid = true;
        return s;
    }
};
