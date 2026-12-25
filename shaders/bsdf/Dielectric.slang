// A rough dielectric interface, reflecting and refracting (M10 step 2, the design notes, "Step 2:
// solid glass"): single-scattering GGX microfacets with exact Fresnel, the lobe of thick glass. Directions are in the
// local frame (z the shading normal, pointing outside), both pointing away from the surface; either may be below the
// horizon, inside the glass. `eta` is the relative IOR, inside over outside. Values are for radiance: a transmission
// scales by (η_o / η_i)², the IOR of wo's side over wi's, squared, so f(wi, wo) / η_o² = f(wo, wi) / η_i² (Veach's
// thesis, section 5.2).
// Source: Walter, Marschner, Li and Torrance, "Microfacet Models for Refraction through Rough Surfaces", EGSR 2007,
// eqs. 15 to 21; pbrt-v4, DielectricBxDF::f, PDF and Sample_f (the generalized half vector, the backfacing microfacet
// test, the choice by the microfacet's Fresnel, radiance mode's 1 / η'²).

import bsdf.Frame;
import bsdf.Fresnel;
import bsdf.Ggx;

// Below this |η − 1| the interface doesn't bend light: it passes straight through, a delta.
static const float kIndexMatched = 1e-4;

float squared(float x) {
    return x * x;
}

// The refraction of w (pointing away from the surface on its side) through the interface with normal m (on w's side
// or the other), for relative IOR eta (inside over outside, m's +z side outside): false under total internal
// reflection. `etaRatio` is η' = η_t / η_i for the crossing, the IOR of the far side over w's.
// Source: pbrt-v4, Refract.
bool refractThrough(float3 w, float3 m, float eta, out float3 refracted, out float etaRatio) {
    float cosI = dot(m, w);
    etaRatio = eta;
    if (cosI < 0.0) {
        etaRatio = 1.0 / eta;
        cosI = -cosI;
        m = -m;
    }
    const float sin2T = max(1.0 - cosI * cosI, 0.0) / (etaRatio * etaRatio);
    if (sin2T >= 1.0) {
        refracted = float3(0.0);
        return false;
    }
    const float cosT = sqrt(max(1.0 - sin2T, 0.0));
    refracted = -w / etaRatio + (cosI / etaRatio - cosT) * m;
    return true;
}

// A sampled direction, as StandardBsdf's BsdfSample (which imports this module): weight f |cos θi| / pdf; a delta
// sample has pdf 0.
struct DielectricSample {
    float3 wi;
    float weight;
    float pdf;
    bool valid;
    bool delta;
};

// The pieces eval and pdf share for a pair of directions.
struct DielectricPair {
    bool valid;      // a microfacet joins them, facing both
    bool reflection; // same side
    float3 m;        // the microfacet normal, +z side
    float etaRatio;  // η' for a transmission (wi's side over wo's, as pbrt's etap), 1 for a reflection
};

struct RoughDielectric {
    float alpha;
    float eta;
    bool smooth; // raw α below kSmoothAlpha, or index matched: deltas only (decision 0096's rule)

    static RoughDielectric create(float roughness, float ior) {
        RoughDielectric lobe;
        lobe.alpha = alphaFromRoughness(saturate(roughness));
        lobe.eta = max(ior, 1.0);
        lobe.smooth = smoothFromRoughness(saturate(roughness)) || abs(lobe.eta - 1.0) < kIndexMatched;
        return lobe;
    }

    // The generalized half vector of wi and wo (Walter et al. 2007, eq. 16), faced outside, and whether a microfacet
    // with that normal faces both directions from their own sides.
    DielectricPair pair(float3 wi, float3 wo) {
        DielectricPair p;
        p.valid = false;
        p.reflection = wi.z * wo.z > 0.0;
        p.etaRatio = 1.0;
        p.m = float3(0.0, 0.0, 1.0);
        if (wi.z == 0.0 || wo.z == 0.0) {
            return p;
        }
        if (!p.reflection) {
            p.etaRatio = wo.z > 0.0 ? eta : 1.0 / eta;
        }
        const float3 h = wi * p.etaRatio + wo;
        if (dot(h, h) <= 1e-20) {
            return p;
        }
        p.m = normalize(h);
        if (p.m.z < 0.0) {
            p.m = -p.m;
        }
        // Backfacing microfacets: each direction must see the microfacet's front from its own side.
        p.valid = dot(p.m, wi) * wi.z > 0.0 && dot(p.m, wo) * wo.z > 0.0;
        return p;
    }

    // The density of visible normals m from wo's side (pbrt's D(w, wm), with |w·m| and |cos θ|).
    float visibleNormalPdf(float3 wo, float3 m) {
        const float3 w = wo.z < 0.0 ? -wo : wo;
        return ggxVisibleNormalPdf(w, m, float2(alpha));
    }

    // f(wi, wo) for radiance, without the cosine. Smooth lobes are deltas: 0 here.
    float eval(float3 wi, float3 wo) {
        if (smooth) {
            return 0.0;
        }
        const DielectricPair p = pair(wi, wo);
        if (!p.valid) {
            return 0.0;
        }
        const float2 a = float2(alpha);
        const float fresnel = fresnelDielectric(dot(wo, p.m), eta);
        const float dg = ggxD(p.m, a) * ggxG2(wo, wi, a);
        if (p.reflection) {
            return dg * fresnel / abs(4.0 * wi.z * wo.z);
        }
        const float denominator = squared(dot(wi, p.m) + dot(wo, p.m) / p.etaRatio) * wi.z * wo.z;
        return dg * (1.0 - fresnel) * abs(dot(wi, p.m) * dot(wo, p.m) / denominator) / squared(p.etaRatio);
    }

    // The solid-angle density of sample(wo, ·) producing wi: the visible normal's density times the reflection's or
    // the refraction's Jacobian, times the probability of that choice (the microfacet's Fresnel).
    float pdf(float3 wi, float3 wo) {
        if (smooth) {
            return 0.0;
        }
        const DielectricPair p = pair(wi, wo);
        if (!p.valid) {
            return 0.0;
        }
        const float fresnel = fresnelDielectric(dot(wo, p.m), eta);
        const float normalPdf = visibleNormalPdf(wo, p.m);
        if (p.reflection) {
            return normalPdf / (4.0 * abs(dot(wo, p.m))) * fresnel;
        }
        const float jacobian = abs(dot(wi, p.m)) / squared(dot(wi, p.m) + dot(wo, p.m) / p.etaRatio);
        return normalPdf * jacobian * (1.0 - fresnel);
    }

    // u.x chooses reflection or refraction by the microfacet's Fresnel, u.yz the visible normal. The weight is
    // f |cos θi| / pdf; a smooth lobe returns a delta sample (pdf 0) whose weight is 1 for the reflection and 1 / η'²
    // for the refraction.
    DielectricSample sample(float3 wo, float3 u) {
        DielectricSample s;
        s.valid = false;
        s.delta = false;
        s.pdf = 0.0;
        s.weight = 0.0;
        s.wi = float3(0.0, 0.0, 1.0);
        if (wo.z == 0.0) {
            return s;
        }
        if (smooth) {
            const float fresnel = fresnelDielectric(wo.z, eta);
            float etaRatio = 1.0;
            if (u.x < fresnel) {
                s.wi = float3(-wo.x, -wo.y, wo.z);
                s.weight = 1.0;
            } else {
                if (!refractThrough(wo, float3(0.0, 0.0, 1.0), eta, s.wi, etaRatio)) {
                    return s;
                }
                s.weight = 1.0 / squared(etaRatio);
            }
            s.valid = true;
            s.delta = true;
            return s;
        }
        const float3 w = wo.z < 0.0 ? -wo : wo;
        const float3 m = sampleGgxVisibleNormal(w, float2(alpha), u.yz);
        const float fresnel = fresnelDielectric(dot(wo, m), eta);
        if (u.x < fresnel) {
            s.wi = reflectAbout(wo, m);
            if (!sameHemisphere(wo, s.wi)) {
                return s;
            }
        } else {
            float etaRatio;
            if (!refractThrough(wo, m, eta, s.wi, etaRatio) || sameHemisphere(wo, s.wi) || s.wi.z == 0.0) {
                return s;
            }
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

