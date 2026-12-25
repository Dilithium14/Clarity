// GGX (Trowbridge-Reitz) microfacets with Smith masking: the distribution, masking-shadowing, visible normal sampling
// and its PDFs. Anisotropic in form (alpha.x along the frame's x, alpha.y along y); M3 passes equal alphas.

import bsdf.Frame;
import core.Constants;

// The smallest α (plan: Material parameters, "Roughness"): roughness² is floored here, just above pbrt-v4's 1e-3
// smoothness cutoff, kSmoothAlpha. Below that cutoff a surface is smooth: its lobes are deltas (decision 0096), and
// the floored α is what heuristics that read a surface's roughness see.
static const float kMinAlpha = 0.002;

// Below this raw α (roughness², before the floor) a surface is smooth, a delta in the mirror direction (decision
// 0096): roughness under about 0.032, glTF's roughness 0 among them.
// Source: pbrt-v4, TrowbridgeReitzDistribution::EffectivelySmooth (max(alpha_x, alpha_y) < 1e-3).
static const float kSmoothAlpha = 1e-3;

// Perceptual roughness to α: roughness², floored at kMinAlpha.
float alphaFromRoughness(float roughness) {
    return max(roughness * roughness, kMinAlpha);
}

// Whether a perceptual roughness is smooth (kSmoothAlpha).
bool smoothFromRoughness(float roughness) {
    return roughness * roughness < kSmoothAlpha;
}

// The GGX normal distribution, 1 / (π αx αy cos⁴θ (1 + tan²θ (cos²φ/αx² + sin²φ/αy²))²), written as
// 1 / (π αx αy (x²/αx² + y²/αy² + z²)²) for a unit m: no trigonometry, no 1 − cos²θ, and finite at the floor.
// Source: Walter, Marschner, Li and Torrance, "Microfacet Models for Refraction through Rough Surfaces", EGSR 2007;
// pbrt-v4, TrowbridgeReitzDistribution::D.
float ggxD(float3 m, float2 alpha) {
    if (m.z <= 0.0) {
        return 0.0;
    }
    const float3 stretched = float3(m.x / alpha.x, m.y / alpha.y, m.z);
    const float s = dot(stretched, stretched);
    return 1.0 / (kPi * alpha.x * alpha.y * s * s);
}

// sqrt(z² + αx² x² + αy² y²): |w| after stretching by α, which Λ, G1 and G2 share.
float stretchedLength(float3 w, float2 alpha) {
    const float3 stretched = float3(w.x * alpha.x, w.y * alpha.y, w.z);
    return sqrt(dot(stretched, stretched));
}

// Smith's Λ for GGX, (√(1 + α² tan²θ) − 1) / 2 = (|w_stretched| / |z| − 1) / 2. Grazing directions (z = 0) mask
// everything: Λ is returned as a huge finite value there.
// Source: Heitz, "Understanding the Masking-Shadowing Function in Microfacet-Based BRDFs", JCGT 3(2), 2014;
// pbrt-v4, TrowbridgeReitzDistribution::Lambda.
float ggxLambda(float3 w, float2 alpha) {
    const float z = abs(w.z);
    if (z == 0.0) {
        return 1e30;
    }
    return 0.5 * (stretchedLength(w, alpha) / z - 1.0);
}

// G1 = 1 / (1 + Λ) = 2|z| / (|z| + |w_stretched|): no division by z, and exactly 0 at grazing.
float ggxG1(float3 w, float2 alpha) {
    const float z = abs(w.z);
    return 2.0 * z / (z + stretchedLength(w, alpha));
}

// The height-correlated masking-shadowing function, G2 = 1 / (1 + Λ(wo) + Λ(wi)), written as
// 2|zo||zi| / (|wo_stretched||zi| + |wi_stretched||zo|) so a grazing direction gives 0 instead of a division by zero.
// Source: Heitz 2014 (height-correlated Smith); pbrt-v4, TrowbridgeReitzDistribution::G.
float ggxG2(float3 wo, float3 wi, float2 alpha) {
    const float zo = abs(wo.z);
    const float zi = abs(wi.z);
    const float denominator = stretchedLength(wo, alpha) * zi + stretchedLength(wi, alpha) * zo;
    return denominator > 0.0 ? 2.0 * zo * zi / denominator : 0.0;
}

// A microfacet normal from the distribution of normals visible from w (w.z > 0): warp w to the hemisphere
// configuration, sample the spherical cap z in (−w.z, 1] and take the half vector with w, then warp back.
// Source: Dupuy and Benyoub, "Sampling Visible GGX Normals with Spherical Caps", HPG 2023, listings 1 and 3.
float3 sampleGgxVisibleNormal(float3 w, float2 alpha, float2 u) {
    const float3 wStd = normalize(float3(w.xy * alpha, w.z));
    const float phi = kTwoPi * u.x;
    const float z = mad(1.0 - u.y, 1.0 + wStd.z, -wStd.z);
    const float sinTheta = sqrt(saturate(1.0 - z * z));
    const float3 cap = float3(sinTheta * cos(phi), sinTheta * sin(phi), z);
    const float3 mStd = cap + wStd;
    // mStd vanishes only where the cap sample is exactly −wStd, on the cap's lower rim: return the normal there.
    return normalizeOr(float3(mStd.xy * alpha, mStd.z), float3(0.0, 0.0, 1.0));
}

// The density of visible normals from w: G1(w) max(0, w·m) D(m) / cos θ_w.
// Source: Heitz and d'Eon, "Importance Sampling Microfacet-Based BSDFs using the Distribution of Visible Normals",
// EGSR 2014; Dupuy and Benyoub 2023, eq. 1 to 4.
float ggxVisibleNormalPdf(float3 w, float3 m, float2 alpha) {
    if (w.z <= 0.0) {
        return 0.0;
    }
    return ggxG1(w, alpha) * max(dot(w, m), 0.0) * ggxD(m, alpha) / w.z;
}

// The solid-angle density of wi = reflectAbout(wo, m) when m is a visible normal from wo: the visible normal density
// times the reflection Jacobian 1 / (4 wo·m), which leaves G1(wo) D(m) / (4 cos θo).
// Source: Dupuy and Benyoub 2023, eq. 20; Walter et al. 2007 (the reflection Jacobian).
float ggxReflectionPdf(float3 wo, float3 wi, float2 alpha) {
    if (wo.z <= 0.0) {
        return 0.0;
    }
    const float3 m = normalizeOr(wo + wi, float3(0.0, 0.0, 1.0));
    if (dot(wo, m) <= 0.0) {
        return 0.0;
    }
    return ggxG1(wo, alpha) * ggxD(m, alpha) / (4.0 * wo.z);
}

// The spherical cap's lower bound for bounded VNDF sampling of a reflection from w (w.z >= 0): the cap shrinks from
// (−w_std.z, 1] to (−k w_std.z, 1]. It's a conservative bound: every reflection above the horizon stays inside the cap,
// but the region it excludes isn't a cap, so some reflections still leave below (1.2% at α = 0.3 seen at 10°, 2.4% at
// α = 0.05 seen at 88°).
// Source: Eto and Tokuyoshi, "Bounded VNDF Sampling for Smith-GGX Reflections", SIGGRAPH Asia 2023 Technical
// Communications, eqs. 5 and 6, listings 1 and 2.
float boundedCapScale(float3 w, float2 alpha) {
    const float a = saturate(min(alpha.x, alpha.y));
    const float s = 1.0 + length(w.xy);
    const float a2 = a * a;
    const float s2 = s * s;
    return (1.0 - a2) * s2 / (s2 + a2 * w.z * w.z);
}

// A visible normal from w restricted to the bounded cap (Eto and Tokuyoshi 2023, listing 1). Fewer of its
// reflections leave below the horizon than the full cap's, though some still do; the density changes, see
// ggxBoundedReflectionPdf.
float3 sampleGgxBoundedVisibleNormal(float3 w, float2 alpha, float2 u) {
    const float3 wStd = normalize(float3(w.xy * alpha, w.z));
    const float phi = kTwoPi * u.x;
    const float b = w.z > 0.0 ? boundedCapScale(w, alpha) * wStd.z : wStd.z;
    const float z = mad(1.0 - u.y, 1.0 + b, -b);
    const float sinTheta = sqrt(saturate(1.0 - z * z));
    const float3 cap = float3(sinTheta * cos(phi), sinTheta * sin(phi), z);
    const float3 mStd = cap + wStd;
    return normalizeOr(float3(mStd.xy * alpha, mStd.z), float3(0.0, 0.0, 1.0));
}

// The solid-angle density of wi = reflectAbout(wo, m) for m from sampleGgxBoundedVisibleNormal:
// D(m) / (2 (k wo.z + |wo_stretched|)) for wo.z >= 0 (Eto and Tokuyoshi 2023, listing 2, eq. 8 times the reflection
// Jacobian). Defined above the horizon only (the paper's listing omits its Heaviside there): zero for wi.z <= 0, and
// where the reflection isn't through a visible normal.
float ggxBoundedReflectionPdf(float3 wo, float3 wi, float2 alpha) {
    if (wo.z <= 0.0 || wi.z <= 0.0) {
        return 0.0;
    }
    const float3 m = normalizeOr(wo + wi, float3(0.0, 0.0, 1.0));
    if (dot(wo, m) <= 0.0) {
        return 0.0;
    }
    const float t = stretchedLength(wo, alpha);
    return ggxD(m, alpha) / (2.0 * (boundedCapScale(wo, alpha) * wo.z + t));
}
