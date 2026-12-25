// The BSDF (plan: Materials and BSDF library; the design notes, "The BSDF"): the one implementation the
// reference mode, the real-time mode and the tests share. A metal-roughness subset of OpenPBR: metal (GGX with F82-tint)
// mixed by metallic with a dielectric specular layer (GGX with exact Fresnel, times the specular weight) over a
// Lambertian base, both specular lobes with Kulla-Conty compensation, the base layered with Kelemen's reciprocal form.
// With a clear coat (addCoat; M10 step 6, decision 0238), a GGX layer of IOR 1.5 about a normal of its own over all of
// that, which is scaled by 1 − weight F(V · Nc) (KHR_materials_clearcoat).
// With sheen (addSheen; M10 step 5, decision 0192), a fiber layer on top of all of it (bsdf.Sheen), and everything
// below scaled by 1 − max(sheen color) R(μo), as Cycles' Principled BSDF layers it (OpenPBR 1.1, eq. 81).
// Directions are in the local shading frame (z up) and point away from the surface: wo toward the viewer, wi toward the
// light. Either below the shading frame's horizon gives zero; rejecting directions below the geometric surface is the
// caller's job (plan: Normal mapping).

import bsdf.Frame;
import bsdf.Fresnel;
import bsdf.Ggx;
import bsdf.Microfacet;
import bsdf.Sheen;
import bsdf.SpreadCosine;
import bsdf.Tables;
import core.Constants;

// Whether this pipeline carries the sheen layer's code (per-scene variants, the design notes,
// step 5). On by default, so every pass shades sheen correctly; a pass built for a scene without sheen links it off
// (rhi::ShaderDesc::constants) and the layer folds away, which its code costs even where no material has sheen
// (decision 0198).
// Source: the Slang user guide, "Link-time specialization".
extern static const bool kSceneSheen = true;

// Whether this pipeline carries the material layers' code (GpuMaterialLayers: KHR_materials_anisotropy and KHR_materials_clearcoat; the design notes, step 6), as kSceneSheen: off, the lobe is isotropic, its second alpha is never read, and there is no coat.
// The renderer picks a pass's pipeline without it where no loaded material has a layer (renderer::LayeredPipeline).
extern static const bool kSceneLayers = true;

// StandardBsdf::coatAlpha of a smooth coat whose reflection is another estimator's (separateCoat).
static const float kCoatSeparate = -1.0;

#include "shared/BsdfValidation.h"

// A sampled direction: its weight is f cos θi / pdf, with pdf the density of the whole BSDF's sampling (every lobe's
// density times its selection probability), never just the chosen lobe's.
// A sampled direction with its weight f cos / p. A delta sample (a smooth surface's mirror direction: decision 0096)
// has no density: pdf is 0, `delta` is set, and the weight is the lobe's reflectance over its probability. Estimators
// weigh the emission a delta sample finds at MIS weight 1, since no light strategy can produce it.
struct BsdfSample {
    float3 wi;
    float3 weight;
    float pdf;
    bool valid;
    bool delta;
};

interface IBsdf {
    // f(wi, wo), without the cosine.
    float3 eval(float3 wi, float3 wo);
    // The solid-angle density of sample(wo, ·) producing wi.
    float pdf(float3 wi, float3 wo);
    // u.x picks the lobe, u.yz the direction.
    BsdfSample sample(float3 wo, float3 u);
};

// f split by lobe for demodulation (plan: Real-time frame pipeline, passes 7 and 10): the diffuse base, and every
// specular lobe (the dielectric layer and the metal) together. eval is their sum.
struct BsdfLobes {
    float3 diffuse;
    float3 specular;
};

// The terms of the BSDF that depend on the view direction wo alone (StandardBsdf::outgoing).
struct BsdfOutgoing {
    float3 wo;
    float energyOut;             // E(μo): single-scattering GGX's albedo with F = 1
    float energyAverage;         // E_avg
    float3 metalMultipleFresnel; // the metal's Kulla-Conty Fresnel factor
    float dielectricMultiple;    // the dielectric's Kulla-Conty Fresnel factor
    float specularOut;           // the dielectric layer's albedo at μo, before the specular weight
    float layerAverage;          // its average, times the specular weight
    float singleProbability;     // the chance sample() picks the single-scattering lobes
    SpreadCosineTerms spread;    // the diffuse fit's terms for the BSDF's normalSpread, where it is above 0
    // The sheen layer (addSheen): its albedo at wo, and the chance sample() picks it (0 without sheen, or where the
    // table holds none). Two floats: every pass that builds a surface carries this, and the lobe's coefficients
    // (sheenLobeAt reads them again) took four of those passes up a register tier.
    float sheenAlbedo;
    float sheenProbability;
    // The clear coat (addCoat): the light it reflects at wo, weight times Fresnel, which everything below loses; its
    // lobe's energy at wo, by which the lobe is divided so it reflects exactly that; and the chance sample() picks it
    // among it and what's below (all 0 without a coat).
    float coatShare;
    float coatEnergy;
    float coatProbability;
};

// Each lobe's directional albedo at wo, what the real-time mode demodulates by and M8's remodulation multiplies back.
struct BsdfAlbedos {
    float3 diffuse;
    float3 specular;
};

// Rec. 709 luminance, for weighing colored lobes against each other.
float luminance(float3 c) {
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

// Kulla-Conty's Fresnel factor for the multiple-scattering lobe, with the appendix's correction (the sum starts at
// k = 1, normalized): F_avg² E_avg / (1 − F_avg (1 − E_avg)).
// Source: Kulla and Conty, "Revisiting Physically Based Shading at Imageworks", SIGGRAPH 2017 course notes, appendix.
float3 multipleScatteringFresnel(float3 fresnelAverage, float energyAverage) {
    return fresnelAverage * fresnelAverage * energyAverage / (1.0 - fresnelAverage * (1.0 - energyAverage));
}

// Kulla and Conty's energy compensation lobe without its Fresnel factor: (1 − E(μo))(1 − E(μi)) / (π (1 − E_avg)).
// Its albedo is exactly 1 − E(μo) when E_avg is the integral of the interpolated E (decision 0014).
// Source: Kulla and Conty 2017, after Kelemen and Szirmay-Kalos, "A Microfacet Based Coupled Specular-Matte BRDF Model
// with Importance Sampling", Eurographics 2001.
float compensation(float energyOut, float energyIn, float energyAverage) {
    return (1.0 - energyOut) * (1.0 - energyIn) / (kPi * max(1.0 - energyAverage, 1e-6));
}

// The single-scattering GGX reflection lobe with the separable masking-shadowing term G1(wo) G1(wi), as Mitsuba 3's
// roughconductor: for the cross-validation renders only (VCPT_BSDF_VALIDATION_SEPARABLE_MASKING). It lives here, not in
// bsdf.Microfacet, whose source the tables' hash covers.
// Source: Walter, Marschner, Li and Torrance 2007, eq. 23 (the separable Smith form); Mitsuba 3, MicrofacetDistribution::G.
float ggxReflectionSeparable(float3 wo, float3 wi, float2 alpha) {
    if (wo.z <= 0.0 || wi.z <= 0.0) {
        return 0.0;
    }
    const float3 h = normalizeOr(wo + wi, float3(0.0, 0.0, 1.0));
    return ggxD(h, alpha) * ggxG1(wo, alpha) * ggxG1(wi, alpha) / (4.0 * wo.z * wi.z);
}

struct StandardBsdf : IBsdf {
    float3 baseColor;      // diffuse albedo for the dielectric, F0 for the metal
    float metallic;
    // GGX α, floored at kMinAlpha: an anisotropic lobe's larger one, along the frame's x (stretch), so a test that asks
    // whether the surface is a near-mirror asks it of the lobe's widest direction.
    float alpha;
    float alphaAcross;     // the α along the frame's y (kSceneLayers; read through alphas)
    // Smooth (raw α below kSmoothAlpha; decision 0096): the single-scattering lobes, the metal and the dielectric
    // layer, are one delta in the mirror direction, which eval and pdf leave out and sample returns as a delta sample;
    // no multiple scattering (E = 1 at α → 0). The diffuse base is unchanged.
    bool smooth;
    float eta;             // IOR, clamped into the tables' range (decision 0015)
    float specularWeight;  // scales the whole dielectric specular lobe (KHR_materials_specular)
    float3 f82Tint;        // the metal's edge tint
    // Bits 0 to 2: VCPT_BSDF_VALIDATION_* (zero except in cross-validation renders; validation() and setValidation).
    // Bits 3 to 23: the sheen layer's color as three 7-bit unorms (red lowest), bits 24 to 31 its roughness (the LTC
    // table's α) as an 8-bit unorm (addSheen); zero for none. One word: the sheen in a register of its own took the
    // indirect path's continuation from 168 registers to 255, and in a float3 and a float four more passes up a tier.
    uint bits;
    // The clear coat (kSceneLayers; addCoat): its weight (0: none), its α (0 for a smooth coat, a delta lobe;
    // kCoatSeparate for one whose reflection separateCoat took out), and its
    // normal in the BSDF's frame, whose z is the base's.
    float coatWeight;
    float coatAlpha;
    float3 coatNormal;
    // A normal map mip texel's spread, s = sqrt(1 - r) (spreadNormals): 0, or the diffuse lobe convolved with it
    float normalSpread;
    GpuBsdfTables tables;

    // The parameters of plan's Material parameters, clamped where the model needs it.
    static StandardBsdf create(GpuBsdfTables tables, float3 baseColor, float metallic, float roughness, float ior,
                               float specularWeight, float3 f82Tint) {
        StandardBsdf bsdf;
        bsdf.baseColor = saturate(baseColor);
        bsdf.metallic = saturate(metallic);
        bsdf.alpha = alphaFromRoughness(saturate(roughness));
        bsdf.alphaAcross = bsdf.alpha;
        bsdf.smooth = smoothFromRoughness(saturate(roughness));
        bsdf.eta = clamp(ior, tables.etaMin, tables.etaMax);
        bsdf.specularWeight = saturate(specularWeight);
        bsdf.f82Tint = saturate(f82Tint);
        bsdf.bits = 0;
        bsdf.coatWeight = 0.0;
        bsdf.coatAlpha = 0.0;
        bsdf.coatNormal = float3(0.0, 0.0, 1.0);
        bsdf.normalSpread = 0.0;
        bsdf.tables = tables;
        return bsdf;
    }

    // Stretches the specular lobes along the frame's x (KHR_materials_anisotropy): α_x = mix(α, 1, strength²), α_y = α.
    // The caller turns the frame's x to the material's direction. Strength 0 changes nothing. A stretched lobe is never
    // a delta, whatever its roughness: its α_x is above kSmoothAlpha from a strength of about 0.03.
    // Source: Khronos, KHR_materials_anisotropy, "Implementation" (alphaRoughness along t and b).
    [mutating]
    void stretch(float strength) {
        if (!kSceneLayers || !(strength > 0.0)) {
            return;
        }
        const float s = saturate(strength);
        alpha = lerp(alpha, 1.0, s * s); // core.Scene's stretchedAlpha
        smooth = smooth && alpha < kSmoothAlpha;
    }

    // The specular lobes' α along the frame's x and y.
    float2 alphas() {
        return float2(alpha, kSceneLayers ? alphaAcross : alpha);
    }

    // The lobes' narrower α: what asks whether a surface is rough enough that the light it reflects hardly depends on
    // where it's seen from (ReSTIR GI's reuse across receivers, the radiance cache's cells). Metal brushed along x
    // mirrors across it, however wide the lobe is along it, and a coat over rough paint mirrors all around. `alpha` is the larger one, for the near-mirror tests.
    float narrowAlpha() {
        return coatReflects() ? min(alphas().y, coatAlpha) : alphas().y;
    }

    // The α that says whether some lobe is a near-mirror's: a coat's where it is the sharper, over the base's larger one
    // (metal brushed into a streak is no mirror). ReSTIR GI can't follow such a lobe's reflection, nor hold a smooth
    // coat's delta, so its pixels keep their path's light, as a polished dielectric's.
    float mirrorAlpha() {
        return coatReflects() ? min(alpha, coatAlpha) : alpha;
    }

    // The lobes' α as one number for the denoiser's stops (decision 0236): the geometric mean of a stretched lobe's two.
    // The narrower one kept twice the noise on brushed metal, the larger one blurred its highlights.
    float meanAlpha() {
        return stretched() ? sqrt(alpha * alphaAcross) : alpha;
    }

    bool stretched() {
        return kSceneLayers && alpha != alphaAcross;
    }

    // E(w) and E_avg: single-scattering GGX's albedo with F = 1, from the table in two α where the lobe is stretched.
    float energy(float3 w) {
        return stretched() ? tableEnergyAnisotropic(tables, w, alphas()) : tableEnergy(tables, w.z, alpha);
    }

    float energyAverage() {
        return stretched() ? tableEnergyAnisotropicAverage(tables, alphas()) : tableEnergyAverage(tables, alpha);
    }

    // The dielectric layer's albedo in direction w, before the specular weight: the table's, or for a stretched lobe an
    // estimate from it. Its Fresnel factor averaged over the lobe is the isotropic table's at the roughness projected on
    // w's azimuth, √(α_x² cos²φ + α_y² sin²φ) (which half vectors w sees is the masking's doing, and Smith's masking
    // depends on that roughness alone); its energy is the stretched lobe's own. One isotropic α for every direction
    // reflected up to 1.47 times the light received across the brush, and the projected one alone lost up to a third.
    // A metal has no such layer, and skips the reads.
    // Source: Heitz, "Understanding the Masking-Shadowing Function in Microfacet-Based BRDFs", JCGT 3(2), 2014,
    // section 5.3 (the roughness projected on the outgoing direction); the rest is this file's own approximation,
    // measured by the furnace tests.
    float layerAlbedo(float3 w) {
        if (!stretched()) {
            return tableSpecular(tables, w.z, alpha, eta);
        }
        if (metallic >= 1.0) {
            return 0.0;
        }
        const float2 scaled = w.xy * alphas();
        const float sin2 = dot(w.xy, w.xy);
        const float projected = sin2 > 0.0 ? sqrt(dot(scaled, scaled) / sin2) : layerAlphaAverage();
        const float fresnelAverage = tableFresnelAverage(tables, eta);
        const float isotropic = tableEnergy(tables, w.z, projected);
        const float isotropicMultiple =
            multipleScatteringFresnel(float3(fresnelAverage), tableEnergyAverage(tables, projected)).x;
        const float fresnel =
            saturate((tableSpecular(tables, w.z, projected, eta) - isotropicMultiple * (1.0 - isotropic)) /
                     max(isotropic, 1e-4));
        const float own = energy(w);
        return fresnel * own + multipleScatteringFresnel(float3(fresnelAverage), energyAverage()).x * (1.0 - own);
    }

    // A stretched lobe's root mean square α over the azimuth, for the layer's average over every direction.
    float layerAlphaAverage() {
        return stretched() ? sqrt(0.5 * (alpha * alpha + alphaAcross * alphaAcross)) : alpha;
    }

    // A clear coat over the lobes (KHR_materials_clearcoat): `normal` unit in the BSDF's frame. Weight 0 adds nothing.
    [mutating]
    void addCoat(float weight, float roughness, float3 normal) {
        if (!kSceneLayers) {
            return;
        }
        coatWeight = saturate(weight);
        coatAlpha = smoothFromRoughness(saturate(roughness)) ? 0.0 : alphaFromRoughness(saturate(roughness));
        coatNormal = normal;
    }

    bool hasCoat() {
        return kSceneLayers && coatWeight > 0.0;
    }

    // Whether the coat's reflection is part of this BSDF: not where separateCoat left it to another estimator.
    bool coatReflects() {
        return hasCoat() && coatAlpha >= 0.0;
    }

    // A smooth coat's delta left out of the BSDF, which keeps only the share of light the coat takes from the lobes
    // below: the real-time mode traces that reflection at every pixel instead (RestirParams::coatLayer, decision 0238).
    // A rough coat stays as it is.
    [mutating]
    void separateCoat() {
        if (hasCoat() && coatAlpha == 0.0) {
            coatAlpha = kCoatSeparate;
        }
    }

    bool coatSeparated() {
        return hasCoat() && coatAlpha < 0.0;
    }

    // Whether the coat is a mirror, its reflection separated or not.
    bool coatSmooth() {
        return hasCoat() && coatAlpha <= 0.0;
    }

    // A smooth coat's reflection toward `wo`: its direction, and its weight (Fresnel's times the coat's, under any
    // sheen); 0 below the coat's horizon.
    float coatMirror(BsdfOutgoing view, out float3 wi) {
        const float3 woCoat = toCoat(view.wo);
        const float3 x = coatTangent();
        wi = -woCoat.x * x - woCoat.y * cross(coatNormal, x) + woCoat.z * coatNormal;
        return woCoat.z > 0.0 ? view.coatShare * sheenScale(view) : 0.0;
    }

    // A direction in the coat's frame, whose z is the coat's normal.
    float3 toCoat(float3 w) {
        const float3 x = coatTangent();
        return float3(dot(w, x), dot(w, cross(coatNormal, x)), dot(w, coatNormal));
    }

    // Some unit vector perpendicular to the coat's normal, which is never near -z (it faces the viewer, as the base's).
    // Source: Duff et al., "Building an Orthonormal Basis, Revisited", JCGT 6(1), 2017 (for z above -1).
    float3 coatTangent() {
        const float a = -1.0 / (1.0 + max(coatNormal.z, -0.99));
        return float3(1.0 + coatNormal.x * coatNormal.x * a, coatNormal.x * coatNormal.y * a, -coatNormal.x);
    }

    // The coat's view terms (BsdfOutgoing's), `below` the estimated luminance of what's under it. Schlick's Fresnel at
    // the view's angle about the coat's normal, f0 = 0.04 (IOR 1.5). The weight depends on the view alone, so the BSDF
    // isn't reciprocal; the light below isn't dimmed again on its way in, as in the extension.
    // Source: Khronos, KHR_materials_clearcoat, "Layering" and "Implementation".
    void coatTerms(inout BsdfOutgoing view, float below) {
        view.coatShare = 0.0;
        view.coatEnergy = 1.0;
        view.coatProbability = 0.0;
        if (!hasCoat()) {
            return;
        }
        const float mu = dot(view.wo, coatNormal);
        if (!(mu > 0.0)) {
            return;
        }
        const float grazing = saturate(1.0 - mu);
        const float grazing2 = grazing * grazing;
        view.coatShare = coatWeight * (0.04 + 0.96 * grazing2 * grazing2 * grazing);
        if (!coatReflects()) {
            return; // its light is another estimator's: never sampled here
        }
        view.coatEnergy = coatAlpha > 0.0 ? tableEnergy(tables, saturate(mu), coatAlpha) : 1.0;
        const float total = view.coatShare + (1.0 - view.coatShare) * below;
        view.coatProbability = view.coatShare / total;
    }

    // The coat's lobe alone, its Fresnel and weight left out: GGX about its normal, divided by its energy at wo, so it
    // reflects exactly the share of light the layers below lose. 0 for a smooth coat's delta. Its cosine is about the
    // coat's normal, and the callers multiply by the base's, so it carries the ratio.
    float coatLobe(float3 wi, BsdfOutgoing view) {
        if (!(coatAlpha > 0.0)) {
            return 0.0;
        }
        const float3 wiCoat = toCoat(wi);
        return ggxReflection(toCoat(view.wo), wiCoat, float2(coatAlpha)) * max(wiCoat.z, 0.0) /
               (view.coatEnergy * max(wi.z, 1e-4));
    }

    // The coat over lobes evaluated below it, its own joining the specular one.
    BsdfLobes withCoat(BsdfLobes lobes, float3 wi, BsdfOutgoing view) {
        if (hasCoat() && view.coatShare > 0.0) {
            lobes.diffuse *= 1.0 - view.coatShare;
            lobes.specular = (1.0 - view.coatShare) * lobes.specular + view.coatShare * coatLobe(wi, view);
        }
        return lobes;
    }

    // A sheen layer over the BSDF (KHR_materials_sheen: its color and roughness; bsdf.Sheen). Black adds nothing.
    [mutating]
    void addSheen(float3 color, float roughness) {
        const uint3 c = uint3(round(saturate(color) * 127.0));
        const uint r = uint(round(saturate(roughness) * 255.0));
        bits = (bits & 7u) | (c.x << 3) | (c.y << 10) | (c.z << 17) | (r << 24);
    }

    bool hasSheen() {
        return kSceneSheen && (bits & 0xFFFFF8u) != 0;
    }

    float3 sheenColor() {
        if (!kSceneSheen) {
            return float3(0.0);
        }
        return float3(float((bits >> 3) & 127u), float((bits >> 10) & 127u), float((bits >> 17) & 127u)) / 127.0;
    }

    float sheenAlpha() {
        return clamp(float(bits >> 24) / 255.0, 1e-3, 1.0);
    }

    uint validation() {
        return bits & 7u;
    }

    [mutating]
    void setValidation(uint validation) {
        bits = (bits & ~7u) | (validation & 7u);
    }

    // The sheen lobe at outgoing()'s view (its coefficients read again).
    SheenLobe sheenLobeAt(BsdfOutgoing view) {
        return sheenLobe(tables, view.wo, sheenAlpha());
    }

    // The scale of everything below the sheen: 1 − max(color) R(μo), 1 without it.
    float sheenScale(BsdfOutgoing view) {
        return saturate(1.0 - sheenMaxChannel(sheenColor()) * view.sheenAlbedo);
    }

    // A normal map mip whose texel's normals spread (the design notes, step 1): they form a von
    // Mises-Fisher lobe about the shading normal of mean length r, given as the cooker's s = sqrt(1 - r) (0: no spread,
    // nothing changes), of concentration κ ≈ (3r − r³) / (1 − r²). The BSDF is convolved with that lobe:
    // - diffuse: the clamped cosine convolved with it, g(μi, s) (bsdf.SpreadCosine, a closed-form fit), in place of μi:
    //   about r μi for light near the normal and more at grazing light, its integral over the sphere unchanged, so
    //   light from all around shades as before. The lobe's value is g / μi, with μi floored at kSpreadCosineFloor;
    // - specular: α² + min(1 / (2κ), 0.04), the lobe widened by the normals' slope variance. A smooth surface stays a
    //   delta: what owns its light (invariant 1) doesn't change with distance.
    // Sources: Han, Sun, Ramamoorthi and Grinspun, "Frequency Domain Normal Map Filtering", SIGGRAPH 2007 (the
    // convolution, eq. 16 and algorithm 1's κ after Banerjee et al. 2005); Karis, "Normal filtering using vMF (part 3)",
    // 2018, correcting Neubelt and Pettineo, "Crafting a Next-Gen Material Pipeline for The Order: 1886", SIGGRAPH 2013;
    // Google Filament, tools/roughness-prefilter (the same widening and its 0.04 cap).
    [mutating]
    void spreadNormals(float s) {
        if (!(s > 0.0)) {
            return;
        }
        normalSpread = min(s, 1.0);
        if (!smooth) {
            const float spread2 = min(0.5 / spreadConcentration(normalSpread), 0.04);
            alpha = sqrt(alpha * alpha + spread2);
            if (kSceneLayers) {
                alphaAcross = sqrt(alphaAcross * alphaAcross + spread2);
            }
        }
    }

    // The terms of eval, pdf and the lobe choice that depend on wo alone: a caller that evaluates many directions
    // against one view (ReSTIR's candidates) computes them once, which leaves two table lookups per direction. The
    // wo-only overloads below compute them on the spot, with the same arithmetic.
    BsdfOutgoing outgoing(float3 wo) {
        BsdfOutgoing result;
        result.wo = wo;
        result.energyOut = energy(wo);
        result.energyAverage = energyAverage();
        result.metalMultipleFresnel =
            multipleScatteringFresnel(fresnelF82Average(baseColor, f82Tint), result.energyAverage);
        result.dielectricMultiple =
            multipleScatteringFresnel(float3(tableFresnelAverage(tables, eta)), result.energyAverage).x;
        result.specularOut = layerAlbedo(wo);
        result.layerAverage = specularWeight * tableSpecularAverage(tables, layerAlphaAverage(), eta);

        // The probability of sampling the single-scattering lobes (by visible normals); every other component samples
        // the cosine hemisphere. Each lobe's share is its estimated albedo at wo (plan: Sampling, "Lobe selection").
        const float missing = smooth ? 0.0 : 1.0 - result.energyOut;
        // F82 at μo can clamp to 0 where the lobe still reflects at other angles (a dark F0 with a low tint): floor the
        // estimate with the average, so the visible-normal lobe always gets samples (variance only; the PDF is summed).
        const float3 metalFresnel =
            max(fresnelF82(baseColor, f82Tint, wo.z), fresnelF82Average(baseColor, f82Tint));
        const float metalSingle = metallic * luminance(metalFresnel) * result.energyOut;
        const float metalMultiple = metallic * luminance(result.metalMultipleFresnel) * missing;
        const float dielectricMultiple = result.dielectricMultiple * missing;
        const float dielectricSingle = max(result.specularOut - dielectricMultiple, 0.0);
        const float dielectric = (1.0 - metallic) * specularWeight;
        const float diffuse = (1.0 - metallic) * (1.0 - specularWeight * result.specularOut) * luminance(baseColor);
        const float single = metalSingle + dielectric * dielectricSingle;
        const float total = single + metalMultiple + dielectric * dielectricMultiple + diffuse;
        // Nothing to reflect (a black base, no specular): sample like the single-scattering lobes anyway.
        result.singleProbability = total > 0.0 ? single / total : 1.0;
        result.spread = normalSpread > 0.0 ? spreadCosineTerms(normalSpread) : noSpreadCosineTerms();
        coatTerms(result, total);
        // The sheen on top: its share of the lobe choice is its albedo against everything's below it, scaled.
        result.sheenAlbedo = 0.0;
        result.sheenProbability = 0.0;
        if (hasSheen() && wo.z > 0.0) {
            result.sheenAlbedo = tableSheenAlbedo(tables, wo.z, sheenAlpha(), kSheenMinimum);
            if (result.sheenAlbedo > 0.0) {
                const float sheen = luminance(sheenColor()) * result.sheenAlbedo;
                const float below = sheenScale(result) * (result.coatShare + (1.0 - result.coatShare) * total);
                result.sheenProbability = sheen + below > 0.0 ? sheen / (sheen + below) : 1.0;
            }
        }
        return result;
    }

    float3 eval(float3 wi, float3 wo) {
        const BsdfLobes lobes = evalLobes(wi, outgoing(wo));
        return lobes.diffuse + lobes.specular;
    }

    BsdfLobes evalLobes(float3 wi, float3 wo) {
        return evalLobes(wi, outgoing(wo));
    }

    BsdfLobes evalLobes(float3 wi, BsdfOutgoing view) {
        if (view.wo.z <= 0.0 || wi.z <= 0.0) {
            return noLobes();
        }
        return withSheen(withCoat(evalLobes(wi, view, energy(wi), specularWeight * layerAlbedo(wi)), wi, view), wi,
                         view);
    }

    // An approximation of evalLobes for ReSTIR's target function: the incoming direction's two table lookups (the
    // single-scattering albedo E(μi) and the dielectric layer's albedo at μi) take the outgoing direction's values,
    // which `view` holds, so a direction costs no table lookup and far fewer registers. Every lobe keeps its exact
    // microfacet and Fresnel terms; only the energy compensation and the base layer's coupling use μo for μi, where
    // the BSDF is symmetric in the two. Positive wherever evalLobes is (each factor 1 − E or 1 − layer is positive for
    // either direction whenever it is for wo), which keeps resampled importance sampling unbiased; never for shading.
    BsdfLobes evalLobesApproximate(float3 wi, BsdfOutgoing view) {
        if (view.wo.z <= 0.0 || wi.z <= 0.0) {
            return noLobes();
        }
        BsdfLobes lobes =
            withCoat(evalLobes(wi, view, view.energyOut, specularWeight * view.specularOut), wi, view);
        if (view.sheenProbability > 0.0) {
            // The sheen as a Lambertian lobe of its albedo: positive wherever the LTC is, without its per-direction
            // math, which cost ReSTIR DI's candidates 0.6 ms in the Backrooms even where no material had sheen.
            lobes.diffuse = sheenScale(view) * lobes.diffuse + sheenColor() * (view.sheenAlbedo * kInvPi);
            lobes.specular *= sheenScale(view);
        }
        return lobes;
    }

    // The sheen layer over lobes evaluated below it (outgoing's scale), and its own lobe, which joins the diffuse one:
    // it is broad and low-frequency (Cycles labels it diffuse), for the real-time mode's demodulation.
    BsdfLobes withSheen(BsdfLobes lobes, float3 wi, BsdfOutgoing view) {
        if (view.sheenProbability > 0.0) {
            const SheenLobe sheen = sheenLobeAt(view);
            lobes.diffuse = sheenScale(view) * lobes.diffuse + sheenColor() * (view.sheenAlbedo * sheenValue(sheen, wi));
            lobes.specular *= sheenScale(view);
        }
        return lobes;
    }

    static BsdfLobes noLobes() {
        BsdfLobes lobes;
        lobes.diffuse = float3(0.0);
        lobes.specular = float3(0.0);
        return lobes;
    }

    // f split by lobe, given the incoming direction's single-scattering albedo E(μi) and layer albedo (times the
    // specular weight). Both directions are above the horizon.
    BsdfLobes evalLobes(float3 wi, BsdfOutgoing view, float energyIn, float layerIn) {
        BsdfLobes lobes;
        const float3 wo = view.wo;
        const float2 alpha2 = alphas();
        const float single = (validation() & VCPT_BSDF_VALIDATION_SEPARABLE_MASKING) != 0
                                 ? ggxReflectionSeparable(wo, wi, alpha2)
                                 : ggxReflection(wo, wi, alpha2);
        const float cosHalf = saturate(dot(wo, normalizeOr(wo + wi, float3(0.0, 0.0, 1.0))));

        const float multiple = (validation() & VCPT_BSDF_VALIDATION_NO_COMPENSATION) != 0 || smooth
                                   ? 0.0
                                   : compensation(view.energyOut, energyIn, view.energyAverage);

        const float3 metal = fresnelF82(baseColor, f82Tint, cosHalf) * single + view.metalMultipleFresnel * multiple;
        const float specular =
            specularWeight * (fresnelDielectric(cosHalf, eta) * single + view.dielectricMultiple * multiple);

        const float layerOut = specularWeight * view.specularOut;
        float3 diffuse = baseColor * kInvPi * (1.0 - layerOut) * (1.0 - layerIn) / max(1.0 - view.layerAverage, 1e-6);
        if (normalSpread > 0.0) {
            diffuse *= spreadCosineRatio(wi.z, view.spread); // the normals' spread (spreadNormals)
        }

        lobes.diffuse = (1.0 - metallic) * diffuse;
        // A smooth surface's specular lobes are a delta, which no pair of directions evaluates (decision 0096).
        lobes.specular = smooth ? float3(0.0) : (1.0 - metallic) * specular + metallic * metal;
        return lobes;
    }

    // The sheen layer enters as a quarter of its color, not its tabulated albedo (decision 0192): demodulation divides by
    // these and remodulation multiplies them back, so any smooth positive factor is exact, and the table read here took
    // three passes up a register tier. The quarter keeps a black base under white sheen (velvet) off a zero albedo.
    // The diffuse lobe's albedo is exact: Kelemen's form integrates to baseColor (1 − layer(μo)). The specular albedo
    // is the dielectric layer's table value plus the metal's F82(μo) E(μo) + F_ms (1 − E(μo)), which takes Fresnel at
    // μo instead of averaging it over the lobe: demodulation needs a smooth positive factor that remodulation
    // multiplies back exactly, not the exact integral.
    BsdfAlbedos albedos(float3 wo) {
        BsdfAlbedos result;
        const float mu = saturate(wo.z);
        const float layer = specularWeight * layerAlbedo(float3(wo.xy, mu));
        const float energyOut = energy(wo);
        const float3 metal = fresnelF82(baseColor, f82Tint, mu) * energyOut +
                             multipleScatteringFresnel(fresnelF82Average(baseColor, f82Tint),
                                                       energyAverage()) *
                                 (1.0 - energyOut);
        result.diffuse = (1.0 - metallic) * baseColor * (1.0 - layer) + 0.25 * sheenColor();
        result.specular = (1.0 - metallic) * layer + metallic * metal;
        if (hasCoat()) {
            BsdfOutgoing view;
            view.wo = wo;
            coatTerms(view, 1.0);
            result.diffuse *= 1.0 - view.coatShare;
            result.specular =
                (1.0 - view.coatShare) * result.specular + (coatReflects() ? view.coatShare : 0.0);
        }
        return result;
    }

    float singleScatteringProbability(float3 wo) {
        return outgoing(wo).singleProbability;
    }

    float pdf(float3 wi, float3 wo) {
        return pdf(wi, outgoing(wo));
    }

    float pdf(float3 wi, BsdfOutgoing view) {
        const float3 wo = view.wo;
        if (wo.z <= 0.0 || wi.z <= 0.0) {
            return 0.0;
        }
        const float single = view.singleProbability;
        // A smooth surface's delta has no density: only the cosine lobe's share (decision 0096).
        const float lobe = smooth ? 0.0 : single * ggxBoundedReflectionPdf(wo, wi, alphas());
        float below = lobe + (1.0 - single) * wi.z * kInvPi;
        if (hasCoat() && view.coatProbability > 0.0) {
            const float coat =
                coatAlpha > 0.0 ? ggxBoundedReflectionPdf(toCoat(wo), toCoat(wi), float2(coatAlpha)) : 0.0;
            below = view.coatProbability * coat + (1.0 - view.coatProbability) * below;
        }
        return view.sheenProbability > 0.0
                   ? view.sheenProbability * sheenPdf(sheenLobeAt(view), wi) + (1.0 - view.sheenProbability) * below
                   : below;
    }

    // Whether sample() with this u.x picks a single-scattering GGX lobe of an α below `limit`: the coat's, or the base's.
    bool samplesSharply(float u, BsdfOutgoing view, float limit) {
        if (view.sheenProbability > 0.0) { // the sheen takes its share first
            if (u < view.sheenProbability) {
                return false;
            }
            u = saturate((u - view.sheenProbability) / (1.0 - view.sheenProbability));
        }
        if (hasCoat()) {
            if (u < view.coatProbability) {
                return coatAlpha < limit;
            }
            u = saturate((u - view.coatProbability) / (1.0 - view.coatProbability));
        }
        return alpha < limit && u < view.singleProbability;
    }

    BsdfSample sample(float3 wo, float3 u) {
        BsdfSample result;
        result.wi = float3(0.0, 0.0, 1.0);
        result.weight = float3(0.0);
        result.pdf = 0.0;
        result.valid = false;
        result.delta = false;
        if (wo.z <= 0.0) {
            return result;
        }
        const BsdfOutgoing view = outgoing(wo);
        // The sheen first, by its share; the rest of u.x picks among the lobes below as before.
        if (u.x < view.sheenProbability) {
            result.wi = sheenSample(sheenLobeAt(view), u.yz);
            return weighSample(result, view);
        }
        u.x = view.sheenProbability > 0.0 ? saturate((u.x - view.sheenProbability) / (1.0 - view.sheenProbability))
                                          : u.x;
        // Then the coat, by its share.
        if (hasCoat()) {
            if (u.x < view.coatProbability) {
                const float3 woCoat = toCoat(wo);
                const float3 m =
                    coatAlpha > 0.0 ? sampleGgxBoundedVisibleNormal(woCoat, float2(coatAlpha), u.yz) : float3(0.0, 0.0, 1.0);
                const float3 x = coatTangent();
                const float3 wiCoat = reflectAbout(woCoat, m);
                result.wi = wiCoat.x * x + wiCoat.y * cross(coatNormal, x) + wiCoat.z * coatNormal;
                if (coatAlpha > 0.0) {
                    // Below the coat's horizon its density is 0, whatever the base's normal says.
                    return wiCoat.z > 0.0 ? weighSample(result, view) : result;
                }
                // A smooth coat's delta, as the base's below; above the coat it may dip under the base's own normal.
                result.weight = float3(view.coatShare * sheenScale(view) /
                                       ((1.0 - view.sheenProbability) * view.coatProbability));
                result.delta = true;
                result.valid = wiCoat.z > 0.0 && all(isfinite(result.weight));
                return result;
            }
            u.x = saturate((u.x - view.coatProbability) / (1.0 - view.coatProbability));
        }
        if (smooth && u.x < view.singleProbability) {
            // The delta (decision 0096): the mirror direction, weighted by the lobes' reflectance at μo over their
            // probability. The dielectric layer's reflectance is its tabulated albedo, the one the diffuse base's
            // coupling uses, so a white material reflects exactly 1 (at the table's α floor it is Fresnel's within a
            // fraction of a percent).
            // Source: pbrt-v4, ConductorBxDF::Sample_f's specular branch (wi = (-wo.x, -wo.y, wo.z), pdf 1, flagged
            // specular; here pdf 0 and `delta`).
            result.wi = float3(-wo.x, -wo.y, wo.z);
            const float3 reflectance = metallic * fresnelF82(baseColor, f82Tint, wo.z) +
                                       (1.0 - metallic) * specularWeight * view.specularOut;
            // Chosen with probability (1 − sheen's) times single, and scaled by the sheen above it.
            result.weight = reflectance * sheenScale(view) / ((1.0 - view.sheenProbability) * view.singleProbability);
            if (hasCoat()) {
                result.weight *= (1.0 - view.coatShare) / (1.0 - view.coatProbability);
            }
            result.delta = true;
            result.valid = view.singleProbability > 0.0 && all(isfinite(result.weight));
            return result;
        }
        if (u.x < view.singleProbability) {
            // Bounded VNDF sampling (decision 0016): the spherical cap less the visible normals whose reflections
            // would leave below the horizon. 1.02 to 6.8 times less variance than the full cap in M3's measurements.
            result.wi = reflectAbout(wo, sampleGgxBoundedVisibleNormal(wo, alphas(), u.yz));
        } else {
            result.wi = sampleCosineHemisphere(u.yz);
        }
        return weighSample(result, view);
    }

    // A sampled direction's density (every lobe's) and weight f cos / p.
    BsdfSample weighSample(BsdfSample result, BsdfOutgoing view) {
        if (result.wi.z <= 0.0) {
            return result;
        }
        result.pdf = pdf(result.wi, view);
        if (!(result.pdf > 0.0) || !isfinite(result.pdf)) {
            result.pdf = 0.0;
            return result;
        }
        const BsdfLobes lobes = evalLobes(result.wi, view);
        result.weight = (lobes.diffuse + lobes.specular) * result.wi.z / result.pdf;
        result.valid = all(isfinite(result.weight));
        return result;
    }
};
