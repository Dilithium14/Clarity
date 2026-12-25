// Thin glass (M10 step 3, the design notes): a slab too thin to bend or displace light, such as
// a window pane modeled as one sheet of triangles. Light either reflects in the mirror direction or passes straight
// through, the reflectance summing the bounces between the slab's two faces in closed form, so no light is lost inside
// it but the transmitted part's tint. Both parts are deltas: there is no eval or pdf for a pair of directions.
// Sources: Mitsuba 3, src/bsdfs/thindielectric.cpp (r' = 2r / (1 + r), the transmission a null interaction straight
// through); pbrt-v4, ThinDielectricBxDF::Sample_f (r' = r + t² r / (1 − r²), each branch chosen by its share).

import bsdf.Fresnel;

// The slab's reflectance and transmittance for light meeting it at `cosTheta` to its normal, from either side.
struct ThinGlassSlab {
    float reflectance;   // r' = r + t² r / (1 − r²) = 2r / (1 + r), r the one face's Fresnel reflectance
    float transmittance; // 1 − r', before the tint
};

ThinGlassSlab thinGlassSlab(float cosTheta, float eta) {
    // An index-matched slab has no interface: fresnelDielectric would read total reflection at exactly grazing light.
    const float r = eta > 1.0 ? fresnelDielectric(abs(cosTheta), eta) : 0.0;
    ThinGlassSlab slab;
    slab.reflectance = 2.0 * r / (1.0 + r);
    slab.transmittance = 1.0 - slab.reflectance;
    return slab;
}

// One sampled direction: the mirror direction or straight through, its weight after dividing by the branch's
// probability (1 for a reflection, the tint for a transmission), and that probability (what multiple importance
// sampling folds into the BSDF strategy's density past the pane: the design notes, step 3).
struct ThinGlassSample {
    float3 wi;
    float3 weight;
    float probability;
    bool reflected;
};

struct ThinGlass {
    float eta;   // the slab's IOR over the surrounding air's
    float3 tint; // what the transmitted light is multiplied by (glTF's base color under KHR_materials_transmission)

    static ThinGlass create(float ior, float3 tint) {
        ThinGlass glass;
        glass.eta = max(ior, 1.0);
        glass.tint = saturate(tint);
        return glass;
    }

    ThinGlassSlab slab(float3 wo) {
        return thinGlassSlab(wo.z, eta);
    }

    // Reflection with probability r', else transmission, by `u` in [0, 1). `wo` in the slab's frame, either side.
    ThinGlassSample sample(float3 wo, float u) {
        const ThinGlassSlab s = slab(wo);
        ThinGlassSample result;
        result.reflected = u < s.reflectance;
        if (result.reflected) {
            result.wi = float3(-wo.x, -wo.y, wo.z);
            result.weight = float3(1.0);
            result.probability = s.reflectance;
        } else {
            result.wi = -wo;
            result.weight = tint;
            result.probability = s.transmittance;
        }
        return result;
    }
};
