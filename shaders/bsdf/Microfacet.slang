// The single-scattering GGX reflection lobe, shared by the BSDF and the table generator so the tables always integrate
// exactly what the BSDF evaluates (their source hash covers this module; decision 0014).

import bsdf.Frame;
import bsdf.Ggx;

// D(h) G2(wo, wi) / (4 cos θo cos θi) with h the half vector, without Fresnel; zero unless both directions are above
// the surface.
// Source: Walter, Marschner, Li and Torrance, "Microfacet Models for Refraction through Rough Surfaces", EGSR 2007
// (the microfacet reflection BRDF); Heitz 2014 (height-correlated G2).
float ggxReflection(float3 wo, float3 wi, float2 alpha) {
    if (wo.z <= 0.0 || wi.z <= 0.0) {
        return 0.0;
    }
    const float3 h = normalizeOr(wo + wi, float3(0.0, 0.0, 1.0));
    return ggxD(h, alpha) * ggxG2(wo, wi, alpha) / (4.0 * wo.z * wi.z);
}
