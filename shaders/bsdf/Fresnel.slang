// Fresnel reflectance: exact for dielectrics, and Schlick with the F82-tint edge correction for metals, with the
// cosine-weighted averages Kulla-Conty compensation needs.

// Exact unpolarized reflectance at a dielectric interface. `cosThetaI` is the cosine to the normal on the incident
// side, `eta` the relative IOR (transmitted over incident); a negative cosine means the light arrives from the other
// side. 1 under total internal reflection.
// Source: pbrt-v4, FrDielectric; Born and Wolf, "Principles of Optics", section 1.5.
float fresnelDielectric(float cosThetaI, float eta) {
    cosThetaI = clamp(cosThetaI, -1.0, 1.0);
    if (cosThetaI < 0.0) {
        eta = 1.0 / eta;
        cosThetaI = -cosThetaI;
    }
    const float sin2ThetaT = (1.0 - cosThetaI * cosThetaI) / (eta * eta);
    if (sin2ThetaT >= 1.0) {
        return 1.0;
    }
    const float cosThetaT = sqrt(max(1.0 - sin2ThetaT, 0.0));
    const float parallel = (eta * cosThetaI - cosThetaT) / (eta * cosThetaI + cosThetaT);
    const float perpendicular = (cosThetaI - eta * cosThetaT) / (cosThetaI + eta * cosThetaT);
    return 0.5 * (parallel * parallel + perpendicular * perpendicular);
}

// (1 − μ)⁵ by multiplication.
float schlickWeight(float mu) {
    const float m = saturate(1.0 - mu);
    const float m2 = m * m;
    return m2 * m2 * m;
}

// Schlick's approximation, F0 + (1 − F0)(1 − μ)⁵.
// Source: Schlick, "An Inexpensive BRDF Model for Physically-based Rendering", Computer Graphics Forum 13(3), 1994.
float3 fresnelSchlick(float3 f0, float mu) {
    return f0 + (1.0 - f0) * schlickWeight(mu);
}

// The F82-tint model's reference cosine, about 82 degrees.
static const float kF82Mu = 1.0 / 7.0;

// The correction's scale, (F_Schlick(μ̄) − tint F_Schlick(μ̄)) / (μ̄(1 − μ̄)⁶).
float3 f82Scale(float3 f0, float3 tint) {
    const float m = 1.0 - kF82Mu;
    const float m2 = m * m;
    return (1.0 - tint) * fresnelSchlick(f0, kF82Mu) / (kF82Mu * m2 * m2 * m2);
}

// Metal Fresnel: Schlick, corrected so the reflectance at μ̄ = 1/7 is `tint` times Schlick's there:
// F82(μ) = F_Schlick(μ) − μ(1 − μ)⁶ (F_Schlick(μ̄) − tint F_Schlick(μ̄)) / (μ̄(1 − μ̄)⁶), clamped at 0. Real metals
// never reach the clamp, but a dark F0 with a low tint does: F0 = 0 and tint 0 give −0.126 at μ = 0.25.
// Source: OpenPBR Surface specification, "Metal", after Kutz, Hasan and Edmondson, "Novel Aspects of the Adobe Standard
// Material", 2021, and Hoffman, "Fresnel Equations Considered Harmful", 2019.
float3 fresnelF82(float3 f0, float3 tint, float mu) {
    mu = saturate(mu);
    const float m = 1.0 - mu;
    const float m2 = m * m;
    return max(fresnelSchlick(f0, mu) - mu * (m2 * m2 * m2) * f82Scale(f0, tint), 0.0);
}

// F82's cosine-weighted average 2∫F(μ)μ dμ, in closed form for the unclamped curve: 2∫μ(1 − μ)⁵dμ = 1/21 and
// 2∫μ²(1 − μ)⁶dμ = 1/126, clamped at 0. Where fresnelF82 clamps, the true average is higher, so this underestimates:
// Kulla-Conty's metal compensation, which uses it, then adds slightly too little energy, never too much.
float3 fresnelF82Average(float3 f0, float3 tint) {
    return max(f0 + (1.0 - f0) / 21.0 - f82Scale(f0, tint) / 126.0, 0.0);
}
