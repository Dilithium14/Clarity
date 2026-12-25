// The BSDF table generator's kernels (decision 0014; the design notes, "The tables"), driven by
// tools/lutgen. They call the same GGX and Fresnel code the BSDF evaluates, so the tables compensate exactly that code.

import bsdf.Dielectric;
import bsdf.Fresnel;
import bsdf.Frame;
import bsdf.Ggx;
import bsdf.Microfacet;
import core.Hash;

#include "shared/BsdfTablesGenerator.h"

// The single-scattering albedo at (μ, α, η): E = ∫ f cos θi dωi with f = F(wo·m) ggxReflection(wo, wi), the lobe the
// BSDF evaluates, sampled from the visible normals: each sample adds f cos θi / pdf, which is F(wo·m) G2 / G1(wo)
// (Heitz and d'Eon 2014) up to rounding. One thread
// sums one row of a jittered strata × strata grid over the sampler's unit square; the host adds the rows, and the
// replicates' spread gives the standard error.
[shader("compute")]
[numthreads(64, 1, 1)]
void singleScattering(uint3 threadId: SV_DispatchThreadID, uniform BsdfTablesParams* params) {
    const uint threadCount = params.entryCount * params.replicates * params.strata;
    if (threadId.x >= threadCount) {
        return;
    }
    const uint row = threadId.x % params.strata;
    const uint entryIndex = threadId.x / (params.replicates * params.strata);
    const float4 entry = params.entries[entryIndex];
    const float mu = entry.x;
    const float2 alpha = float2(entry.y, entry.y);
    const float eta = entry.z;
    const float3 wo = float3(sqrt(max(1.0 - mu * mu, 0.0)), 0.0, mu);
    const float inverseStrata = 1.0 / float(params.strata);
    const uint stream = pcgHash(threadId.x ^ pcgHash(params.seed));
    float sum = 0.0;
    for (uint column = 0; column < params.strata; ++column) {
        const uint first = pcgHash(column ^ stream);
        const float2 jitter = float2(hashToUnitFloat(first), hashToUnitFloat(pcgHash(first)));
        const float2 u = (float2(column, row) + jitter) * inverseStrata;
        const float3 m = sampleGgxVisibleNormal(wo, alpha, u);
        const float3 wi = reflectAbout(wo, m);
        const float pdf = ggxReflectionPdf(wo, wi, alpha);
        if (wi.z <= 0.0 || !(pdf > 0.0)) {
            continue;
        }
        const float fresnel = eta > 0.0 ? fresnelDielectric(dot(wo, m), eta) : 1.0;
        sum += fresnel * ggxReflection(wo, wi, alpha) * wi.z / pdf;
    }
    params.sums[threadId.x] = sum;
}

// The anisotropic lobe's single-scattering albedo with F = 1 at (μ, α_x, α_y, φ), as singleScattering.
[shader("compute")]
[numthreads(64, 1, 1)]
void anisotropicScattering(uint3 threadId: SV_DispatchThreadID, uniform BsdfTablesParams* params) {
    const uint threadCount = params.entryCount * params.replicates * params.strata;
    if (threadId.x >= threadCount) {
        return;
    }
    const uint row = threadId.x % params.strata;
    const float4 entry = params.entries[threadId.x / (params.replicates * params.strata)];
    const float2 alpha = entry.yz;
    const float sinTheta = sqrt(max(1.0 - entry.x * entry.x, 0.0));
    const float3 wo = float3(sinTheta * cos(entry.w), sinTheta * sin(entry.w), entry.x);
    const float inverseStrata = 1.0 / float(params.strata);
    const uint stream = pcgHash(threadId.x ^ pcgHash(params.seed));
    float sum = 0.0;
    for (uint column = 0; column < params.strata; ++column) {
        const uint first = pcgHash(column ^ stream);
        const float2 jitter = float2(hashToUnitFloat(first), hashToUnitFloat(pcgHash(first)));
        const float2 u = (float2(column, row) + jitter) * inverseStrata;
        const float3 wi = reflectAbout(wo, sampleGgxVisibleNormal(wo, alpha, u));
        const float pdf = ggxReflectionPdf(wo, wi, alpha);
        if (wi.z > 0.0 && pdf > 0.0) {
            sum += ggxReflection(wo, wi, alpha) * wi.z / pdf;
        }
    }
    params.sums[threadId.x] = sum;
}

// The rough dielectric's single-scattering energy albedo at (μ, α, η, side): bsdf.Dielectric's own sampler, each valid
// sample adding its weight times (η_i / η_o)², so a lossless interface would give 1 (side 1: wo inside, below the
// horizon). One thread sums one row of a jittered strata × strata grid over (u.y, u.z), the reflect-or-refract choice
// u.x stratified along the row too.
[shader("compute")]
[numthreads(64, 1, 1)]
void glassScattering(uint3 threadId: SV_DispatchThreadID, uniform BsdfTablesParams* params) {
    const uint threadCount = params.entryCount * params.replicates * params.strata;
    if (threadId.x >= threadCount) {
        return;
    }
    const uint row = threadId.x % params.strata;
    const uint entryIndex = threadId.x / (params.replicates * params.strata);
    const float4 entry = params.entries[entryIndex];
    const float mu = entry.x;
    const bool inside = entry.w > 0.5;
    RoughDielectric lobe;
    lobe.alpha = entry.y;
    lobe.eta = entry.z;
    lobe.smooth = false;
    const float3 wo = float3(sqrt(max(1.0 - mu * mu, 0.0)), 0.0, inside ? -mu : mu);
    const float inverseStrata = 1.0 / float(params.strata);
    const uint stream = pcgHash(threadId.x ^ pcgHash(params.seed));
    float sum = 0.0;
    for (uint column = 0; column < params.strata; ++column) {
        const uint first = pcgHash(column ^ stream);
        const uint second = pcgHash(first);
        const float2 jitter = float2(hashToUnitFloat(first), hashToUnitFloat(second));
        const float2 u = (float2(column, row) + jitter) * inverseStrata;
        const float choice = hashToUnitFloat(pcgHash(second));
        const DielectricSample s = lobe.sample(wo, float3(choice, u));
        if (!s.valid) {
            continue;
        }
        const float etaI = s.wi.z > 0.0 ? 1.0 : lobe.eta;
        const float etaO = wo.z > 0.0 ? 1.0 : lobe.eta;
        sum += s.weight * (etaI * etaI) / (etaO * etaO);
    }
    params.sums[threadId.x] = sum;
}

// F_avg(η) = 2∫F_dielectric(μ, η) μ dμ by composite Simpson; the integrand is smooth on [0, 1] for η >= 1.
[shader("compute")]
[numthreads(64, 1, 1)]
void fresnelAverage(uint3 threadId: SV_DispatchThreadID, uniform BsdfFresnelAverageParams* params) {
    if (threadId.x >= params.count) {
        return;
    }
    const float eta = params.etas[threadId.x];
    const uint n = params.intervals;
    float sum = 0.0;
    for (uint i = 0; i <= n; ++i) {
        const float mu = float(i) / float(n);
        const float weight = i == 0 || i == n ? 1.0 : ((i & 1u) != 0 ? 4.0 : 2.0);
        sum += weight * 2.0 * fresnelDielectric(mu, eta) * mu;
    }
    params.averages[threadId.x] = sum / (3.0 * float(n));
}
