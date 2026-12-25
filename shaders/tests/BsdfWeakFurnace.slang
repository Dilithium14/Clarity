// Test shader: the weak furnace test (Heitz 2014), (1 / cos θo) ∫ D(m) G1(wo) max(0, wo·m) dm = 1, estimated with
// microfacet normals drawn from D(m) cos θm by the classic inversion tan²θ = α² u / (1 − u) (Walter et al. 2007).
// The density is written out here from θ, independently of bsdf.Ggx's D, so a wrong D can't cancel itself.

import bsdf.Ggx;
import core.Constants;
import core.Hash;

#include "shared/BsdfTestStructs.h"

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform BsdfWeakFurnaceParams* params) {
    const uint threadCount = params.caseCount * params.replicates * params.chunks;
    if (threadId.x >= threadCount) {
        return;
    }
    const uint caseIndex = threadId.x / (params.replicates * params.chunks);
    const float4 furnaceCase = params.cases[caseIndex];
    const float3 wo = furnaceCase.xyz;
    const float a = furnaceCase.w;
    const float2 alpha = float2(a, a);
    const uint streamSeed = pcgHash(params.seed);
    float sum = 0.0;
    for (uint s = 0; s < params.samplesPerChunk; ++s) {
        const uint first = pcgHash((threadId.x * params.samplesPerChunk + s) ^ streamSeed);
        const float u = hashToUnitFloat(first);
        const float v = hashToUnitFloat(pcgHash(first));
        const float tan2Theta = a * a * u / (1.0 - u);
        const float cosTheta = rsqrt(1.0 + tan2Theta);
        const float sinTheta = sqrt(tan2Theta) * cosTheta;
        const float phi = kTwoPi * v;
        const float3 m = float3(sinTheta * cos(phi), sinTheta * sin(phi), cosTheta);
        // p(m) = D(m) cos θm = 1 / (π α² cos³θ (1 + tan²θ / α²)²), from the inversion's Jacobian.
        const float e = 1.0 + tan2Theta / (a * a);
        const float density = 1.0 / (kPi * a * a * cosTheta * cosTheta * cosTheta * e * e);
        sum += ggxD(m, alpha) * ggxG1(wo, alpha) * max(dot(wo, m), 0.0) / (wo.z * density);
    }
    params.sums[threadId.x] = sum;
}
