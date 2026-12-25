// Test shader: one ThinGlass slab (M10 step 3), in modes of tests.BsdfStandard (shared/BsdfTestStructs.h) reinterpreted
// for a lobe made of two deltas; only the material's IOR and base color (the tint) are read.
// - EVAL: outputs[i] = (r', t', r, 0) at the cosine inputs[i].x: the slab's reflectance and transmittance and the one
//   face's Fresnel reflectance.
// - SAMPLE: outputs[i] = (wi, 1 for a reflection or 2 for a transmission) for params.wo.
// - ALBEDO: outputs[i] = the sum of samplesPerThread samples' weights (rgb) and their reflections' count, for the
//   direction inputs[i].

import bsdf.Fresnel;
import bsdf.ThinGlass;
import core.Hash;

#include "shared/BsdfTestStructs.h"

float sampleUniform(uint index, uint seed) {
    return hashToUnitFloat(pcgHash(index ^ pcgHash(seed)));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform BsdfStandardTestParams* params) {
    const uint i = threadId.x;
    if (i >= params.count) {
        return;
    }
    const ThinGlass glass = ThinGlass.create(params.material.ior, params.material.baseColor);
    float4 output = float4(0.0);
    switch (params.mode) {
    case VCPT_BSDF_TEST_EVAL: {
        const float cosTheta = params.inputs[i].x;
        const ThinGlassSlab slab = thinGlassSlab(cosTheta, glass.eta);
        output = float4(slab.reflectance, slab.transmittance, fresnelDielectric(abs(cosTheta), glass.eta), 0.0);
        break;
    }
    case VCPT_BSDF_TEST_SAMPLE: {
        const ThinGlassSample s = glass.sample(params.wo, sampleUniform(i, params.seed));
        output = float4(s.wi, s.reflected ? 1.0 : 2.0);
        break;
    }
    case VCPT_BSDF_TEST_ALBEDO: {
        const float3 wo = params.inputs[i].xyz;
        float3 sum = float3(0.0);
        float reflections = 0.0;
        for (uint k = 0; k < params.samplesPerThread; ++k) {
            const ThinGlassSample s = glass.sample(wo, sampleUniform(i * params.samplesPerThread + k, params.seed));
            sum += s.weight;
            reflections += s.reflected ? 1.0 : 0.0;
        }
        output = float4(sum, reflections);
        break;
    }
    default:
        break;
    }
    params.outputs[i] = output;
}
