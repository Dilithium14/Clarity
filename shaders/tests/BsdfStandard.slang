// Test shader: one StandardBsdf, evaluated, sampled, integrated or tabulated (shared/BsdfTestStructs.h, the modes).

import bsdf.StandardBsdf;
import core.Constants;
import core.Hash;

#include "shared/BsdfTestStructs.h"

// Three hashed uniforms in [0, 1) for one sample.
float3 randomTriple(uint index, uint seed) {
    const uint a = pcgHash(index ^ pcgHash(seed));
    const uint b = pcgHash(a);
    const uint c = pcgHash(b);
    return float3(hashToUnitFloat(a), hashToUnitFloat(b), hashToUnitFloat(c));
}

// Composite Simpson weights over an even number of intervals: 1, 4, 2, 4, ..., 2, 4, 1.
float simpsonWeight(uint index, uint intervals) {
    if (index == 0 || index == intervals) {
        return 1.0;
    }
    return (index & 1u) != 0 ? 4.0 : 2.0;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform BsdfStandardTestParams* params) {
    const uint i = threadId.x;
    if (i >= params.count) {
        return;
    }
    const BsdfMaterialParams material = params.material;
    StandardBsdf bsdf = StandardBsdf.create(params.tables, material.baseColor, material.metallic, material.roughness,
                                            material.ior, material.specularWeight, material.f82Tint);
    bsdf.setValidation(material.validation);
    bsdf.stretch(material.anisotropy);
    bsdf.spreadNormals(material.normalSpread);
    bsdf.addCoat(material.coatWeight, material.coatRoughness, material.coatNormal);
    bsdf.addSheen(material.sheenColor, material.sheenRoughness);
    float4 output = float4(0.0);
    switch (params.mode) {
    case VCPT_BSDF_TEST_EVAL: {
        const float3 wi = params.inputs[2 * i].xyz;
        const float3 wo = params.inputs[2 * i + 1].xyz;
        output = float4(bsdf.eval(wi, wo), bsdf.pdf(wi, wo));
        break;
    }
    case VCPT_BSDF_TEST_SAMPLE: {
        const BsdfSample s = bsdf.sample(params.wo, randomTriple(i, params.seed));
        output = float4(s.wi, s.valid ? (s.delta ? 2.0 : 1.0) : 0.0); // 2: a delta sample (decision 0096)
        break;
    }
    case VCPT_BSDF_TEST_ALBEDO: {
        float3 sum = float3(0.0);
        float valid = 0.0;
        const float3 wo = params.inputs[i].xyz; // per thread, so one dispatch covers many view directions
        for (uint k = 0; k < params.samplesPerThread; ++k) {
            const BsdfSample s = bsdf.sample(wo, randomTriple(i * params.samplesPerThread + k, params.seed));
            if (s.valid) {
                sum += s.weight;
                valid += 1.0;
            }
        }
        output = float4(sum, valid);
        break;
    }
    case VCPT_BSDF_TEST_PDF_GRID: {
        // One thread per (cell, Simpson row in φ), so the many lookups each PDF evaluation makes run in parallel; the
        // host adds a cell's rows.
        const uint rows = params.subdivisions + 1;
        const uint cell = i / rows;
        const uint a = i % rows;
        const uint cellI = cell % params.phiCells;
        const uint cellJ = cell / params.phiCells;
        const float phiSize = kTwoPi / float(params.phiCells);
        const float cosSize = 2.0 / float(params.cosCells);
        const uint n = params.subdivisions;
        const float phi = -kPi + float(cellI) * phiSize + phiSize * float(a) / float(n);
        const float cos0 = -1.0 + float(cellJ) * cosSize;
        float sum = 0.0;
        for (uint b = 0; b <= n; ++b) {
            const float cosTheta = clamp(cos0 + cosSize * float(b) / float(n), -1.0, 1.0);
            const float sinTheta = sqrt(max(1.0 - cosTheta * cosTheta, 0.0));
            const float3 wi = float3(sinTheta * cos(phi), sinTheta * sin(phi), cosTheta);
            sum += simpsonWeight(b, n) * bsdf.pdf(wi, params.wo);
        }
        output.x = simpsonWeight(a, n) * sum * (phiSize / (3.0 * float(n))) * (cosSize / (3.0 * float(n)));
        break;
    }
    default:
        break;
    }
    params.outputs[i] = output;
}
