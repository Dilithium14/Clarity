// Test shader: thread i evaluates every BSDF building block at inputs[i], for comparison with the double-precision
// reference in tests/common/BsdfReference.

import bsdf.Fresnel;
import bsdf.Ggx;

#include "shared/BsdfTestStructs.h"

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform BsdfProbeParams* params) {
    if (threadId.x >= params.count) {
        return;
    }
    const BsdfProbeInput input = params.inputs[threadId.x];
    const float2 alpha = float2(input.alpha, input.alpha);
    BsdfProbeOutput output;
    output.d = ggxD(input.m, alpha);
    output.lambda = ggxLambda(input.wo, alpha);
    output.g1 = ggxG1(input.wo, alpha);
    output.g2 = ggxG2(input.wo, input.wi, alpha);
    output.visiblePdf = ggxVisibleNormalPdf(input.wo, input.m, alpha);
    output.reflectionPdf = ggxReflectionPdf(input.wo, input.wi, alpha);
    output.fresnel = fresnelDielectric(input.cosine, input.eta);
    output.pad0 = 0.0;
    output.f82 = fresnelF82(input.f0, input.tint, input.cosine);
    output.pad1 = 0.0;
    output.f82Average = fresnelF82Average(input.f0, input.tint);
    output.pad2 = 0.0;
    params.outputs[threadId.x] = output;
}
