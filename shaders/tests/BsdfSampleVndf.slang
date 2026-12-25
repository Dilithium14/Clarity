// Test shader: thread i reflects wo about a visible normal sampled with random numbers hashed from i and the seed, for
// the chi-square test of the sampling routine against ggxReflectionPdf.

import bsdf.Frame;
import bsdf.Ggx;
import core.Hash;

#include "shared/BsdfTestStructs.h"

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform BsdfSampleParams* params) {
    if (threadId.x >= params.count) {
        return;
    }
    const uint first = pcgHash(threadId.x ^ pcgHash(params.seed));
    const float2 u = float2(hashToUnitFloat(first), hashToUnitFloat(pcgHash(first)));
    const float2 alpha = float2(params.alpha, params.alpha);
    const float3 m = params.bounded != 0 ? sampleGgxBoundedVisibleNormal(params.wo, alpha, u)
                                         : sampleGgxVisibleNormal(params.wo, alpha, u);
    params.directions[threadId.x] = reflectAbout(params.wo, m);
}
