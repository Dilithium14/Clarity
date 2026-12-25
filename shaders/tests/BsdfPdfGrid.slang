// Test shader: the probability ggxReflectionPdf assigns to each cell of an equal-area (φ, cos θ) grid, by composite
// Simpson integration (the expected frequencies of the chi-square test; Mitsuba 3's python/chi2.py integrates the
// same way). In (φ, cos θ) the solid angle element is dφ d(cos θ), so no Jacobian appears.

import bsdf.Ggx;
import core.Constants;

#include "shared/BsdfTestStructs.h"

// Composite Simpson weights over an even number of intervals: 1, 4, 2, 4, ..., 2, 4, 1.
float simpsonWeight(uint index, uint intervals) {
    if (index == 0 || index == intervals) {
        return 1.0;
    }
    return (index & 1u) != 0 ? 4.0 : 2.0;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform BsdfPdfGridParams* params) {
    const uint cellCount = params.phiCells * params.cosCells;
    if (threadId.x >= cellCount) {
        return;
    }
    const uint i = threadId.x % params.phiCells;
    const uint j = threadId.x / params.phiCells;
    const float phiSize = kTwoPi / float(params.phiCells);
    const float cosSize = 2.0 / float(params.cosCells);
    const float phi0 = -kPi + float(i) * phiSize;
    const float cos0 = -1.0 + float(j) * cosSize;
    const uint n = params.subdivisions;
    const float2 alpha = float2(params.alpha, params.alpha);
    float sum = 0.0;
    for (uint a = 0; a <= n; ++a) {
        const float phi = phi0 + phiSize * float(a) / float(n);
        for (uint b = 0; b <= n; ++b) {
            const float cosTheta = clamp(cos0 + cosSize * float(b) / float(n), -1.0, 1.0);
            const float sinTheta = sqrt(max(1.0 - cosTheta * cosTheta, 0.0));
            const float3 wi = float3(sinTheta * cos(phi), sinTheta * sin(phi), cosTheta);
            const float pdf = params.bounded != 0 ? ggxBoundedReflectionPdf(params.wo, wi, alpha)
                                                  : ggxReflectionPdf(params.wo, wi, alpha);
            sum += simpsonWeight(a, n) * simpsonWeight(b, n) * pdf;
        }
    }
    params.probabilities[threadId.x] = sum * (phiSize / (3.0 * float(n))) * (cosSize / (3.0 * float(n)));
}
