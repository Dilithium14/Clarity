// Test shader: thread i draws a wavelength with core.Spectral at u = (i + 0.5) / count and writes its weight and
// density, and the dispersed IOR at the F, d and C lines (shared/SamplingTestStructs.h, SpectralTestParams).

import core.Spectral;

#include "shared/SamplingTestStructs.h"

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform SpectralTestParams* params) {
    if (threadId.x >= params.count) {
        return;
    }
    float pdf;
    const float wavelength = sampleVisibleWavelength((float(threadId.x) + 0.5) / float(params.count), pdf);
    params.outputs[2 * threadId.x] = float4(wavelengthWeight(wavelength, pdf), wavelength);
    params.outputs[2 * threadId.x + 1] =
        float4(pdf, dispersedIor(params.iorD, params.dispersion, 486.1), dispersedIor(params.iorD, params.dispersion, 587.6),
               dispersedIor(params.iorD, params.dispersion, 656.3));
}
