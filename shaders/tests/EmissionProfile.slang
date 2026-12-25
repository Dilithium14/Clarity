// Test shader: thread i evaluates core.Emission's emission profile at cos θ = inputs[i] for a material with the
// params' cosines.

import core.Emission;

#include "shared/SamplingTestStructs.h"

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform EmissionProfileParams* params) {
    if (threadId.x >= params.count) {
        return;
    }
    GpuMaterial material;
    material.emissionCosInner = params.cosInner;
    material.emissionCosOuter = params.cosOuter;
    params.outputs[threadId.x] = emissionProfile(material, params.inputs[threadId.x]);
}
