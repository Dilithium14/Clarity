// Test shader: thread i writes core.Sobol's point firstIndex + i, as raw bits and as floats, for comparison with the
// host's core/Sobol.

import core.Sobol;

#include "shared/SamplingTestStructs.h"

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform SobolTestParams* params) {
    if (threadId.x >= params.count) {
        return;
    }
    const uint index = params.firstIndex + threadId.x;
    params.bits[threadId.x] = sobol4dBits(index, params.seed);
    params.values[threadId.x] = sobol4d(index, params.seed);
}
