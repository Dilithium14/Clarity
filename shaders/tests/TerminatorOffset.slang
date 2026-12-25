// Test shader: core.Scene's terminatorOffsetAmount on the host's cases, so the blend is checked against Cycles'
// formula evaluated on the host.

import core.Scene;

#include "shared/TestStructs.h"

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform TerminatorOffsetTestParams* params) {
    if (threadId.x >= params.count) {
        return;
    }
    const float4 shading = params.inputs[threadId.x * 3];
    params.amounts[threadId.x] = terminatorOffsetAmount(shading.xyz, params.inputs[threadId.x * 3 + 1].xyz,
                                                        params.inputs[threadId.x * 3 + 2].xyz, shading.w);
}
