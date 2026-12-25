// Test shader: thread i selects an emitter from the alias table with u = inputs[i].

import core.Lights;

#include "shared/SamplingTestStructs.h"

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform EmitterSelectionParams* params) {
    if (threadId.x >= params.count) {
        return;
    }
    const EmitterChoice choice = selectEmitter(params.bins, params.binCount, params.inputs[threadId.x]);
    params.outputs[threadId.x] = float2(asfloat(choice.emitter), choice.pmf);
}
