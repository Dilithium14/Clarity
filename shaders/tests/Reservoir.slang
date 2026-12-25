// Test shader: core.Reservoir's streaming, combining, finalizing and packing, and its measure conversion, for
// comparison with the host's core/Reservoir (ReservoirTestParams says what each thread does).

import core.Reservoir;

#include "shared/SamplingTestStructs.h"

Reservoir streamRange(ReservoirTestParams* params, uint first, uint end, uint inputBase) {
    Reservoir reservoir = emptyReservoir();
    for (uint k = first; k < end; ++k) {
        const float4 candidate = params.candidates[k];
        streamCandidate(reservoir, params.firstEmitter + k, candidate.xy, candidate.z, candidate.w,
                        params.inputs[inputBase + k]);
    }
    finalizeReservoir(reservoir, float(reservoir.count));
    return reservoir;
}

// p̂ of a reservoir's sample at the (one) surface every candidate was evaluated at.
float targetOf(ReservoirTestParams* params, Reservoir reservoir) {
    return reservoir.valid ? params.candidates[reservoir.emitter - params.firstEmitter].z : 0.0;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform ReservoirTestParams* params) {
    const uint i = threadId.x;
    if (i < params.count) {
        const uint n = params.candidateCount;
        const uint inputBase = i * (n + 2);
        const Reservoir streamed = streamRange(params, 0, n, inputBase);
        const Reservoir first = unpackReservoir(packReservoir(streamRange(params, 0, params.split, inputBase)));
        const Reservoir second = unpackReservoir(packReservoir(streamRange(params, params.split, n, inputBase)));
        Reservoir combined = emptyReservoir();
        combineReservoir(combined, first, targetOf(params, first), params.inputs[inputBase + n]);
        combineReservoir(combined, second, targetOf(params, second), params.inputs[inputBase + n + 1]);
        finalizeReservoir(combined, float(combined.count));
        params.outputs[2 * i] = packReservoir(streamed);
        params.outputs[2 * i + 1] = packReservoir(combined);
    }
    if (i < params.conversionCount) {
        const float4 origin = params.conversions[3 * i];
        params.areaPdfs[i] = solidAngleToAreaPdf(origin.w, origin.xyz, params.conversions[3 * i + 1].xyz,
                                                 params.conversions[3 * i + 2].xyz);
    }
    if (i < params.barycentricCount) {
        params.packedBarycentrics[i] = packBarycentrics(params.barycentrics[i]);
    }
}
