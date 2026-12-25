// Test shader: thread i maps emitter i's (instance, geometry, primitive), hit at its piece's centroid (the triangle's
// centroid for a whole one), back to an emitter index with emitterOfHit.

import core.Lights;

#include "shared/SamplingTestStructs.h"

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform EmitterLookupParams* params) {
    if (threadId.x >= params.count) {
        return;
    }
    const GpuEmitter emitter = params.emitters[threadId.x];
    const GpuGeometry geometry = params.geometries[emitter.geometry];
    float2 b0;
    float2 b1;
    float2 b2;
    emitterPieceCorners(emitterDivisions(geometry), emitter.flags, b0, b1, b2);
    params.results[threadId.x] =
        emitterOfHit(params.instances[emitter.instance], geometry, emitter.primitive, (b0 + b1 + b2) / 3.0);
}
