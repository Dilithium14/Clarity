// Test shader: emitter i loaded from the scene tables, its normal, area, radiance and sidedness.

import core.Lights;

#include "shared/SamplingTestStructs.h"

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform EmitterGeometryParams* params) {
    if (threadId.x >= params.count) {
        return;
    }
    const EmitterTriangle triangle =
        loadEmitter(params.emitters[threadId.x], params.instances, params.geometries, params.materials,
                    params.lightGroups);
    const float3 weights = float3(1.0 / 3.0);
    const float3 centroid = (triangle.p0 + triangle.p1 + triangle.p2) / 3.0;
    const float3 radiance = emitterRadiance(triangle, weights, centroid + triangle.normal, centroid);
    params.results[threadId.x * 2] = float4(triangle.normal, triangle.area);
    params.results[threadId.x * 2 + 1] = float4(radiance, triangle.twoSided ? 1.0 : 0.0);
}
