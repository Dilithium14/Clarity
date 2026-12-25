// Test shader: thread i traces ray i with an inline ray query against a TLAS reached through its device address, and
// records what it committed. Non-opaque candidates are all committed, so the test sees that they reach the shader.

#include "shared/TestStructs.h"

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform RayQueryTestParams* params) {
    if (threadId.x >= params.rayCount) {
        return;
    }
    const float4 originAndMin = params.rays[threadId.x * 2];
    const float4 directionAndMax = params.rays[threadId.x * 2 + 1];
    RayDesc ray;
    ray.Origin = originAndMin.xyz;
    ray.TMin = originAndMin.w;
    ray.Direction = directionAndMax.xyz;
    ray.TMax = directionAndMax.w;

    // The TLAS travels as an address, like every buffer (design note M2, research findings).
    const RaytracingAccelerationStructure scene = RaytracingAccelerationStructure(params.tlas);
    RayQuery<RAY_FLAG_NONE> query;
    query.TraceRayInline(scene, RAY_FLAG_NONE, 0xFF, ray);
    uint candidates = 0;
    while (query.Proceed()) {
        if (query.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            ++candidates;
            query.CommitNonOpaqueTriangleHit();
        }
    }

    RayQueryTestHit hit = {};
    hit.candidates = candidates;
    if (query.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        hit.committed = 1;
        hit.instanceCustomIndex = query.CommittedInstanceID();
        hit.geometryIndex = query.CommittedGeometryIndex();
        hit.primitiveIndex = query.CommittedPrimitiveIndex();
        hit.barycentrics = query.CommittedTriangleBarycentrics();
        hit.distance = query.CommittedRayT();
    }
    params.hits[threadId.x] = hit;
}
