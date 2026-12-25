// Test shader: each ray's first hit is rebuilt from its barycentrics (as every secondary ray's origin will be), then a
// second ray reflects off the surface from the offset origin. Reports whether it hits the same triangle again.

import core.RayOffset;

#include "shared/SceneProbe.h"

struct FirstHit {
    bool hit;
    uint instance;
    uint geometry;
    uint primitive;
    float2 barycentrics;
};

FirstHit trace(RaytracingAccelerationStructure scene, RayDesc ray) {
    RayQuery<RAY_FLAG_FORCE_OPAQUE> query;
    query.TraceRayInline(scene, RAY_FLAG_FORCE_OPAQUE, VCPT_TRACE_MASK_SCENE, ray);
    query.Proceed();
    FirstHit hit;
    hit.hit = query.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
    hit.instance = query.CommittedInstanceIndex();
    hit.geometry = query.CommittedInstanceID() + query.CommittedGeometryIndex();
    hit.primitive = query.CommittedPrimitiveIndex();
    hit.barycentrics = query.CommittedTriangleBarycentrics();
    return hit;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform RayOffsetTestParams* params) {
    if (threadId.x >= params.rayCount) {
        return;
    }
    const RaytracingAccelerationStructure scene = RaytracingAccelerationStructure(params.tlas);
    RayDesc ray;
    ray.Origin = params.rays[threadId.x * 2].xyz;
    ray.TMin = params.rays[threadId.x * 2].w;
    ray.Direction = params.rays[threadId.x * 2 + 1].xyz;
    ray.TMax = params.rays[threadId.x * 2 + 1].w;
    const FirstHit first = trace(scene, ray);
    if (!first.hit) {
        params.results[threadId.x] = 2;
        return;
    }
    const SurfaceHit surface = reconstructSurface(params.geometries[first.geometry],
                                                  params.instances[first.instance].objectToWorld, first.primitive,
                                                  first.barycentrics);
    // The geometric normal on the side the ray came from.
    const float3 normal = dot(surface.geometricNormal, ray.Direction) < 0.0 ? surface.geometricNormal
                                                                           : -surface.geometricNormal;
    RayDesc bounce;
    bounce.Origin = params.applyOffset != 0 ? offsetRayOrigin(surface.position, normal) : surface.position;
    bounce.Direction = reflect(ray.Direction, normal);
    bounce.TMin = 0.0;
    bounce.TMax = 1e30;
    const FirstHit second = trace(scene, bounce);
    const bool selfHit = second.hit && second.instance == first.instance && second.geometry == first.geometry &&
                         second.primitive == first.primitive;
    params.results[threadId.x] = selfHit ? 1 : 0;
}
