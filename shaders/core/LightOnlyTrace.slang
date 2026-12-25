// Ray queries against light-only emitters (decision 0100): the instances every other ray passes through, masked
// VCPT_TRACE_MASK_LIGHT_ONLY alone. A path's BSDF ray uses it at glossy vertices to find the light-only emitters along
// its segment for MIS (decision 0126), and both renderers use it for the ones a smooth clear coat mirrors (decision
// 0255).

import core.Emission;
import core.RayOffset;
import core.Scene;
import core.Trace;

#include "shared/Scene.h"

// The closest light-only triangle along the ray between `tMin` and `tMax`. Their materials are opaque emitters, so
// no candidate needs an alpha decision.
public PathHit traceLightOnly(SceneTables scene, float3 origin, float3 direction, float tMin, float tMax) {
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = tMin;
    ray.TMax = tMax;
    RayQuery<RAY_FLAG_FORCE_OPAQUE> query;
    query.TraceRayInline(RaytracingAccelerationStructure(scene.tlas), RAY_FLAG_FORCE_OPAQUE, VCPT_TRACE_MASK_LIGHT_ONLY,
                         ray);
    query.Proceed();
    PathHit hit;
    hit.hit = query.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
    hit.instance = hit.hit ? query.CommittedInstanceIndex() : 0;
    hit.geometry = hit.hit ? query.CommittedInstanceID() + query.CommittedGeometryIndex() : 0;
    hit.primitive = hit.hit ? query.CommittedPrimitiveIndex() : 0;
    hit.barycentrics = hit.hit ? query.CommittedTriangleBarycentrics() : float2(0.0);
    hit.distance = hit.hit ? query.CommittedRayT() : tMax;
    return hit;
}

// The light-only emitters a mirror shows from `origin` along the unit `direction`, in stored units, as a camera there
// that could see them would (decision 0255: the reflection of a smooth clear coat). The scene hides each as it does from
// a light sample: a shadow ray to the point, which passes through panes and stops at anything else. One-sided as every
// emission lookup, at mip 0, with the group multiplier (invariants 5 and 8). Exact: nothing is chosen at random.
// Emitters one behind another along the ray are rare; a few steps bound the loop.
// Source: Whitted, "An Improved Illumination Model for Shaded Display", CACM 1980 (the mirror ray).
public float3 lightOnlyMirrored(SceneTables scene, GpuLightGroup* lightGroups, float3 origin, float3 direction,
                                uint seed) {
    static const float kFar = 1e6;
    float3 light = float3(0.0);
    float tMin = 0.0;
    for (uint step = 0; step < 4; ++step) {
        const PathHit hit = traceLightOnly(scene, origin, direction, tMin, kFar);
        if (!hit.hit) {
            break;
        }
        const GpuInstance instance = scene.instances[hit.instance];
        const GpuGeometry geometry = scene.geometries[hit.geometry];
        const GpuMaterial material = scene.materials[geometry.material];
        const SurfaceHit surface =
            reconstructSurface(geometry, instance.objectToWorld, hit.primitive, hit.barycentrics);
        const float facing = -dot(direction, surface.geometricNormal);
        if (facing > 0.0 || isDoubleSided(material)) {
            const float3 radiance =
                emittedRadiance(material, surface.uv, 0.0, lightGroups[instance.lightGroup].multiplier, abs(facing));
            if (any(radiance > 0.0)) {
                const float3 normal = facing > 0.0 ? surface.geometricNormal : -surface.geometricNormal;
                light += radiance * segmentLight(scene, origin, offsetRayOrigin(surface.position, normal), 0.0, seed).value;
            }
        }
        tMin = hit.distance * (1.0 + 1e-5) + 1e-6;
    }
    return light;
}
