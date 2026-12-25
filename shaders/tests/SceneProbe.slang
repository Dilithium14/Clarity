// Test shader: thread i traces ray i against a GpuScene and reconstructs the hit through the scene tables: geometry
// from the instance's custom index, vertices from the geometry's pointers, the material and its base color texture.
// Non-opaque candidates are all committed: no alpha test here.

import core.Bindless;
import core.Packing;

#include "shared/SceneProbe.h"

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform SceneProbeParams* params) {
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

    const RaytracingAccelerationStructure scene = RaytracingAccelerationStructure(params.tlas);
    RayQuery<RAY_FLAG_NONE> query;
    query.TraceRayInline(scene, RAY_FLAG_NONE, VCPT_TRACE_MASK_SCENE, ray);
    while (query.Proceed()) {
        if (query.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            query.CommitNonOpaqueTriangleHit();
        }
    }

    SceneProbeHit hit = {};
    if (query.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        const GpuInstance instance = params.instances[query.CommittedInstanceIndex()];
        const uint geometryIndex = query.CommittedInstanceID() + query.CommittedGeometryIndex();
        const GpuGeometry geometry = params.geometries[geometryIndex];
        const uint triangle = query.CommittedPrimitiveIndex();
        const uint3 corners = uint3(geometry.indices[triangle * 3], geometry.indices[triangle * 3 + 1],
                                    geometry.indices[triangle * 3 + 2]);
        const float2 barycentrics = query.CommittedTriangleBarycentrics();
        const float3 weights = float3(1.0 - barycentrics.x - barycentrics.y, barycentrics.x, barycentrics.y);
        const float3 position = weights.x * geometry.positions[corners.x] + weights.y * geometry.positions[corners.y] +
                                weights.z * geometry.positions[corners.z];
        const float2 uv = weights.x * geometry.attributes[corners.x].uv + weights.y * geometry.attributes[corners.y].uv +
                          weights.z * geometry.attributes[corners.z].uv;
        const GpuMaterial material = params.materials[geometry.material];
        float4 baseColor = material.baseColorFactor;
        if (material.baseColorTexture != 0) {
            // The tests keep one textured material per dispatch, so the index is uniform.
            baseColor *= gTextures[material.baseColorTexture].SampleLevel(gSamplers[kPointClampSampler], uv, 0.0);
        }

        hit.committed = 1;
        hit.instanceIndex = query.CommittedInstanceIndex();
        hit.geometryIndex = geometryIndex;
        hit.material = geometry.material;
        hit.worldPosition = mul(instance.objectToWorld, float4(position, 1.0));
        hit.distance = query.CommittedRayT();
        hit.uv = uv;
        const float3 plane = cross(geometry.positions[corners.y] - geometry.positions[corners.x],
                                   geometry.positions[corners.z] - geometry.positions[corners.x]);
        const float3 cosines = float3(dot(plane, unpackNormal(geometry.attributes[corners.x].normal)),
                                      dot(plane, unpackNormal(geometry.attributes[corners.y].normal)),
                                      dot(plane, unpackNormal(geometry.attributes[corners.z].normal)));
        hit.normalCosine = min(cosines.x, min(cosines.y, cosines.z)) / max(length(plane), 1e-20);
        hit.baseColor = baseColor;
    }
    params.hits[threadId.x] = hit;
}
