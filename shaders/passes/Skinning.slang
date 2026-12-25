// Compute skinning: one skinned instance's vertices, bind pose to world space, by linear blend skinning over four
// weighted joints. Positions go into a history buffer (last frame's are its previous version, for motion vectors),
// normals and tangents are re-encoded in world space.
// Source: Magnenat-Thalmann, Laperrière and Thalmann, "Joint-Dependent Local Deformations for Hand Animation and Object
// Grasping", Graphics Interface 1988 (linear blend skinning); glTF 2.0 specification, section 3.7.3 ("Skins").

import core.Packing;

#include "shared/Skinning.h"

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform SkinningParams* params) {
    const uint vertex = threadId.x;
    if (vertex >= params.vertexCount) {
        return;
    }
    const uint4 packed = params.influences[vertex];
    const uint4 joints = uint4(packed.x & 0xFFFFu, packed.x >> 16, packed.y & 0xFFFFu, packed.y >> 16);
    const float4 weights = float4(packed.z & 0xFFFFu, packed.z >> 16, packed.w & 0xFFFFu, packed.w >> 16) / 65535.0;

    // The blended transform. Weights sum to one, so it's affine.
    float3x4 skin = float3x4(0.0);
    for (uint i = 0; i < 4; ++i) {
        const uint joint = joints[i] < params.jointCount ? joints[i] : 0;
        skin += weights[i] * params.palette[joint];
    }

    const GpuVertexAttributes bind = params.bindAttributes[vertex];
    params.positions[vertex] = transformPoint(skin, params.bindPositions[vertex]);
    const float3 normal = safeNormalize(transformNormal(skin, unpackNormal(bind.normal)), float3(0.0, 0.0, 1.0));
    const float4 tangent = unpackTangent(bind.tangent);
    const float3 skinnedTangent = transformDirection(skin, tangent.xyz);
    GpuVertexAttributes skinned;
    skinned.normal = packNormal(normal);
    skinned.tangent = packTangent(safeNormalize(skinnedTangent - normal * dot(normal, skinnedTangent),
                                                perpendicularUnit(normal)),
                                  tangent.w * transformHandedness(skin));
    skinned.uv = bind.uv;
    params.attributes[vertex] = skinned;
}
