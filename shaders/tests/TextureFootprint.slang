// Test shader: core.Scene's setPixelFootprint on triangles given directly. Per case, inputs[7i .. 7i + 6] hold the
// three corners (xyz; w: each corner's u), the ray's origin, the hit's direction, and the next pixels' directions in x
// and in y (xyz; w of the first three of these: the corners' v); the hit is where the ray meets the triangle's plane.
// outputs[i] = (uvDx, uvDy).

import core.Scene;

#include "shared/TestStructs.h"

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform TextureFootprintTestParams* params) {
    if (threadId.x >= params.count) {
        return;
    }
    const uint base = threadId.x * 7;
    const float4 c0 = params.inputs[base];
    const float4 c1 = params.inputs[base + 1];
    const float4 c2 = params.inputs[base + 2];
    const float4 origin = params.inputs[base + 3];
    const float4 direction = params.inputs[base + 4];
    const float4 directionDx = params.inputs[base + 5];
    const float4 directionDy = params.inputs[base + 6];
    const float2 uv0 = float2(c0.w, origin.w);
    const float2 uv1 = float2(c1.w, direction.w);
    const float2 uv2 = float2(c2.w, directionDx.w);
    SurfaceHit hit;
    hit.corners[0] = c0.xyz;
    hit.corners[1] = c1.xyz;
    hit.corners[2] = c2.xyz;
    hit.geometricNormal = normalize(cross(c1.xyz - c0.xyz, c2.xyz - c0.xyz));
    const float t = dot(c0.xyz - origin.xyz, hit.geometricNormal) / dot(direction.xyz, hit.geometricNormal);
    hit.position = origin.xyz + t * direction.xyz;
    hit.uvEdge1 = uv1 - uv0;
    hit.uvEdge2 = uv2 - uv0;
    hit.uvDx = float2(0.0);
    hit.uvDy = float2(0.0);
    setPixelFootprint(hit, origin.xyz, directionDx.xyz, directionDy.xyz);
    params.outputs[threadId.x] = float4(hit.uvDx, hit.uvDy);
}
