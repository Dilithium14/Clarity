// The light BVH refit to moving emitters (plan: Emissive triangle lighting › Moving lights; the design notes, step 8): the leaves rebuilt from their emitters' triangles as this frame's scene tables place them
// (animated instances, skinned vertices), then the interior nodes level by level, deepest first, each the union of
// its children. The shape, the trails and the leaves' powers stay as the host built and refit them. scene/LightBvh's
// refitLightBvhBounds is the host's copy, which the tests compare against.
// Source: Falcor, Rendering/Lights/LightBVHRefit.cs.slang (leaves, then one dispatch per level over depth-sorted
// node indices); the union is pbrt-v4's (Union of LightBounds and of DirectionCone), as scene/LightBvh builds the tree.

import core.Constants;
import core.Lights;

#include "shared/LightBvhRefit.h"

// The angle between unit vectors, accurate near 0 and π.
// Source: pbrt-v4, AngleBetween.
float angleBetween(float3 a, float3 b) {
    if (dot(a, b) < 0.0) {
        return kPi - 2.0 * asin(min(1.0, length(a + b) / 2.0));
    }
    return 2.0 * asin(min(1.0, length(b - a) / 2.0));
}

// `v` rotated by `angle` about the unit `axis` (Rodrigues).
float3 rotate(float3 v, float3 axis, float angle) {
    const float c = cos(angle);
    const float s = sin(angle);
    return v * c + cross(axis, v) * s + axis * (dot(axis, v) * (1.0 - c));
}

// The smallest cone holding both, as (axis, cos θ); the whole sphere has cos θ = −1.
// Source: pbrt-v4, Union(DirectionCone, DirectionCone).
float4 coneUnion(float3 axisA, float cosA, float3 axisB, float cosB) {
    const float thetaA = acos(clamp(cosA, -1.0, 1.0));
    const float thetaB = acos(clamp(cosB, -1.0, 1.0));
    const float thetaD = angleBetween(axisA, axisB);
    if (min(thetaD + thetaB, kPi) <= thetaA) {
        return float4(axisA, cosA);
    }
    if (min(thetaD + thetaA, kPi) <= thetaB) {
        return float4(axisB, cosB);
    }
    const float thetaO = (thetaA + thetaD + thetaB) / 2.0;
    const float4 sphere = float4(0.0, 0.0, 1.0, -1.0);
    if (thetaO >= kPi) {
        return sphere;
    }
    // Nearly opposite axes give the sphere, nearly equal ones a cone about the first wide enough for both, as
    // scene/LightBvh's coneUnion has them.
    const float3 rotationAxis = cross(axisA, axisB);
    const float rotationLength = length(rotationAxis);
    if (!(rotationLength > 1e-5)) {
        return dot(axisA, axisB) < 0.0 ? sphere : float4(axisA, cos(min(max(thetaA, thetaB) + thetaD, kPi)));
    }
    const float3 axis = rotate(axisA, rotationAxis / rotationLength, thetaO - thetaA);
    return float4(normalize(axis), cos(thetaO));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform LightBvhRefitParams* params) {
    if (threadId.x >= params.count) {
        return;
    }
    const uint index = params.order[params.first + threadId.x];
    GpuLightNode node = params.nodes[index];
    if (params.leaves != 0) {
        // As scene/LightBvh's triangleLightBounds: the triangle's box, its winding normal as the cone (θ_o = 0), and
        // θ_e from its material's emission profile.
        const EmitterTriangle triangle = loadEmitter(params.emitters[node.index], params.instances, params.geometries,
                                                     params.materials, params.lightGroups);
        node.boundsMin = min(triangle.p0, min(triangle.p1, triangle.p2));
        node.boundsMax = max(triangle.p0, max(triangle.p1, triangle.p2));
        node.axis = triangle.normal;
        node.cosThetaO = 1.0;
        node.cosThetaE = triangle.emissionCosOuter;
    } else {
        // As scene/LightBvh's lightBoundsUnion: a child without power contributes nothing.
        const GpuLightNode left = params.nodes[index + 1];
        const GpuLightNode right = params.nodes[node.index];
        const uint kept = node.flags & ~uint(VCPT_LIGHT_NODE_TWO_SIDED);
        if (!(left.power > 0.0) || !(right.power > 0.0)) {
            const GpuLightNode only = left.power > 0.0 ? left : right;
            node.boundsMin = only.boundsMin;
            node.boundsMax = only.boundsMax;
            node.axis = only.axis;
            node.cosThetaO = only.cosThetaO;
            node.cosThetaE = only.cosThetaE;
            node.flags = kept | (only.flags & VCPT_LIGHT_NODE_TWO_SIDED);
        } else {
            const float4 cone = coneUnion(left.axis, left.cosThetaO, right.axis, right.cosThetaO);
            node.boundsMin = min(left.boundsMin, right.boundsMin);
            node.boundsMax = max(left.boundsMax, right.boundsMax);
            node.axis = cone.xyz;
            node.cosThetaO = cone.w;
            node.cosThetaE = min(left.cosThetaE, right.cosThetaE);
            node.flags = kept | ((left.flags | right.flags) & VCPT_LIGHT_NODE_TWO_SIDED);
        }
        node.power = left.power + right.power;
    }
    params.nodes[index] = node;
}
