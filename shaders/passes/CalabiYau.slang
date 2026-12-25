// A Calabi-Yau cross-section turning in four dimensions: one skinned instance's vertices, in place of passes.Skinning
// for a skin named as scene::kCalabiYauSkin. The surface is z1^5 + z2^5 = 1 in two complex dimensions, a two-dimensional
// surface in four real ones, turned there and dropped to three by leaving out the last coordinate. Turning it folds the
// picture through itself, which no motion of a three-dimensional mesh does.
// Source: Hanson, "A Construction for Computing Visualizations of Certain Complex Curves", Notices of the AMS 41(9),
// 1994 (the surface and its projection).
//
// A vertex holds its four-dimensional point: Re z1, Re z2 and Im z1 as its bind position, and Im z2 as
// VCPT_CALABI_YAU_FOURTH times its weight to joint 0 less its weight to joint 1. Any animation turns the joints:
// joint 0 by an angle about an axis u is the unit quaternion cos(angle) + u sin(angle) that multiplies the point from
// the left, and joint 1 the same from the right; two unit quaternions give every rotation of four dimensions. Joint 2,
// their parent, places the picture (a uniform scale, a rotation and a translation).
// Source: Conway and Smith, "On Quaternions and Octonions", 2003, chapter 4 (4D rotations as q -> l q r).

import core.Packing;
import core.Scene;

#include "shared/Skinning.h"

float2 complexMul(float2 a, float2 b) {
    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

float2 conjugate(float2 z) {
    return float2(z.x, -z.y);
}

// The square root in the right half plane.
float2 complexSqrt(float2 z) {
    const float r = length(z);
    const float re = sqrt(max(0.5 * (r + z.x), 0.0));
    const float im = sqrt(max(0.5 * (r - z.x), 0.0));
    return float2(re, z.y < 0.0 ? -im : im);
}

float2 fifthPower(float2 z) {
    const float2 square = complexMul(z, z);
    return complexMul(complexMul(square, square), z);
}

float2 unitOrZero(float2 z) {
    const float r = length(z);
    return r > 1e-12 ? z / r : float2(0.0);
}

float4 quaternionMul(float4 a, float4 b) {
    return float4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}

// cos(angle) + axis sin(angle) of the rotation joint `joint` makes within its parent, whose transform is `parent`. From
// the matrix's trace and its antisymmetric part, so there is no sign to choose and nothing jumps as it turns.
float4 jointQuaternion(float3x4 parent, float3x4 joint) {
    const float3x3 p = float3x3(parent[0].xyz, parent[1].xyz, parent[2].xyz);
    const float3x3 j = float3x3(joint[0].xyz, joint[1].xyz, joint[2].xyz);
    const float scaleSquared = max(dot(p[0], p[0]), 1e-20);
    const float3x3 r = mul(transpose(p), j) / scaleSquared;
    const float4 q = float4(r[2][1] - r[1][2], r[0][2] - r[2][0], r[1][0] - r[0][1], r[0][0] + r[1][1] + r[2][2] - 1.0);
    return q / max(length(q), 1e-20);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform SkinningParams* params) {
    const uint vertex = threadId.x;
    if (vertex >= params.vertexCount || params.jointCount < 3) {
        return;
    }
    const uint4 packed = params.influences[vertex];
    const uint4 joints = uint4(packed.x & 0xFFFFu, packed.x >> 16, packed.y & 0xFFFFu, packed.y >> 16);
    const float4 weights = float4(packed.z & 0xFFFFu, packed.z >> 16, packed.w & 0xFFFFu, packed.w >> 16) / 65535.0;
    float fourth = 0.0;
    for (uint i = 0; i < 4; ++i) {
        fourth += joints[i] == 0 ? weights[i] : (joints[i] == 1 ? -weights[i] : 0.0);
    }
    const float3 bindPosition = params.bindPositions[vertex];
    const float4 point = float4(bindPosition, VCPT_CALABI_YAU_FOURTH * fourth);

    // The tangent plane, exact at the point: with z1 = cos(w)^(2/5) and z2 = sin(w)^(2/5) up to fifth roots of 1,
    // cos(w) and sin(w) are the square roots of z1^5 and z2^5, and dz/dw is (2/5) (-z1 tan w, z2 cot w), here times
    // |cos w| |sin w|, which stays finite where a petal's edge has z1 or z2 at 0. Along the grid's u that is the first
    // tangent, and along its v (w's imaginary part) i times it.
    const float2 z1 = point.xz;
    const float2 z2 = point.yw;
    const float2 c = complexSqrt(fifthPower(z1));
    const float2 s = complexSqrt(fifthPower(z2));
    float2 d1 = -length(s) * complexMul(z1, complexMul(s, conjugate(unitOrZero(c))));
    float2 d2 = length(c) * complexMul(z2, complexMul(c, conjugate(unitOrZero(s))));
    // At the points where z1 or z2 is 0 the other one stands still, and the tangent plane is that one's own.
    if (dot(z1, z1) < VCPT_CALABI_YAU_TIP * VCPT_CALABI_YAU_TIP) {
        d1 = float2(1.0, 0.0);
        d2 = float2(0.0);
    } else if (dot(z2, z2) < VCPT_CALABI_YAU_TIP * VCPT_CALABI_YAU_TIP) {
        d1 = float2(0.0);
        d2 = float2(1.0, 0.0);
    }
    float4 alongU = float4(d1.x, d2.x, d1.y, d2.y);
    float4 alongV = float4(-d1.y, -d2.y, d1.x, d2.x);
    // On a petal's edge the square roots' sign is a toss-up, and both tangents turn around with it: as at rest.
    const GpuVertexAttributes bind = params.bindAttributes[vertex];
    if (dot(alongU.xyz, unpackTangent(bind.tangent).xyz) < 0.0) {
        alongU = -alongU;
        alongV = -alongV;
    }

    const float3x4 placement = params.palette[2];
    const float4 left = jointQuaternion(placement, params.palette[0]);
    const float4 right = jointQuaternion(placement, params.palette[1]);
    const float3 turned = quaternionMul(quaternionMul(left, point), right).xyz;
    const float3 u = transformDirection(placement, quaternionMul(quaternionMul(left, alongU), right).xyz);
    const float3 v = transformDirection(placement, quaternionMul(quaternionMul(left, alongV), right).xyz);
    params.positions[vertex] = transformPoint(placement, turned);
    // Where the picture folds, the plane is seen edge on and has no normal of its own.
    const float3 normal = safeNormalize(cross(u, v), float3(0.0, 0.0, 1.0));
    GpuVertexAttributes result;
    result.normal = packNormal(normal);
    result.tangent = packTangent(safeNormalize(u - normal * dot(normal, u), perpendicularUnit(normal)), 1.0);
    result.uv = bind.uv;
    params.attributes[vertex] = result;
}
