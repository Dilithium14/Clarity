// Test shader: a line's direction across a normal, packed and unpacked by the normal packNormal stores (core.Scene's
// packLineAngle). Thread i takes one of 720 normals around the z axis, whose z is 0, 0.3 or just below 0 by `value`, and
// one of 8 directions across it; writes how far the direction turned, in thousandths of a degree.

import core.Packing;
import core.Scene;

#include "shared/TestStructs.h"

static const float kHeights[3] = {0.0, 0.3, -1e-6};

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform WriteValuesParams* params) {
    if (threadId.x >= params.count) {
        return;
    }
    const float around = radians(0.5 * float(threadId.x / 8));
    const float3 normal = normalize(float3(cos(around), sin(around), kHeights[params.value]));
    const float3 x = perpendicularUnit(normal);
    const float turn = radians(22.5 * float(threadId.x % 8));
    const float3 tangent = cos(turn) * x + sin(turn) * cross(normal, x);
    const float3 back = unpackLineAngle(unpackNormal(packNormal(normal)), packLineAngle(normal, tangent));
    params.output[threadId.x] = uint(1000.0 * degrees(acos(min(abs(dot(back, tangent)), 1.0))));
}
