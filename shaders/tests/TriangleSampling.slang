// Test shader: thread i samples a point on one emitter triangle from `origin` with u = inputs[i], by area or by solid
// angle (tests/gpu/SamplingTests.cpp histograms the points against each cell's exact area or solid angle).

import core.Lights;

#include "shared/SamplingTestStructs.h"

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform TriangleSamplingParams* params) {
    if (threadId.x >= params.count) {
        return;
    }
    EmitterTriangle triangle;
    triangle.p0 = params.p0;
    triangle.p1 = params.p1;
    triangle.p2 = params.p2;
    triangle.uv0 = float2(0.0);
    triangle.uv1 = float2(0.0);
    triangle.uv2 = float2(0.0);
    const float3 edgeCross = cross(params.p1 - params.p0, params.p2 - params.p0);
    triangle.area = 0.5 * length(edgeCross);
    triangle.normal = normalize(edgeCross);
    triangle.twoSided = true; // the distribution, not the sidedness, is under test
    triangle.lightOnly = false;
    GpuMaterial material = (GpuMaterial)0;
    material.emissiveFactor = float3(1.0);
    material.emissiveStrength = 100.0;
    setEmitterMaterial(triangle, material);
    triangle.groupMultiplier = float3(1.0); // the default group
    const LightSample sample =
        sampleEmitter(triangle, 1.0, params.origin, params.inputs[threadId.x], params.triangleSampling);
    params.outputs[threadId.x] = float4(sample.point, sample.valid ? sample.pdf : 0.0);
}
