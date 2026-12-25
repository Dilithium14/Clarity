// Test shader: irradiance from one constant-radiance triangle by core.Lights' light sampling; thread r sums one
// replicate's estimates L cos θx / pdf, from Owen-scrambled Sobol points.

import core.Lights;
import core.Sobol;

#include "shared/SamplingTestStructs.h"

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform LightIrradianceParams* params) {
    if (threadId.x >= params.replicates) {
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
    triangle.twoSided = params.twoSided != 0;
    triangle.lightOnly = false;
    // A material that emits exactly `radiance` in stored units: core.Emission divides nits by 100.
    GpuMaterial material = (GpuMaterial)0;
    material.emissiveFactor = float3(1.0);
    material.emissiveStrength = params.radiance * 100.0;
    setEmitterMaterial(triangle, material);
    triangle.groupMultiplier = float3(1.0); // the default group

    // Summed in blocks of 64, then the blocks: where the estimates barely vary (solid-angle sampling, tiny triangles),
    // a running float32 sum rounds the same way at every step and comes out 1.7e-5 low over 4096 samples, which would
    // be all the test measured. (Kahan summation doesn't survive the shader compiler: its compensation is simplified
    // away.)
    float sum = 0.0;
    float block = 0.0;
    for (uint i = 0; i < params.samples; ++i) {
        const float4 u = sobol4d(i, params.seed + threadId.x);
        const LightSample sample = sampleEmitter(triangle, 1.0, params.origin, u.xy, params.triangleSampling);
        if (sample.valid) {
            block += sample.radiance.x * max(dot(params.normal, sample.direction), 0.0) / sample.pdf;
        }
        if ((i & 63U) == 63U) {
            sum += block;
            block = 0.0;
        }
    }
    sum += block;
    params.sums[threadId.x] = sum;
}
