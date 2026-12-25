// Test shader: thread i samples the light BVH at point i / samplesPerPoint with u = inputs[i], and queries the PMF of
// what it chose and of emitter i % emitterCount (tests/gpu/SamplingTests.cpp compares all three with scene/LightBvh).

import core.LightBvh;

#include "shared/SamplingTestStructs.h"

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform LightBvhSelectionParams* params) {
    const uint i = threadId.x;
    if (i >= params.count) {
        return;
    }
    const uint point = i / params.samplesPerPoint;
    const float3 position = params.points[2 * point].xyz;
    const float3 normal = params.points[2 * point + 1].xyz;
    const LightBvhChoice choice = sampleLightBvh(params.nodes, position, normal, params.inputs[i]);
    const float chosenPmf =
        choice.pmf > 0.0 ? lightBvhPmf(params.nodes, params.trails, position, normal, choice.emitter) : 0.0;
    const float queriedPmf =
        lightBvhPmf(params.nodes, params.trails, position, normal, i % params.emitterCount);
    params.outputs[i] = float4(asfloat(choice.emitter), choice.pmf, chosenPmf, queriedPmf);
}
