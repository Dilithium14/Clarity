// The motion vector heatmap (plan: Motion vectors, debug view): last frame's source image warped by each pixel's motion
// vector, against this frame's. On a scene with static lighting, anything bright where the shared validity function
// passes is a motion vector bug; pixels it rejects show in a fixed blue.

import core.Bindless;
import core.Reprojection;

#include "shared/ScenePasses.h"

// The heatmap's scale: a mean difference of 1 / kHeatmapGain shows white.
static const float kHeatmapGain = 4.0;
static const float3 kInvalidColor = float3(0.1, 0.2, 0.75);

// Black through red and yellow to white.
float3 heatColor(float t) {
    return saturate(float3(3.0 * t, 3.0 * t - 1.0, 3.0 * t - 2.0));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform MotionHeatmapParams* params) {
    if (any(threadId.xy >= params.size)) {
        return;
    }
    const PrimaryHit hit = decodePrimaryHit(params.hits[threadId.y * params.size.x + threadId.x]);
    PreviousSurface surface = previousMiss();
    if (hit.hit) {
        const GpuInstance instance = params.instances[hit.instance];
        surface = previousSurface(instance, params.geometries[instance.firstGeometry + hit.localGeometry], hit);
    }
    const float2 previousPixel = float2(threadId.xy) + 0.5 + gStorageImages[params.motion][threadId.xy].xy;

    PreviousFrame previous;
    previous.hits = params.previousHits;
    previous.instanceRemap = params.instanceRemap;
    previous.instanceRemapCount = params.instanceRemapCount;
    previous.viewToWorld = params.previousViewToWorld;
    previous.tanHalfFovY = params.previousTanHalfFovY;
    previous.size = params.size;
    previous.valid = params.previousValid != 0;

    float4 result = float4(kInvalidColor, -1.0);
    if (reprojectionValid(surface, previousPixel, previous, params.geometries, params.instances)) {
        const float3 warped = gTextures[params.previous]
                                  .SampleLevel(gSamplers[kLinearClampSampler], previousPixel / float2(params.size), 0.0)
                                  .rgb;
        const float3 current = gStorageImages[params.current][threadId.xy].rgb;
        const float difference = dot(abs(warped - current), float3(1.0 / 3.0));
        result = float4(heatColor(difference * kHeatmapGain), difference);
    }
    gStorageImages[params.output][threadId.xy] = result;
}
