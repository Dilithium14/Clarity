// The real-time mode's reprojection view: the shared reprojection result (passes.Reprojection) as colors. Green where
// last frame's pixel shows the same surface, red where it doesn't (disocclusions, resets), and the brightness of the
// green follows how far the surface moved, so a still camera shows flat green. Blue rises as the footprint quality
// falls (core.Reprojection's footprintQuality: a surface stretched over more pixels than last frame), full at its floor.

import core.Bindless;
import core.Reprojection;

#include "shared/Realtime.h"

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform ReprojectionViewParams* params) {
    if (any(threadId.xy >= params.size)) {
        return;
    }
    const Reprojection reprojection = unpackReprojection(params.reprojection[threadId.y * params.size.x + threadId.x]);
    float3 color = float3(0.75, 0.08, 0.08);
    if (reprojection.valid) {
        const float moved = length(float2(reprojection.previousPixel) - float2(threadId.xy));
        const float stretched = saturate((1.0 - reprojection.quality) / 0.9);
        color = float3(0.05, 0.35 + 0.65 * saturate(moved / 16.0), 0.1 + 0.9 * stretched);
    }
    gStorageImages[params.output][threadId.xy] = float4(color, 1.0);
}
