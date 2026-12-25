// Test shader: folds a storage image into a running mean held in a buffer, as the reference mode accumulates its
// samples: sample n weighs 1 / (n + 1), and sample 0 overwrites whatever the buffer held. The mean's alpha is that of
// the squared luminance, so a test gets each pixel's variance over the frames from one readback.

import core.Bindless;
#include "shared/TestStructs.h"

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform AccumulateImageParams* params) {
    if (any(threadId.xy >= params.size)) {
        return;
    }
    const uint index = threadId.y * params.size.x + threadId.x;
    float4 value = gStorageImages[params.image][threadId.xy];
    const float luminance = dot(value.rgb, float3(0.2126, 0.7152, 0.0722));
    value.a = luminance * luminance;
    const float4 mean = params.sampleIndex == 0 ? float4(0.0) : params.mean[index];
    params.mean[index] = mean + (value - mean) / float(params.sampleIndex + 1);
}
