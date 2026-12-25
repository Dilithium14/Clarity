// Test shader: copies one mip level of a bindless sampled image into a buffer, texel for texel (no filtering), so the
// GPU tests can compare uploaded block-compressed data with the cooker's own decode.

import core.Bindless;

#include "shared/TestStructs.h"

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform ReadTextureParams* params) {
    if (any(threadId.xy >= params.size)) {
        return;
    }
    // One texture for the whole dispatch, so the index is uniform.
    const float4 texel = gTextures[params.texture].Load(int3(int2(threadId.xy), params.mipLevel));
    params.output[threadId.y * params.size.x + threadId.x] = texel;
}
