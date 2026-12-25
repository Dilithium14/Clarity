// The timing prototype's resolve (shared/Prototype.h): the direct pass's result plus the indirect pass's, upsampled
// from its resolution by taking each pixel's block (decision 0021), written to the display. A stand-in for the
// denoiser and post, which will upsample properly.

import core.Bindless;

#include "shared/Prototype.h"

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform PrototypeParams* params) {
    if (any(threadId.xy >= params.size)) {
        return;
    }
    const float3 direct = gStorageImages[params.direct][threadId.xy].rgb;
    const float3 indirect = gStorageImages[params.indirect][threadId.xy / params.indirectScale].rgb;
    const float3 total = (direct + indirect) * 0.25; // a fixed dim exposure: only that it's written matters
    gStorageImages[params.output][threadId.xy] = float4(saturate(total / (1.0 + total)), 1.0);
}
