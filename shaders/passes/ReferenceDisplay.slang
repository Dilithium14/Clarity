// Shows the reference mode's means: one component or their sum, in stored radiance, which the post pass (passes.Post)
// exposes, tone maps and encodes (decision 0059).

import core.Bindless;

#include "shared/Reference.h"

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform ReferenceDisplayParams* params) {
    if (any(threadId.xy >= params.size)) {
        return;
    }
    const float3 emission = gStorageImages[params.emission][threadId.xy].rgb;
    const float3 direct = gStorageImages[params.direct][threadId.xy].rgb;
    const float3 indirect = gStorageImages[params.indirect][threadId.xy].rgb;
    float3 radiance = emission + direct + indirect;
    if (params.component == VCPT_COMPONENT_EMISSION) {
        radiance = emission;
    } else if (params.component == VCPT_COMPONENT_DIRECT) {
        radiance = direct;
    } else if (params.component == VCPT_COMPONENT_INDIRECT) {
        radiance = indirect;
    }
    gStorageImages[params.output][threadId.xy] = float4(radiance, 1.0);
}
