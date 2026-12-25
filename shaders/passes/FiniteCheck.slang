// The NaN and Inf check (plan: Debugging, "a NaN and Inf detection pass runs after each lighting pass and reports the
// first bad pixel along with the pass that produced it"): one thread per pixel of an RGBA float image. The first check
// of the frame to find a non-finite pixel claims the report with a compare-exchange and writes that pixel; checks run
// in pass order, so the claim names the earliest pass that went wrong.

import core.Bindless;

#include "shared/FiniteCheck.h"

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform FiniteCheckParams* params) {
    if (any(threadId.xy >= params.size)) {
        return;
    }
    const float4 value = gStorageImages[params.image][threadId.xy];
    if (all(isfinite(value))) {
        return;
    }
    InterlockedAdd(params.report.badPixels, 1u);
    uint previous;
    InterlockedCompareExchange(params.report.check, 0u, params.check + 1u, previous);
    if (previous == 0u) {
        params.report.x = threadId.x;
        params.report.y = threadId.y;
        params.report.value = value;
    }
}
