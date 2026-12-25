// Test shader: writes 1 to every pixel of a bindless storage image except one, which gets a NaN or an Inf from the
// host. The GPU tests use it to check that passes.FiniteCheck finds exactly that pixel.

import core.Bindless;
#include "shared/TestStructs.h"

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform FiniteInjectParams* params) {
    if (all(threadId.xy < params.size)) {
        gStorageImages[params.image][threadId.xy] = all(threadId.xy == params.bad) ? params.badValue : float4(1.0);
    }
}
