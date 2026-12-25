// Test shader: writes color * (x, y, 1, 1) to every pixel of a bindless storage image. The GPU tests use it to check
// the bindless set, the storage image layout the graph provides, and readback through a copy.

import core.Bindless;
#include "shared/TestStructs.h"

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform WriteImageParams* params) {
    if (all(threadId.xy < params.size)) {
        gStorageImages[params.image][threadId.xy] = params.color * float4(float(threadId.x), float(threadId.y), 1, 1);
    }
}
