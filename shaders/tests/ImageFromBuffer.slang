// Test shader: copies one float4 per pixel, row by row, from a buffer into a bindless storage image, so a GPU test can
// put a known image in front of a pass (auto-exposure's, the post pass).

import core.Bindless;
#include "shared/TestStructs.h"

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform ImageFromBufferParams* params) {
    if (all(threadId.xy < params.size)) {
        gStorageImages[params.image][threadId.xy] = params.values[threadId.y * params.size.x + threadId.x];
    }
}
