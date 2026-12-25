// Test shader: thread i writes value + i to output[i]. The GPU tests use it to check pipelines, the push-constant
// parameter pointer, dispatch and readback.

#include "shared/TestStructs.h"

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform WriteValuesParams* params) {
    if (threadId.x < params.count) {
        params.output[threadId.x] = params.value + threadId.x;
    }
}
