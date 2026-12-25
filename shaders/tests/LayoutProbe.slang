// Test shader: reads every field of LayoutProbeParams through the parameter pointer and writes it back as floats, so
// the GPU test can check the generated code's layout (not just reflection's) and the matrix storage order: with
// column vectors and row-major storage, mul(M, v) is M * v and M[1][3] is row 1, column 3 (decision 0005).

#include "shared/TestStructs.h"

[shader("compute")]
[numthreads(1, 1, 1)]
void main(uniform LayoutProbeParams* params) {
    float* result = params.output;
    result[0] = params.first;
    result[1] = params.vector3.x;
    result[2] = params.vector3.y;
    result[3] = params.vector3.z;
    result[4] = params.afterVector3;

    const float4 transformed = mul(params.transform, params.column);
    result[5] = transformed.x;
    result[6] = transformed.y;
    result[7] = transformed.z;
    result[8] = transformed.w;
    result[9] = params.transform[1][3];

    const float3 moved = mul(params.affine, params.column);
    result[10] = moved.x;
    result[11] = moved.y;
    result[12] = moved.z;
    result[13] = params.affine[2][3];

    result[14] = float(params.pair.x);
    result[15] = float(params.pair.y);
    result[16] = float(params.signedValue);
}
