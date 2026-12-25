// Test shader: thread i runs every bsdf.Tables lookup at queries[i], for comparison with the host's interpolation.

import bsdf.Tables;

#include "shared/BsdfTestStructs.h"

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform BsdfTableLookupParams* params) {
    if (threadId.x >= params.count) {
        return;
    }
    const float4 query = params.queries[threadId.x];
    BsdfTableLookupResult result;
    result.energy = tableEnergy(params.tables, query.x, query.y);
    result.energyAverage = tableEnergyAverage(params.tables, query.y);
    result.fresnelAverage = tableFresnelAverage(params.tables, query.z);
    result.specular = tableSpecular(params.tables, query.x, query.y, query.z);
    result.specularAverage = tableSpecularAverage(params.tables, query.y, query.z);
    result.pad0 = 0.0;
    result.pad1 = 0.0;
    result.pad2 = 0.0;
    params.results[threadId.x] = result;
}
