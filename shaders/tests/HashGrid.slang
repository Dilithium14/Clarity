// Test shader: core.HashGrid's key, level and hashes for the host's cases, and optionally every case inserted into one
// table at once, so the host copy (core/HashGrid.h) is checked against the GPU's and concurrent insertion against the
// host's find.

import core.HashGrid;

#include "shared/TestStructs.h"

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform HashGridTestParams* params) {
    if (threadId.x >= params.count) {
        return;
    }
    const float4 point = params.points[threadId.x];
    const CacheKey key = cacheKey(point.xyz, point.w, params.normals[threadId.x].xyz, params.cellsPerDistance);
    const CacheHashes hashes = cacheHashes(key);
    params.keys[2 * threadId.x] = uint4(uint(cacheLevel(point.w)), key.levelAndOctant, hashes.slot, hashes.fingerprint);
    params.keys[2 * threadId.x + 1] = uint4(uint3(key.cell), 0u);
    if (params.insert != 0) {
        params.slots[threadId.x] = insertCacheEntry(params.fingerprints, params.capacityMask, hashes);
    }
}
