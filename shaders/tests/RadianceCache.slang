// Test shader: core.RadianceCache's sample words for the host's cases, or the cases accumulated into one cache at once,
// so the host copy (core/RadianceCache.h) is checked against the GPU's and the guards under concurrent atomics.

import core.RadianceCache;

#include "shared/RadianceCache.h"

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform CacheAccumulateTestParams* params) {
    if (threadId.x >= params.count) {
        return;
    }
    const float4 input = params.samples[threadId.x];
    const uint2 seed = params.seeds[threadId.x];
    if (params.accumulate != 0) {
        const GpuRadianceCache cache = params.cache;
        accumulateCacheSample(cache.accumulation, cache.squares, cache.overflow, cache.clampSamples != 0, seed.y,
                              input.xyz, input.w, seed.x);
        return;
    }
    const CacheSampleWords words =
        cacheSampleWords(input.xyz, input.w, params.cache.clampSamples != 0, seed.x, seed.y);
    params.words[2 * threadId.x] = uint4(words.low, words.valid ? 1u : 0u);
    params.words[2 * threadId.x + 1] = uint4(words.high, words.square);
}
