// The radiance cache's resolve (plan: Real-time frame pipeline, pass 9, "A resolve pass blends new samples into each
// entry with hysteresis"; the design notes, "Resolve"; decision 0052): one thread per
// entry folds the frame's accumulation into its history (core.RadianceCache's resolveCacheEntry) and clears the
// accumulation, or evicts the entry once it has gone too long without samples. It runs after the frame's last write
// to the cache and before any read of the resolved values, so no insert, accumulation or query shares its dispatch.

import core.RadianceCache;

#include "shared/RadianceCache.h"

// The group's live entries after the resolve, entries whose frame count passed the cap and the samples they dropped,
// added to the frame's statistics once per group.
groupshared uint gLive;
groupshared uint gCapped;
groupshared uint gDropped;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uint groupIndex: SV_GroupIndex, uniform CacheResolveParams* params) {
    if (groupIndex == 0) {
        gLive = 0;
        gCapped = 0;
        gDropped = 0;
    }
    GroupMemoryBarrierWithGroupSync();
    // The count is added before the cap is checked (core.RadianceCache's accumulateCacheSample), so past the cap it
    // counts the dropped samples too. Read before the resolve clears it.
    const GpuRadianceCache cache = params.cache;
    const uint count = threadId.x <= cache.capacityMask ? cache.accumulation[kCacheAccumulationWords * threadId.x + 3]
                                                        : 0u;
    if (count > kCacheCountCap) {
        InterlockedAdd(gCapped, 1u);
        InterlockedAdd(gDropped, count - kCacheCountCap);
    }
    const bool survives = resolveEntry(params, threadId.x);
    if (survives) {
        InterlockedAdd(gLive, 1u);
    }
    GroupMemoryBarrierWithGroupSync();
    if (groupIndex == 0 && params.cache.stats != nullptr) {
        if (gLive != 0) {
            InterlockedAdd(params.cache.stats[VCPT_CACHE_STAT_LIVE], gLive);
        }
        if (gCapped != 0) {
            InterlockedAdd(params.cache.stats[VCPT_CACHE_STAT_CAPPED], gCapped);
            InterlockedAdd(params.cache.stats[VCPT_CACHE_STAT_DROPPED], gDropped);
        }
    }
}

// Resolves one entry; whether it is live afterwards.
bool resolveEntry(CacheResolveParams* params, uint entry) {
    const GpuRadianceCache cache = params.cache;
    const bool live = entry <= cache.capacityMask && cache.fingerprints[entry] != 0u;
    if (!live) {
        return false; // an empty slot's words are all 0: samples only go to entries inserted earlier in the frame
    }
    const uint base = kCacheAccumulationWords * entry;
    CacheFrameSums frame;
    frame.low = uint3(cache.accumulation[base], cache.accumulation[base + 1], cache.accumulation[base + 2]);
    frame.count = cache.accumulation[base + 3];
    frame.squares = cache.squares[entry];
    frame.high = cache.clampSamples != 0
                     ? uint3(0u)
                     : uint3(cache.overflow[base], cache.overflow[base + 1], cache.overflow[base + 2]);

    const float4 resolved = cache.resolved[entry];
    const uint2 moments = cache.moments[entry];
    CacheEntryState history;
    history.mean = resolved.xyz;
    history.weight = resolved.w;
    history.meanSquare = asfloat(moments.x);
    history.stale = moments.y & 0xFFu;
    history.age = moments.y >> 16;

    // Near a light change this frame, history's samples were drawn for the old light (M7 step 7).
    const uint cut = takeCacheCut(cache.cuts, entry);
    float historyCap = -1.0;
    if ((cut & VCPT_CACHE_CUT_GROUP) != 0u) {
        historyCap = float(params.lightChangeHistory);
    }
    if ((cut & VCPT_CACHE_CUT_MOVED) != 0u) {
        historyCap = historyCap < 0.0 ? float(params.movingLightHistory)
                                      : min(historyCap, float(params.movingLightHistory));
    }
    if ((cut & VCPT_CACHE_CUT_OCCLUDER) != 0u) { // near geometry that moved (decision 0097)
        historyCap = historyCap < 0.0 ? float(params.occluderHistory) : min(historyCap, float(params.occluderHistory));
    }
    bool evict;
    const CacheEntryState result =
        resolveCacheEntry(history, frame, params.exposure, historyCap, evict);
    if (evict) {
        cache.fingerprints[entry] = 0u;
        cache.resolved[entry] = float4(0.0);
        cache.moments[entry] = uint2(0u);
    } else {
        cache.resolved[entry] = float4(result.mean, result.weight);
        // The frame's count with the samples the cap dropped, for the next frame's thinning (decision 0230).
        // Thinned samples never reach the count, so where training thinned this entry (its last count past the
        // target, coarseSampleKept's test) the kept count is scaled back by last over the target, the samples that
        // arrived: stored as kept, a cell over the target thinned one frame and met the cap the next, alternately.
        // An entry that also takes unthinned writes (as another surface's fine cell) reads high, which thins it more,
        // never toward the cap. Rounded up, so a growing cell's thinning errs toward fewer samples than the cap.
        const uint countUnit = 1u << VCPT_CACHE_FRAME_COUNT_SHIFT;
        const uint last = ((moments.y >> 8) & 0xFFu) << VCPT_CACHE_FRAME_COUNT_SHIFT;
        float arrived = float(frame.count);
        if (params.coarseThinning != 0u && last > VCPT_CACHE_THIN_TARGET) {
            arrived *= float(last) / float(VCPT_CACHE_THIN_TARGET);
        }
        const uint frameCount = uint(min(ceil(arrived / float(countUnit)), 255.0));
        cache.moments[entry] = uint2(asuint(result.meanSquare), result.stale | (frameCount << 8) | (result.age << 16));
    }
    for (uint i = 0; i < kCacheAccumulationWords; ++i) {
        cache.accumulation[base + i] = 0u;
    }
    cache.squares[entry] = 0u;
    if (cache.clampSamples == 0) {
        for (uint i = 0; i < kCacheAccumulationWords; ++i) {
            cache.overflow[base + i] = 0u;
        }
    }
    return !evict;
}
