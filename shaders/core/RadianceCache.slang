// The radiance cache's entries (plan: Real-time frame pipeline, pass 9; the design notes,
// "Accumulation in fixed point" and "Resolve"; decision 0052): samples accumulate into an entry with 32-bit integer
// atomics on pre-exposed fixed-point values, and once a frame the resolve folds the frame's sums into the entry's
// history. core/RadianceCache.h is the host's copy of every function here, and the GPU tests compare the two.
//
// Fixed point needs guards against silent wraparound, which the NaN pass can't see (plan: pass 9): one named scale, a
// per-sample bound, and a per-entry count cap chosen so no 32-bit sum can pass 2^32 (shared/RadianceCache.h). Rounding
// is dithered, ⌊v · S + u⌋ with u uniform in [0, 1), so the sums stay unbiased however dim the light.
// Sources: SHaRC 1.8.3, SharcCommon.h (structure only, decision 0030: integer atomics of radiance times a fixed scale
// plus a sample count; a sample-count-weighted blend into history capped at a number of frames; eviction after frames
// without samples); Binder, Fricke and Keller, "Massively Parallel Path Space Filtering", MCQMC 2018, arXiv
// 1902.05942, §3.4.1 (blending history adaptively between temporal integration and none where the light changed).

// Plain pointers rather than shared/RadianceCache.h's GpuRadianceCache, whose struct lives in the modules that include
// that header (passes.RestirCommon through shared/Realtime.h, passes.CacheResolve).

import core.HashGrid;
#include "shared/CacheConstants.h"

static const float kCacheFixedScale = float(1u << VCPT_CACHE_FIXED_SCALE_LOG2);
static const float kCacheSquareScale = float(1u << VCPT_CACHE_SQUARE_SCALE_LOG2);
static const uint kCacheSampleBound = (1u << VCPT_CACHE_SAMPLE_BOUND_LOG2) - 1u;
static const uint kCacheCountCap = 1u << VCPT_CACHE_COUNT_CAP_LOG2;
// An overflow word counts 2^22 fixed units.
static const float kCacheOverflowUnit = float(1u << VCPT_CACHE_SAMPLE_BOUND_LOG2);
// The per-sample clamp's limit on the largest channel, pre-exposed: the bound in display whites.
static const float kCacheSampleLimit = float((1u << VCPT_CACHE_SAMPLE_BOUND_LOG2) - 1u) / kCacheFixedScale;
static const uint kCacheAccumulationWords = VCPT_CACHE_ACCUMULATION_WORDS;

// Four dither values in [0, 1) for a sample, from its seed and entry.
float4 cacheDither(uint seed, uint entry) {
    const uint4 hash = pcg4d(uint4(seed, entry, 0x43414348u, 0u));
    return float4(hash >> 8u) * (1.0 / 16777216.0);
}

// ⌊x⌋, plus 1 with probability frac(x): its mean is x exactly. Adding u to x first would round in float once x is
// large (at 2^17, u above 1 - 2^-7 rounds to 1), which biases the sum.
uint ditheredRound(float x, float u) {
    const float whole = floor(x);
    return uint(whole) + (u < x - whole ? 1u : 0u);
}

// Rec. 709 luminance, as core/Math.h's.
float cacheLuminance(float3 rgb) {
    return 0.2126 * rgb.x + 0.7152 * rgb.y + 0.0722 * rgb.z;
}

// The value one sample adds, its parts and dithers computed as accumulateCacheSample does (the GPU tests read them).
struct CacheSampleWords {
    uint3 low;      // fixed point, each at most kCacheSampleBound
    uint3 high;     // overflow words (2^22 fixed units each), 0 with the clamp on
    uint square;    // the squared luminance, fixed point, at most kCacheSampleBound
    bool valid;     // finite: a sample with NaN or infinity in it is dropped, not counted
};

// A sample's words: `radiance` in stored units (invariant 6), pre-exposed by `exposure`. With `clampSamples` the color
// is scaled down so its largest channel stays within the bound (1024 times display white; a bias the switch measures);
// without, the part above the bound goes to the overflow words, dithered as well, up to 2^22 of them per channel
// (4 billion times display white, past which it clamps).
CacheSampleWords cacheSampleWords(float3 radiance, float exposure, bool clampSamples, uint seed, uint entry) {
    CacheSampleWords words;
    words.low = uint3(0u);
    words.high = uint3(0u);
    words.square = 0u;
    float3 value = radiance * exposure;
    words.valid = all(isfinite(value));
    if (!words.valid) {
        return words;
    }
    value = max(value, float3(0.0));
    const float largest = max(value.x, max(value.y, value.z));
    if (clampSamples && largest > kCacheSampleLimit) {
        value *= kCacheSampleLimit / largest;
    }
    const float4 u = cacheDither(seed, entry);
    const float3 scaled = value * kCacheFixedScale;
    const float bound = float(kCacheSampleBound);
    const float3 low = min(scaled, float3(bound));
    words.low = min(uint3(ditheredRound(low.x, u.x), ditheredRound(low.y, u.y), ditheredRound(low.z, u.z)),
                    uint3(kCacheSampleBound));
    if (!clampSamples) {
        const float3 rest = min((scaled - low) / kCacheOverflowUnit, float3(bound));
        words.high = min(uint3(ditheredRound(rest.x, u.x), ditheredRound(rest.y, u.y), ditheredRound(rest.z, u.z)),
                         uint3(kCacheSampleBound));
    }
    const float l = cacheLuminance(value);
    words.square = min(ditheredRound(min(l * l * kCacheSquareScale, bound), u.w), kCacheSampleBound);
    return words;
}

// Adds one sample to `entry`'s sums (GpuRadianceCache's accumulation, squares and overflow buffers). The count goes
// first: a sample whose count found the cap is dropped, which with the per-sample bound keeps every 32-bit sum below
// 2^32. A non-finite sample is dropped uncounted. Returns whether it was added.
bool accumulateCacheSample(uint* accumulation, uint* squares, uint* overflow, bool clampSamples, uint entry,
                           float3 radiance, float exposure, uint seed) {
    const CacheSampleWords words = cacheSampleWords(radiance, exposure, clampSamples, seed, entry);
    if (!words.valid) {
        return false;
    }
    const uint base = kCacheAccumulationWords * entry;
    uint previous;
    InterlockedAdd(accumulation[base + 3], 1u, previous);
    if (previous >= kCacheCountCap) {
        return false;
    }
    InterlockedAdd(accumulation[base], words.low.x);
    InterlockedAdd(accumulation[base + 1], words.low.y);
    InterlockedAdd(accumulation[base + 2], words.low.z);
    InterlockedAdd(squares[entry], words.square);
    if (any(words.high != uint3(0u))) {
        InterlockedAdd(overflow[base], words.high.x);
        InterlockedAdd(overflow[base + 1], words.high.y);
        InterlockedAdd(overflow[base + 2], words.high.z);
    }
    return true;
}

// Marks `entry` with the cut bits (VCPT_CACHE_CUT_*) for the kinds of light change in `changes`
// (VCPT_LIGHT_CHANGE_*, the same bits).
void markCacheCut(uint* cuts, uint entry, uint changes) {
    const uint bits = changes & (VCPT_CACHE_CUT_GROUP | VCPT_CACHE_CUT_MOVED | VCPT_CACHE_CUT_OCCLUDER);
    if (bits != 0u) {
        InterlockedOr(cuts[entry / VCPT_CACHE_CUTS_PER_WORD],
                      bits << ((entry % VCPT_CACHE_CUTS_PER_WORD) * VCPT_CACHE_CUT_BITS));
    }
}

// `entry`'s cut bits (VCPT_CACHE_CUT_*), cleared.
uint takeCacheCut(uint* cuts, uint entry) {
    const uint shift = (entry % VCPT_CACHE_CUTS_PER_WORD) * VCPT_CACHE_CUT_BITS;
    const uint mask = ((1u << VCPT_CACHE_CUT_BITS) - 1u) << shift;
    const uint word = cuts[entry / VCPT_CACHE_CUTS_PER_WORD];
    if ((word & mask) == 0u) {
        return 0u;
    }
    InterlockedAnd(cuts[entry / VCPT_CACHE_CUTS_PER_WORD], ~mask);
    return (word & mask) >> shift;
}

// One entry's history, as the resolve reads and writes it.
struct CacheEntryState {
    float3 mean;       // reflected radiance, stored units
    float weight;      // history's weight, in samples
    float meanSquare;  // the mean squared luminance, stored units squared
    uint stale;        // frames without samples
    uint age;          // frames since the entry was made
};

// One entry's sums for the frame.
struct CacheFrameSums {
    uint3 low;
    uint count; // samples counted, dropped ones included
    uint3 high;
    uint squares;
};

// The resolve of one entry (passes.CacheResolve): history's weight shrinks by 1/kHistoryFrames, or to `historyCap` times
// the frame's samples near a light change (negative: no cap), then the frame's mean joins it by sample count. Without
// samples, the mean stays and the entry ages toward eviction. `evict` is set once it has gone VCPT_CACHE_STALE_FRAMES
// frames without.
CacheEntryState resolveCacheEntry(CacheEntryState history, CacheFrameSums frame, float exposure, float historyCap,
                                  out bool evict) {
    CacheEntryState result = history;
    result.age = min(history.age + 1u, 0xFFFFu);
    float weight = history.weight * (1.0 - 1.0 / float(VCPT_CACHE_HISTORY_FRAMES));
    const float samples = float(min(frame.count, kCacheCountCap));
    if (historyCap >= 0.0) {
        weight = min(weight, historyCap * samples);
    }
    if (!(samples > 0.0)) {
        result.weight = weight;
        result.stale = min(history.stale + 1u, 0xFFu); // 8 bits of the moments word (shared/CacheConstants.h)
        evict = result.stale >= VCPT_CACHE_STALE_FRAMES;
        return result;
    }
    evict = false;
    result.stale = 0u;
    const float3 sum = (float3(frame.low) + float3(frame.high) * kCacheOverflowUnit) / kCacheFixedScale;
    const float3 frameMean = sum / (samples * exposure);
    const float frameMeanSquare = float(frame.squares) / (kCacheSquareScale * samples * exposure * exposure);
    const float total = weight + samples;
    result.weight = total;
    result.mean = (history.mean * weight + frameMean * samples) / total;
    result.meanSquare = (history.meanSquare * weight + frameMeanSquare * samples) / total;
    return result;
}
