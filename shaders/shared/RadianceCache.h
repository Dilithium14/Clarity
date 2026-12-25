#ifndef VCPT_SHARED_RADIANCE_CACHE_H
#define VCPT_SHARED_RADIANCE_CACHE_H

// The radiance cache's buffers as the GPU sees them, and its passes' parameters (plan: Real-time frame pipeline, pass
// 9; the design notes; decisions 0052 and 0053). Its constants are in
// shared/CacheConstants.h. shared/Realtime.h includes it (RestirParams holds the cache), so a module that imports
// passes.RestirCommon has these structs already and must not include this header again. core.HashGrid and
// core.RadianceCache take plain pointers.

#include "shared/CacheConstants.h"
#include "shared/Prelude.h"

VCPT_SHARED_BEGIN

// The cache's buffers, each with one element per entry (capacityMask + 1 entries).
struct GpuRadianceCache {
    VCPT_PTR(uint32_t) fingerprints; // 0: empty
    VCPT_PTR(uint32_t) accumulation; // 4 words: this frame's r, g, b sums (fixed point) and sample count
    VCPT_PTR(uint32_t) squares;      // this frame's squared luminance sum (fixed point)
    VCPT_PTR(uint32_t) overflow;     // 4 words: r, g, b sums at 2^-18 of the scale; unused (0) with the clamp on
    VCPT_PTR(float4) resolved;       // the mean reflected radiance (stored units) and history's weight in samples
    VCPT_PTR(uint2)
    moments;                  // the mean squared luminance (float bits, stored units squared), and a word of
                              // three fields laid out in shared/CacheConstants.h (above VCPT_CACHE_FRAME_COUNT_SHIFT)
    VCPT_PTR(uint32_t) stats; // VCPT_CACHE_STAT_WORDS words for the frame, cleared before training
    VCPT_PTR(uint32_t) cuts;  // VCPT_CACHE_CUT_* bits per entry, set by training near a light change this frame
    uint32_t capacityMask;
    uint32_t clampSamples; // 1: the per-sample clamp (an approximation switch); 0: overflow sums take the excess
};

// tests.RadianceCache: case i is a sample, samples[i] (radiance in stored units, and the exposure in w), with
// seeds[i] (its dither seed and entry). With `accumulate` 0, its words (core.RadianceCache's cacheSampleWords, the
// clamp as cache.clampSamples says) go to words[2i] (low and valid) and words[2i + 1] (high and square); with 1, it is
// accumulated into `cache`. Here rather than in shared/TestStructs.h, since it holds a GpuRadianceCache.
struct CacheAccumulateTestParams {
    GpuRadianceCache cache;
    VCPT_PTR(float4) samples;
    VCPT_PTR(uint2) seeds;
    VCPT_PTR(uint4) words;
    uint32_t count;
    uint32_t accumulate;
};

// passes.CacheResolve: one thread per entry, folding this frame's accumulation into its resolved history and clearing
// the accumulation, or evicting the entry.
struct CacheResolveParams {
    GpuRadianceCache cache;
    float exposure; // this frame's, which the accumulated samples were pre-exposed by
    // An entry marked near a light change keeps at most this many times the frame's samples of history: a group's
    // change, emitters that moved, geometry that moved (decision 0097).
    uint32_t lightChangeHistory;
    uint32_t movingLightHistory;
    uint32_t occluderHistory;
    // 1: training thinned coarse cells by their last frame's count (VCPT_CACHE_COARSE_THINNING_BIT), so the count
    // stored for the next frame is scaled back to the samples that arrived before thinning (decision 0230).
    uint32_t coarseThinning;
    uint32_t pad0;
};

VCPT_SHARED_END

#ifndef __SLANG__

namespace vcpt::shared {

static_assert(sizeof(GpuRadianceCache) == 72);
static_assert(sizeof(CacheResolveParams) == 96);
static_assert(sizeof(CacheAccumulateTestParams) == 104);

inline constexpr std::array kGpuRadianceCacheFields = {
    VCPT_FIELD(GpuRadianceCache, fingerprints), VCPT_FIELD(GpuRadianceCache, accumulation),
    VCPT_FIELD(GpuRadianceCache, squares),      VCPT_FIELD(GpuRadianceCache, overflow),
    VCPT_FIELD(GpuRadianceCache, resolved),     VCPT_FIELD(GpuRadianceCache, moments),
    VCPT_FIELD(GpuRadianceCache, stats),        VCPT_FIELD(GpuRadianceCache, cuts),
    VCPT_FIELD(GpuRadianceCache, capacityMask), VCPT_FIELD(GpuRadianceCache, clampSamples),
};
inline constexpr StructLayout kGpuRadianceCacheLayout{
    .name = "GpuRadianceCache",
    .module = "passes.CacheResolve",
    .size = sizeof(GpuRadianceCache),
    .fields = kGpuRadianceCacheFields,
};

inline constexpr std::array kCacheAccumulateTestParamsFields = {
    VCPT_FIELD(CacheAccumulateTestParams, cache), VCPT_FIELD(CacheAccumulateTestParams, samples),
    VCPT_FIELD(CacheAccumulateTestParams, seeds), VCPT_FIELD(CacheAccumulateTestParams, words),
    VCPT_FIELD(CacheAccumulateTestParams, count), VCPT_FIELD(CacheAccumulateTestParams, accumulate),
};
inline constexpr StructLayout kCacheAccumulateTestParamsLayout{
    .name = "CacheAccumulateTestParams",
    .module = "tests.RadianceCache",
    .size = sizeof(CacheAccumulateTestParams),
    .fields = kCacheAccumulateTestParamsFields,
};

inline constexpr std::array kCacheResolveParamsFields = {
    VCPT_FIELD(CacheResolveParams, cache),
    VCPT_FIELD(CacheResolveParams, exposure),
    VCPT_FIELD(CacheResolveParams, lightChangeHistory),
    VCPT_FIELD(CacheResolveParams, movingLightHistory),
    VCPT_FIELD(CacheResolveParams, occluderHistory),
    VCPT_FIELD(CacheResolveParams, coarseThinning),
    VCPT_FIELD(CacheResolveParams, pad0),
};
inline constexpr StructLayout kCacheResolveParamsLayout{
    .name = "CacheResolveParams",
    .module = "passes.CacheResolve",
    .size = sizeof(CacheResolveParams),
    .fields = kCacheResolveParamsFields,
};

} // namespace vcpt::shared

#endif

#endif
