#pragma once

// The radiance cache's entries on the host: a copy of shaders/core/RadianceCache.slang, function for function, for
// tests. The GPU tests check that the two agree, and the unit tests that these constants equal
// shaders/shared/CacheConstants.h's; see the shader module for the design and the sources.

#include "core/Math.h"

#include <cstdint>

namespace vcpt {

constexpr uint32_t kCacheFixedScaleLog2 = 12;
constexpr uint32_t kCacheSampleBoundLog2 = 22;
constexpr uint32_t kCacheCountCapLog2 = 10;
constexpr uint32_t kCacheSquareScaleLog2 = 2;
constexpr uint32_t kCacheHistoryFrames = 32;
constexpr uint32_t kCacheStaleFrames = 64;

constexpr float kCacheFixedScale = static_cast<float>(1U << kCacheFixedScaleLog2);
constexpr float kCacheSquareScale = static_cast<float>(1U << kCacheSquareScaleLog2);
constexpr uint32_t kCacheSampleBound = (1U << kCacheSampleBoundLog2) - 1;
constexpr uint32_t kCacheCountCap = 1U << kCacheCountCapLog2;
constexpr float kCacheOverflowUnit = static_cast<float>(1U << kCacheSampleBoundLog2);
constexpr float kCacheSampleLimit = static_cast<float>(kCacheSampleBound) / kCacheFixedScale;

// The value one sample adds.
struct CacheSampleWords {
    uint3 low{0, 0, 0};  // fixed point, each at most kCacheSampleBound
    uint3 high{0, 0, 0}; // overflow words (2^22 fixed units each), 0 with the clamp on
    uint32_t square = 0; // the squared luminance, fixed point, at most kCacheSampleBound
    bool valid = false;  // finite
};

// One entry's history.
struct CacheEntryState {
    float3 mean{0.0F, 0.0F, 0.0F}; // reflected radiance, stored units
    float weight = 0.0F;           // in samples
    float meanSquare = 0.0F;       // the mean squared luminance, stored units squared
    uint32_t stale = 0;            // frames without samples
    uint32_t age = 0;              // frames since the entry was made
};

// One entry's sums for the frame.
struct CacheFrameSums {
    uint3 low{0, 0, 0};
    uint32_t count = 0; // samples counted, dropped ones included
    uint3 high{0, 0, 0};
    uint32_t squares = 0;
};

float4 cacheDither(uint32_t seed, uint32_t entry);
CacheSampleWords cacheSampleWords(const float3& radiance, float exposure, bool clampSamples, uint32_t seed,
                                  uint32_t entry);
// accumulateCacheSample on one thread: the count first, then the words unless the count found the cap.
void accumulateCacheSample(CacheFrameSums& sums, const float3& radiance, float exposure, bool clampSamples,
                           uint32_t seed, uint32_t entry);
// `historyCap`, at least 0: history keeps at most that many times the frame's samples (an entry cut near a light
// change, M7 step 7); negative: no cap.
CacheEntryState resolveCacheEntry(const CacheEntryState& history, const CacheFrameSums& frame, float exposure,
                                  bool& evict, float historyCap = -1.0F);

} // namespace vcpt
