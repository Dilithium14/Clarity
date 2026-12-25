#include "core/RadianceCache.h"

#include "core/HashGrid.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace vcpt {

namespace {

// Slang's isfinite on every channel.
bool allFinite(const float3& value) {
    return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
}

uint32_t ditheredRound(float x, float u) {
    const float whole = std::floor(x);
    return static_cast<uint32_t>(whole) + (u < x - whole ? 1U : 0U);
}

uint32_t ditheredWord(float value, float u) {
    return std::min(ditheredRound(value, u), kCacheSampleBound);
}

} // namespace

float4 cacheDither(uint32_t seed, uint32_t entry) {
    const uint4 hash = pcg4d({seed, entry, 0x43414348U, 0U});
    constexpr float kUnit = 1.0F / 16777216.0F;
    return {static_cast<float>(hash.x >> 8U) * kUnit, static_cast<float>(hash.y >> 8U) * kUnit,
            static_cast<float>(hash.z >> 8U) * kUnit, static_cast<float>(hash.w >> 8U) * kUnit};
}

CacheSampleWords cacheSampleWords(const float3& radiance, float exposure, bool clampSamples, uint32_t seed,
                                  uint32_t entry) {
    CacheSampleWords words;
    float3 value = radiance * exposure;
    words.valid = allFinite(value);
    if (!words.valid) {
        return words;
    }
    value = {.x = std::max(value.x, 0.0F), .y = std::max(value.y, 0.0F), .z = std::max(value.z, 0.0F)};
    const float largest = std::max({value.x, value.y, value.z});
    if (clampSamples && largest > kCacheSampleLimit) {
        value = value * (kCacheSampleLimit / largest);
    }
    const float4 u = cacheDither(seed, entry);
    const float3 scaled = value * kCacheFixedScale;
    const auto bound = static_cast<float>(kCacheSampleBound);
    const float3 low{std::min(scaled.x, bound), std::min(scaled.y, bound), std::min(scaled.z, bound)};
    words.low = {.x = ditheredWord(low.x, u.x), .y = ditheredWord(low.y, u.y), .z = ditheredWord(low.z, u.z)};
    if (!clampSamples) {
        const float3 rest = (scaled - low) / kCacheOverflowUnit;
        words.high = {.x = ditheredWord(std::min(rest.x, bound), u.x),
                      .y = ditheredWord(std::min(rest.y, bound), u.y),
                      .z = ditheredWord(std::min(rest.z, bound), u.z)};
    }
    const float l = luminance(value);
    words.square = ditheredWord(std::min(l * l * kCacheSquareScale, bound), u.w);
    return words;
}

void accumulateCacheSample(CacheFrameSums& sums, const float3& radiance, float exposure, bool clampSamples,
                           uint32_t seed, uint32_t entry) {
    const CacheSampleWords words = cacheSampleWords(radiance, exposure, clampSamples, seed, entry);
    if (!words.valid) {
        return;
    }
    const uint32_t previous = sums.count++;
    if (previous >= kCacheCountCap) {
        return;
    }
    sums.low = sums.low + words.low;
    sums.high = sums.high + words.high;
    sums.squares += words.square;
}

CacheEntryState resolveCacheEntry(const CacheEntryState& history, const CacheFrameSums& frame, float exposure,
                                  bool& evict, float historyCap) {
    CacheEntryState result = history;
    result.age = std::min(history.age + 1, 0xFFFFU);
    float weight = history.weight * (1.0F - (1.0F / static_cast<float>(kCacheHistoryFrames)));
    const auto samples = static_cast<float>(std::min(frame.count, kCacheCountCap));
    if (historyCap >= 0.0F) {
        weight = std::min(weight, historyCap * samples);
    }
    if (!(samples > 0.0F)) {
        result.weight = weight;
        result.stale = std::min(history.stale + 1, 0xFFFFU);
        evict = result.stale >= kCacheStaleFrames;
        return result;
    }
    evict = false;
    result.stale = 0;
    const float3 low{static_cast<float>(frame.low.x), static_cast<float>(frame.low.y), static_cast<float>(frame.low.z)};
    const float3 high{static_cast<float>(frame.high.x), static_cast<float>(frame.high.y),
                      static_cast<float>(frame.high.z)};
    const float3 sum = (low + (high * kCacheOverflowUnit)) / kCacheFixedScale;
    const float3 frameMean = sum / (samples * exposure);
    const float frameMeanSquare =
        static_cast<float>(frame.squares) / (kCacheSquareScale * samples * exposure * exposure);
    const float total = weight + samples;
    result.weight = total;
    result.mean = ((history.mean * weight) + (frameMean * samples)) / total;
    result.meanSquare = ((history.meanSquare * weight) + (frameMeanSquare * samples)) / total;
    return result;
}

} // namespace vcpt
