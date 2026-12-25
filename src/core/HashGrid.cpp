#include "core/HashGrid.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>

namespace vcpt {

namespace {

constexpr float kCacheCellLimit = 1073741824.0F;

// 2^exponent, built from its bits as the shader does.
float powerOfTwo(int32_t exponent) {
    return std::bit_cast<float>(static_cast<uint32_t>(127 + exponent) << 23U);
}

int32_t cacheCellCoordinate(float scaled) {
    const float floored = std::floor(scaled);
    return static_cast<int32_t>(floored >= -kCacheCellLimit ? std::min(floored, kCacheCellLimit) : -kCacheCellLimit);
}

} // namespace

uint4 pcg4d(uint4 v) {
    v.x = (v.x * 1664525U) + 1013904223U;
    v.y = (v.y * 1664525U) + 1013904223U;
    v.z = (v.z * 1664525U) + 1013904223U;
    v.w = (v.w * 1664525U) + 1013904223U;
    v.x += v.y * v.w;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v.w += v.y * v.z;
    v.x ^= v.x >> 16U;
    v.y ^= v.y >> 16U;
    v.z ^= v.z >> 16U;
    v.w ^= v.w >> 16U;
    v.x += v.y * v.w;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v.w += v.y * v.z;
    return v;
}

int32_t cacheLevel(float distance) {
    const float lowest = powerOfTwo(kCacheMinLevel);
    const float highest = powerOfTwo(kCacheMaxLevel);
    const float clamped = distance >= lowest ? std::min(distance, highest) : lowest;
    return static_cast<int32_t>((std::bit_cast<uint32_t>(clamped) >> 23U) & 0xFFU) - 127;
}

float cacheCellScale(int32_t level, float cellsPerDistance) {
    return cellsPerDistance * powerOfTwo(-level);
}

float cacheCellSize(int32_t level, float cellsPerDistance) {
    return powerOfTwo(level) / cellsPerDistance;
}

uint32_t cacheOctant(const float3& normal) {
    return (normal.x > -kCacheOctantBias ? 1U : 0U) | (normal.y > -kCacheOctantBias ? 2U : 0U) |
           (normal.z > -kCacheOctantBias ? 4U : 0U);
}

CacheKey cacheKey(const float3& position, float distance, const float3& normal, float cellsPerDistance) {
    const int32_t level = cacheLevel(distance);
    const float scale = cacheCellScale(level, cellsPerDistance);
    return {.cell = {cacheCellCoordinate(position.x * scale), cacheCellCoordinate(position.y * scale),
                     cacheCellCoordinate(position.z * scale)},
            .levelAndOctant = (static_cast<uint32_t>(level - kCacheMinLevel) << 3U) | cacheOctant(normal)};
}

CacheHashes cacheHashes(const CacheKey& key) {
    const uint4 hash = pcg4d({static_cast<uint32_t>(key.cell.x), static_cast<uint32_t>(key.cell.y),
                              static_cast<uint32_t>(key.cell.z), key.levelAndOctant});
    return {.slot = hash.x, .fingerprint = hash.y != 0 ? hash.y : 1U};
}

uint32_t findCacheEntry(std::span<const uint32_t> fingerprints, uint32_t capacityMask, const CacheHashes& hashes) {
    for (uint32_t i = 0; i < kCacheProbeWindow; ++i) {
        const uint32_t slot = (hashes.slot + i) & capacityMask;
        if (fingerprints[slot] == hashes.fingerprint) {
            return slot;
        }
    }
    return kNoCacheEntry;
}

uint32_t insertCacheEntry(std::span<uint32_t> fingerprints, uint32_t capacityMask, const CacheHashes& hashes) {
    const uint32_t found = findCacheEntry(fingerprints, capacityMask, hashes);
    if (found != kNoCacheEntry) {
        return found;
    }
    for (uint32_t i = 0; i < kCacheProbeWindow; ++i) {
        const uint32_t slot = (hashes.slot + i) & capacityMask;
        if (fingerprints[slot] == 0) {
            fingerprints[slot] = hashes.fingerprint;
            return slot;
        }
    }
    return kNoCacheEntry;
}

} // namespace vcpt
