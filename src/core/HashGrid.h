#pragma once

// The radiance cache's hash grid on the host: a copy of shaders/core/HashGrid.slang, function for function, for tests
// and host code that needs the same keys. The GPU tests check that the two agree, and the unit tests that these
// constants equal shaders/shared/CacheConstants.h's; see the shader module for the design and the sources.

#include "core/Math.h"

#include <cstdint>
#include <span>

namespace vcpt {

constexpr uint32_t kCacheCapacityLog2 = 21;
constexpr uint32_t kCacheProbeWindow = 8;
constexpr float kCachePixelsPerCell = 25.0F;
// The cells per unit of distance at 1440p with a 60-degree view: the unit tests' scale.
constexpr float kCacheCellsPerDistance1440p = 50.0F;
constexpr int32_t kCacheMinLevel = -3;
constexpr int32_t kCacheMaxLevel = 15;
constexpr float kCacheOctantBias = 1e-3F;
constexpr uint32_t kNoCacheEntry = 0xFFFFFFFFU;

// A cell's logical key.
struct CacheKey {
    int3 cell{0, 0, 0};          // the position in cells of the key's level
    uint32_t levelAndOctant = 0; // (level - kCacheMinLevel) << 3 | the normal's octant
};

// The key's two hashes: its home slot (before masking by the capacity) and its fingerprint, never 0.
struct CacheHashes {
    uint32_t slot = 0;
    uint32_t fingerprint = 0;
};

// Jarzynski and Olano's pcg4d.
uint4 pcg4d(uint4 v);

// floor(log2(distance)), clamped to the level range, from the float's exponent; NaN takes the lowest level.
int32_t cacheLevel(float distance);
// Cells per meter at a level, and a cell's width in meters.
float cacheCellScale(int32_t level, float cellsPerDistance);
float cacheCellSize(int32_t level, float cellsPerDistance);
// One bit per normal component above -kCacheOctantBias (x in bit 0, y in 1, z in 2).
uint32_t cacheOctant(const float3& normal);
// The key of a surface point at `distance` from the camera, with `normal` its geometric normal on the arriving side.
CacheKey cacheKey(const float3& position, float distance, const float3& normal, float cellsPerDistance);
CacheHashes cacheHashes(const CacheKey& key);

// Find and insert over a table of capacityMask + 1 fingerprints, as on the GPU (single-threaded here).
uint32_t findCacheEntry(std::span<const uint32_t> fingerprints, uint32_t capacityMask, const CacheHashes& hashes);
uint32_t insertCacheEntry(std::span<uint32_t> fingerprints, uint32_t capacityMask, const CacheHashes& hashes);

} // namespace vcpt
