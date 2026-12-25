// The radiance cache's hash grid on the host (core/HashGrid.h; the design notes, "The
// hash grid"): levels, cells and octants, the hashes, and probing. The GPU tests check that the shader agrees.

#include "core/HashGrid.h"
#include "shared/CacheConstants.h"

#include <doctest/doctest.h>

#include <cmath>
#include <cstdint>
#include <format>
#include <limits>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <vector>

using vcpt::cacheCellScale;
using vcpt::cacheCellSize;
using vcpt::CacheHashes;
using vcpt::cacheHashes;
using vcpt::CacheKey;
using vcpt::cacheKey;
using vcpt::cacheLevel;
using vcpt::cacheOctant;
using vcpt::findCacheEntry;
using vcpt::float3;
using vcpt::insertCacheEntry;
using vcpt::kNoCacheEntry;

// The host copy's constants are shaders/shared/CacheConstants.h's.
static_assert(vcpt::kCacheCapacityLog2 == VCPT_CACHE_CAPACITY_LOG2);
static_assert(vcpt::kCacheProbeWindow == VCPT_CACHE_PROBE_WINDOW);
static_assert(vcpt::kCachePixelsPerCell == static_cast<float>(VCPT_CACHE_PIXELS_PER_CELL));
static_assert(vcpt::kCacheMinLevel == VCPT_CACHE_MIN_LEVEL);
static_assert(vcpt::kCacheMaxLevel == VCPT_CACHE_MAX_LEVEL);
static_assert(vcpt::kCacheOctantBias == static_cast<float>(VCPT_CACHE_OCTANT_BIAS));
static_assert(vcpt::kNoCacheEntry == VCPT_NO_CACHE_ENTRY);

namespace {

constexpr float kScale = vcpt::kCacheCellsPerDistance1440p;

bool sameKey(const CacheKey& a, const CacheKey& b) {
    return a.cell.x == b.cell.x && a.cell.y == b.cell.y && a.cell.z == b.cell.z && a.levelAndOctant == b.levelAndOctant;
}

// Distinct keys on a surface, as the cache sees them: neighboring cells of a few planes at a few levels, both sides.
std::vector<CacheKey> surfaceKeys(size_t count) {
    std::vector<CacheKey> keys;
    for (int32_t level = 0; keys.size() < count; ++level) {
        for (int32_t y = 0; y < 512 && keys.size() < count; ++y) {
            for (int32_t x = 0; x < 512 && keys.size() < count; ++x) {
                for (const uint32_t octant : {7U, 3U}) { // a floor, seen from above and below
                    keys.push_back(
                        {.cell = {x - 256, 7, y - 256},
                         .levelAndOctant = (static_cast<uint32_t>(level - vcpt::kCacheMinLevel) << 3U) | octant});
                }
            }
        }
    }
    keys.resize(count);
    return keys;
}

// The share of `keys` an empty table of `capacity` slots can't take.
double overflowShare(const std::vector<CacheKey>& keys, uint32_t capacity) {
    std::vector<uint32_t> table(capacity, 0);
    size_t overflows = 0;
    for (const CacheKey& key : keys) {
        overflows += insertCacheEntry(table, capacity - 1, cacheHashes(key)) == kNoCacheEntry ? 1 : 0;
    }
    return static_cast<double>(overflows) / static_cast<double>(keys.size());
}

} // namespace

TEST_CASE("the cache's level is floor(log2) of the distance, clamped") {
    CHECK(cacheLevel(1.0F) == 0);
    CHECK(cacheLevel(std::nextafter(1.0F, 0.0F)) == -1);
    CHECK(cacheLevel(2.0F) == 1);
    CHECK(cacheLevel(std::nextafter(2.0F, 0.0F)) == 0);
    CHECK(cacheLevel(10.0F) == 3);
    CHECK(cacheLevel(0.125F) == -3);
    CHECK(cacheLevel(0.01F) == vcpt::kCacheMinLevel);
    CHECK(cacheLevel(0.0F) == vcpt::kCacheMinLevel);
    CHECK(cacheLevel(-5.0F) == vcpt::kCacheMinLevel);
    CHECK(cacheLevel(std::numeric_limits<float>::quiet_NaN()) == vcpt::kCacheMinLevel);
    CHECK(cacheLevel(1e9F) == vcpt::kCacheMaxLevel);
    CHECK(cacheLevel(std::numeric_limits<float>::infinity()) == vcpt::kCacheMaxLevel);
}

TEST_CASE("a cache cell is 1/100 to 1/50 of its distance wide") {
    CHECK(cacheCellSize(0, kScale) == doctest::Approx(0.02));
    CHECK(cacheCellSize(vcpt::kCacheMinLevel, kScale) == doctest::Approx(0.0025));
    for (int32_t level = vcpt::kCacheMinLevel; level <= vcpt::kCacheMaxLevel; ++level) {
        CHECK(cacheCellSize(level, kScale) * cacheCellScale(level, kScale) == 1.0F);
    }
    std::mt19937 random(3);
    std::uniform_real_distribution<float> exponent(-3.0F, 15.0F);
    for (int i = 0; i < 10000; ++i) {
        const float distance = std::exp2(exponent(random));
        const float size = cacheCellSize(cacheLevel(distance), kScale);
        CHECK(distance / size > 50.0F * (1.0F - 1e-6F));
        CHECK(distance / size <= 100.0F * (1.0F + 1e-6F));
    }
}

TEST_CASE("cache keys split space into cells of their level") {
    const float3 up{0.0F, 1.0F, 0.0F};
    const float size = cacheCellSize(cacheLevel(4.0F), kScale); // 0.08 m
    const CacheKey key = cacheKey({0.01F, 0.02F, 0.03F}, 4.0F, up, kScale);
    CHECK(key.cell.x == 0);
    CHECK(key.cell.y == 0);
    CHECK(key.cell.z == 0);
    CHECK(sameKey(key, cacheKey({0.07F, 0.07F, 0.07F}, 5.0F, up, kScale)));  // the same level, the same cell
    CHECK(!sameKey(key, cacheKey({0.01F, 0.02F, 0.03F}, 8.0F, up, kScale))); // the next level
    const CacheKey next = cacheKey({0.01F + size, 0.02F, 0.03F}, 4.0F, up, kScale);
    CHECK(next.cell.x == 1);
    const CacheKey negative = cacheKey({-0.01F, 0.02F, 0.03F}, 4.0F, up, kScale);
    CHECK(negative.cell.x == -1); // floor, not truncation
    // Far outside the range of int, the coordinate clamps instead of overflowing, and NaN takes the lower limit.
    CHECK(cacheKey({1e30F, 0.0F, 0.0F}, 4.0F, up, kScale).cell.x == 1073741824);
    CHECK(cacheKey({std::numeric_limits<float>::quiet_NaN(), 0.0F, 0.0F}, 4.0F, up, kScale).cell.x == -1073741824);
}

TEST_CASE("cache keys hold the normal's octant, steady for axis-aligned normals") {
    CHECK(cacheOctant({0.0F, 1.0F, 0.0F}) == 7U);
    CHECK(cacheOctant({1e-7F, 1.0F, -1e-7F}) == 7U); // rounding around an axis-aligned normal
    CHECK(cacheOctant({-1e-7F, 1.0F, 1e-7F}) == 7U);
    CHECK(cacheOctant({0.0F, -1.0F, 0.0F}) == 5U);
    CHECK(cacheOctant({-0.6F, 0.0F, -0.8F}) == 2U);
    // The two sides of a thin wall never share a cell.
    const float3 position{0.3F, 1.2F, -0.4F};
    const CacheKey front = cacheKey(position, 3.0F, {0.0F, 0.0F, 1.0F}, kScale);
    const CacheKey back = cacheKey(position, 3.0F, {0.0F, 0.0F, -1.0F}, kScale);
    CHECK(!sameKey(front, back));
    CHECK(cacheHashes(front).fingerprint != cacheHashes(back).fingerprint);
}

TEST_CASE("cache key hashes: fingerprints are never zero and distinct keys don't collide") {
    const std::vector<CacheKey> keys = surfaceKeys(1U << 20U);
    std::set<std::tuple<uint32_t, uint32_t>> seen; // (home slot in a 2^21 table, fingerprint)
    size_t zeros = 0;
    for (const CacheKey& key : keys) {
        const CacheHashes hashes = cacheHashes(key);
        zeros += hashes.fingerprint == 0 ? 1 : 0;
        seen.emplace(hashes.slot & ((1U << vcpt::kCacheCapacityLog2) - 1), hashes.fingerprint);
    }
    CHECK(zeros == 0);
    // A collision would make two keys one entry. With 2^20 keys, 53 bits of slot and fingerprint leave a chance of
    // about 6e-5 of any.
    CHECK(seen.size() == keys.size());
    CHECK(cacheHashes({.cell = {0, 0, 0}, .levelAndOctant = 0}).fingerprint != 0);
}

TEST_CASE("cache probing: inserted keys are found where they went, through holes") {
    const std::vector<CacheKey> keys = surfaceKeys(40000);
    constexpr uint32_t kCapacity = 1U << 16U; // about 61% full
    std::vector<uint32_t> table(kCapacity, 0);
    std::vector<uint32_t> slots;
    slots.reserve(keys.size());
    for (const CacheKey& key : keys) {
        slots.push_back(insertCacheEntry(table, kCapacity - 1, cacheHashes(key)));
    }
    size_t stored = 0;
    for (size_t i = 0; i < keys.size(); ++i) {
        const CacheHashes hashes = cacheHashes(keys[i]);
        CHECK(findCacheEntry(table, kCapacity - 1, hashes) == slots[i]);
        // Inserting again returns the same slot.
        CHECK(insertCacheEntry(table, kCapacity - 1, hashes) == slots[i]);
        stored += slots[i] != kNoCacheEntry ? 1 : 0;
    }
    size_t occupied = 0;
    for (const uint32_t fingerprint : table) {
        occupied += fingerprint != 0 ? 1 : 0;
    }
    CHECK(occupied == stored); // no key twice

    // Evict every third entry: the rest are still found, and a reinserted key that survived keeps its slot instead of
    // taking a hole before it.
    for (size_t i = 0; i < keys.size(); i += 3) {
        if (slots[i] != kNoCacheEntry) {
            table[slots[i]] = 0;
        }
    }
    for (size_t i = 0; i < keys.size(); ++i) {
        const CacheHashes hashes = cacheHashes(keys[i]);
        if (i % 3 == 0) {
            CHECK(findCacheEntry(table, kCapacity - 1, hashes) == kNoCacheEntry);
        } else if (slots[i] != kNoCacheEntry) { // a key that overflowed may now take a hole
            CHECK(findCacheEntry(table, kCapacity - 1, hashes) == slots[i]);
            CHECK(insertCacheEntry(table, kCapacity - 1, hashes) == slots[i]);
        }
    }
}

// Neighboring cells of a surface overflow the window no more often than random keys do, so the hash spreads them as
// well as random keys.
TEST_CASE("cache probing: a window of 8 holds a surface's keys at the planned occupancy") {
    constexpr uint32_t kCapacity = 1U << 18U;
    std::mt19937 random(7);
    std::uniform_int_distribution<int32_t> coordinate(-(1 << 20), 1 << 20);
    std::string report;
    for (const double load : {0.25, 0.5, 0.75}) {
        const auto count = static_cast<size_t>(load * kCapacity);
        const double surface = overflowShare(surfaceKeys(count), kCapacity);
        std::vector<CacheKey> randomKeys;
        randomKeys.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            randomKeys.push_back({.cell = {coordinate(random), coordinate(random), coordinate(random)},
                                  .levelAndOctant = static_cast<uint32_t>(coordinate(random)) & 0x7FU});
        }
        const double uniform = overflowShare(randomKeys, kCapacity);
        report += std::format(" {:.0f}% full: {:.4f}% (random keys {:.4f}%);", 100.0 * load, 100.0 * surface,
                              100.0 * uniform);
        CHECK(surface <= (1.5 * uniform) + 1e-4);
        // Measured: 0.0015%, 0.46% and 3.8%. Decision 0047 grows the cache past about 50% occupancy.
        if (load == 0.25) {
            CHECK(surface < 1e-4);
        } else if (load == 0.5) {
            CHECK(surface < 0.01);
        }
    }
    MESSAGE("keys the window couldn't take:" << report);
}
