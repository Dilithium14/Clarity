// The radiance cache's hash grid on the GPU (shaders/core/HashGrid.slang;
// the design notes, "The hash grid"): the shader's keys and hashes against the host copy
// (core/HashGrid.h), and concurrent insertion against the host's find.

#include "GpuContext.h"
#include "GpuKernels.h"
#include "core/HashGrid.h"
#include "core/Math.h"
#include "rhi/ResourceManager.h"
#include "shared/TestStructs.h"

#include <doctest/doctest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <format>
#include <limits>
#include <map>
#include <random>
#include <span>
#include <utility>
#include <vector>

using namespace vcpt;
using vcpt::test::GpuContext;
using vcpt::test::requireOk;
using vcpt::test::runGpuTest;

namespace {

struct HashGridCases {
    std::vector<float4> points; // the position, and in w the distance to the camera
    std::vector<float4> normals;
};

// Positions across a 100 m cube, distances from 1 cm to 100 km with exact powers of two and NaN among them, and
// normals in every direction plus axis-aligned ones with rounding noise.
HashGridCases randomCases(uint32_t count, uint32_t seed) {
    std::mt19937 random(seed);
    std::uniform_real_distribution<float> coordinate(-50.0F, 50.0F);
    std::uniform_real_distribution<float> exponent(-7.0F, 17.0F);
    std::uniform_real_distribution<float> unit(-1.0F, 1.0F);
    std::uniform_real_distribution<float> noise(-1e-6F, 1e-6F);
    std::uniform_int_distribution<int> kind(0, 9);
    HashGridCases cases;
    for (uint32_t i = 0; i < count; ++i) {
        const int which = kind(random);
        float distance = std::exp2(exponent(random));
        if (which == 0) {
            distance = std::exp2(std::round(exponent(random))); // a level boundary
        } else if (which == 1) {
            distance = std::nextafter(std::exp2(std::round(exponent(random))), 0.0F); // just below one
        } else if (which == 2 && i % 97 == 0) {
            distance = std::numeric_limits<float>::quiet_NaN();
        }
        cases.points.push_back(
            {.x = coordinate(random), .y = coordinate(random), .z = coordinate(random), .w = distance});
        float3 normal{unit(random), unit(random), unit(random)};
        if (which >= 7) {
            normal = float3{noise(random), noise(random), noise(random)};
            const float sign = unit(random) < 0.0F ? -1.0F : 1.0F;
            (which == 7 ? normal.x : which == 8 ? normal.y : normal.z) = sign;
        }
        cases.normals.push_back({.x = normal.x, .y = normal.y, .z = normal.z, .w = 0.0F});
    }
    return cases;
}

struct HashGridRun {
    std::vector<uint4> keys;
    std::vector<uint32_t> fingerprints;
    std::vector<uint32_t> slots;
};

HashGridRun runHashGrid(GpuContext& gpu, const HashGridCases& cases, uint32_t capacity, bool insert) {
    const auto count = static_cast<uint32_t>(cases.points.size());
    const rhi::BufferHandle points = test::uploadBuffer(gpu, std::span<const float4>(cases.points), "cache points");
    const rhi::BufferHandle normals = test::uploadBuffer(gpu, std::span<const float4>(cases.normals), "cache normals");
    const rhi::BufferHandle keys = test::readbackBuffer(gpu, uint64_t{count} * 2 * sizeof(uint4), "cache keys");
    const rhi::BufferHandle slots = test::readbackBuffer(gpu, uint64_t{count} * sizeof(uint32_t), "cache slots");
    const rhi::BufferHandle table = test::readbackBuffer(gpu, uint64_t{capacity} * sizeof(uint32_t), "cache table");
    const rhi::Buffer& tableBuffer = gpu.resources->buffer(table);
    std::memset(tableBuffer.mapped, 0, uint64_t{capacity} * sizeof(uint32_t));
    requireOk(gpu.resources->flush(tableBuffer));
    const rhi::PipelineHandle kernel = test::createKernel(gpu, "tests.HashGrid");
    const shared::HashGridTestParams params{
        .points = gpu.resources->buffer(points).address,
        .normals = gpu.resources->buffer(normals).address,
        .keys = gpu.resources->buffer(keys).address,
        .fingerprints = tableBuffer.address,
        .slots = gpu.resources->buffer(slots).address,
        .count = count,
        .capacityMask = capacity - 1,
        .insert = insert ? 1U : 0U,
        .cellsPerDistance = kCacheCellsPerDistance1440p,
    };
    test::runKernel(gpu, kernel, params, count, {points, normals}, {keys, slots, table});
    HashGridRun run{.keys = test::readBuffer<uint4>(gpu, keys, size_t{count} * 2),
                    .fingerprints = test::readBuffer<uint32_t>(gpu, table, capacity),
                    .slots = test::readBuffer<uint32_t>(gpu, slots, count)};
    for (const rhi::BufferHandle handle : {points, normals, keys, slots, table}) {
        gpu.resources->destroy(handle);
    }
    return run;
}

} // namespace

TEST_CASE("the hash grid's keys and hashes on the GPU match the host copy") {
    runGpuTest([](GpuContext& gpu) {
        const HashGridCases cases = randomCases(100000, 17);
        const HashGridRun run = runHashGrid(gpu, cases, 1U << 10U, false);
        size_t mismatches = 0;
        for (size_t i = 0; i < cases.points.size(); ++i) {
            const float4& point = cases.points[i];
            const float4& normal = cases.normals[i];
            const CacheKey key = cacheKey({point.x, point.y, point.z}, point.w, {normal.x, normal.y, normal.z},
                                          kCacheCellsPerDistance1440p);
            const CacheHashes hashes = cacheHashes(key);
            const uint4& first = run.keys[2 * i];
            const uint4& second = run.keys[(2 * i) + 1];
            const bool same = static_cast<int32_t>(first.x) == cacheLevel(point.w) && first.y == key.levelAndOctant &&
                              first.z == hashes.slot && first.w == hashes.fingerprint &&
                              static_cast<int32_t>(second.x) == key.cell.x &&
                              static_cast<int32_t>(second.y) == key.cell.y &&
                              static_cast<int32_t>(second.z) == key.cell.z;
            if (!same && mismatches < 5) {
                MESSAGE(std::format("case {}: ({}, {}, {}) at {} with ({}, {}, {}): GPU level {}, key {}, cell ({}, "
                                    "{}, {}); host level {}, key {}, cell ({}, {}, {})",
                                    i, point.x, point.y, point.z, point.w, normal.x, normal.y, normal.z,
                                    static_cast<int32_t>(first.x), first.y, static_cast<int32_t>(second.x),
                                    static_cast<int32_t>(second.y), static_cast<int32_t>(second.z), cacheLevel(point.w),
                                    key.levelAndOctant, key.cell.x, key.cell.y, key.cell.z));
            }
            mismatches += same ? 0 : 1;
        }
        CHECK(mismatches == 0);
    });
}

// Many threads inserting at once, each distinct key by 8 threads, into a table about half full: every thread of a key
// gets the same slot (or all overflow), the slot holds the key's fingerprint and is the one the host's find returns,
// and no key takes two slots.
TEST_CASE("the hash grid's concurrent insertion on the GPU gives each key one slot") {
    runGpuTest([](GpuContext& gpu) {
        constexpr uint32_t kCapacity = 1U << 14U;
        constexpr uint32_t kDistinct = kCapacity / 2;
        constexpr uint32_t kCopies = 8;
        const HashGridCases distinct = randomCases(kDistinct, 29);
        HashGridCases cases;
        for (uint32_t copy = 0; copy < kCopies; ++copy) {
            cases.points.insert(cases.points.end(), distinct.points.begin(), distinct.points.end());
            cases.normals.insert(cases.normals.end(), distinct.normals.begin(), distinct.normals.end());
        }
        const HashGridRun run = runHashGrid(gpu, cases, kCapacity, true);
        // Keys can repeat among the random cases (NaN distances, the same cell twice): group the threads by key.
        std::map<std::pair<uint32_t, uint32_t>, uint32_t> slotOfKey; // (home slot, fingerprint) -> slot
        size_t disagreements = 0;
        size_t wrongSlots = 0;
        size_t overflows = 0;
        for (size_t i = 0; i < cases.points.size(); ++i) {
            const CacheHashes hashes{.slot = run.keys[2 * i].z, .fingerprint = run.keys[2 * i].w};
            const uint32_t slot = run.slots[i];
            const auto [entry, inserted] = slotOfKey.try_emplace({hashes.slot, hashes.fingerprint}, slot);
            disagreements += !inserted && entry->second != slot ? 1 : 0;
            if (slot == kNoCacheEntry) {
                ++overflows;
                wrongSlots += findCacheEntry(run.fingerprints, kCapacity - 1, hashes) != kNoCacheEntry ? 1 : 0;
            } else {
                wrongSlots += run.fingerprints[slot] != hashes.fingerprint ||
                                      findCacheEntry(run.fingerprints, kCapacity - 1, hashes) != slot
                                  ? 1
                                  : 0;
            }
        }
        size_t occupied = 0;
        for (const uint32_t fingerprint : run.fingerprints) {
            occupied += fingerprint != 0 ? 1 : 0;
        }
        size_t stored = 0;
        for (const auto& [key, slot] : slotOfKey) {
            stored += slot != kNoCacheEntry ? 1 : 0;
        }
        MESSAGE(std::format("{} distinct keys, {} stored, {} slots occupied, {} of {} threads overflowed",
                            slotOfKey.size(), stored, occupied, overflows, cases.points.size()));
        CHECK(disagreements == 0);
        CHECK(wrongSlots == 0);
        CHECK(occupied == stored);
        CHECK(stored > (slotOfKey.size() * 99) / 100);
    });
}
