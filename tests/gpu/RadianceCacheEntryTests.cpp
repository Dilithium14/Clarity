// The radiance cache's entries on the GPU (shaders/core/RadianceCache.slang and shaders/passes/CacheResolve.slang;
// the design notes, "Accumulation in fixed point" and "Resolve"; decision 0052): the
// shader's sample words against the host copy (core/RadianceCache.h), the overflow guards under concurrent atomics, and
// the resolve pass against the host's resolve.

#include "GpuContext.h"
#include "GpuKernels.h"
#include "core/Math.h"
#include "core/RadianceCache.h"
#include "rhi/ResourceManager.h"
#include "shared/RadianceCache.h"
#include "shared/TestStructs.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <limits>
#include <random>
#include <span>
#include <string>
#include <vector>

using namespace vcpt;
using vcpt::test::GpuContext;
using vcpt::test::requireOk;
using vcpt::test::runGpuTest;

namespace {

constexpr uint32_t kWords = VCPT_CACHE_ACCUMULATION_WORDS;

// A cache in host-visible buffers, zeroed, for the accumulation and resolve tests.
class TestCache {
public:
    TestCache(GpuContext& gpu, uint32_t capacity)
        : m_gpu(gpu)
        , m_capacity(capacity)
        , fingerprints(zeroed(uint64_t{capacity} * sizeof(uint32_t), "cache fingerprints"))
        , accumulation(zeroed(uint64_t{capacity} * kWords * sizeof(uint32_t), "cache accumulation"))
        , squares(zeroed(uint64_t{capacity} * sizeof(uint32_t), "cache squares"))
        , overflow(zeroed(uint64_t{capacity} * kWords * sizeof(uint32_t), "cache overflow"))
        , resolved(zeroed(uint64_t{capacity} * sizeof(float4), "cache resolved"))
        , moments(zeroed(uint64_t{capacity} * sizeof(uint2), "cache moments"))
        , cuts(zeroed(uint64_t{capacity} / VCPT_CACHE_CUTS_PER_WORD * sizeof(uint32_t), "cache cuts")) {}
    TestCache(const TestCache&) = delete;
    TestCache& operator=(const TestCache&) = delete;
    TestCache(TestCache&&) = delete;
    TestCache& operator=(TestCache&&) = delete;
    ~TestCache() {
        for (const rhi::BufferHandle handle :
             {fingerprints, accumulation, squares, overflow, resolved, moments, cuts}) {
            m_gpu.resources->destroy(handle);
        }
    }

    uint32_t capacity() const { return m_capacity; }

    shared::GpuRadianceCache bind(bool clampSamples) const {
        return {.fingerprints = m_gpu.resources->buffer(fingerprints).address,
                .accumulation = m_gpu.resources->buffer(accumulation).address,
                .squares = m_gpu.resources->buffer(squares).address,
                .overflow = m_gpu.resources->buffer(overflow).address,
                .resolved = m_gpu.resources->buffer(resolved).address,
                .moments = m_gpu.resources->buffer(moments).address,
                .stats = 0,
                .cuts = m_gpu.resources->buffer(cuts).address,
                .capacityMask = m_capacity - 1,
                .clampSamples = clampSamples ? 1U : 0U};
    }

    template <typename T>
    void write(rhi::BufferHandle handle, std::span<const T> values) {
        const rhi::Buffer& buffer = m_gpu.resources->buffer(handle);
        std::memcpy(buffer.mapped, values.data(), values.size_bytes());
        requireOk(m_gpu.resources->flush(buffer));
    }

private:
    rhi::BufferHandle zeroed(uint64_t size, const std::string& name) {
        const rhi::BufferHandle handle = test::readbackBuffer(m_gpu, size, name);
        const rhi::Buffer& buffer = m_gpu.resources->buffer(handle);
        std::memset(buffer.mapped, 0, size);
        requireOk(m_gpu.resources->flush(buffer));
        return handle;
    }

    GpuContext& m_gpu;
    uint32_t m_capacity;

public:
    rhi::BufferHandle fingerprints;
    rhi::BufferHandle accumulation;
    rhi::BufferHandle squares;
    rhi::BufferHandle overflow;
    rhi::BufferHandle resolved;
    rhi::BufferHandle moments;
    rhi::BufferHandle cuts;
};

// tests.RadianceCache over `samples` (radiance and exposure) and `seeds` (seed and entry): their words, or with
// `accumulate` the samples accumulated into `cache`.
std::vector<uint4> runCacheSamples(GpuContext& gpu, TestCache& cache, bool clampSamples,
                                   const std::vector<float4>& samples, const std::vector<uint2>& seeds,
                                   bool accumulate) {
    const auto count = static_cast<uint32_t>(samples.size());
    const rhi::BufferHandle sampleBuffer = test::uploadBuffer(gpu, std::span<const float4>(samples), "cache samples");
    const rhi::BufferHandle seedBuffer = test::uploadBuffer(gpu, std::span<const uint2>(seeds), "cache seeds");
    const rhi::BufferHandle words = test::readbackBuffer(gpu, uint64_t{count} * 2 * sizeof(uint4), "cache words");
    const rhi::PipelineHandle kernel = test::createKernel(gpu, "tests.RadianceCache");
    const shared::CacheAccumulateTestParams params{
        .cache = cache.bind(clampSamples),
        .samples = gpu.resources->buffer(sampleBuffer).address,
        .seeds = gpu.resources->buffer(seedBuffer).address,
        .words = gpu.resources->buffer(words).address,
        .count = count,
        .accumulate = accumulate ? 1U : 0U,
    };
    test::runKernel(gpu, kernel, params, count, {sampleBuffer, seedBuffer},
                    {words, cache.fingerprints, cache.accumulation, cache.squares, cache.overflow});
    std::vector<uint4> result = test::readBuffer<uint4>(gpu, words, size_t{count} * 2);
    for (const rhi::BufferHandle handle : {sampleBuffer, seedBuffer, words}) {
        gpu.resources->destroy(handle);
    }
    return result;
}

void runCacheResolve(GpuContext& gpu, TestCache& cache, bool clampSamples, float exposure) {
    const rhi::PipelineHandle resolve = test::createKernel(gpu, "passes.CacheResolve");
    const shared::CacheResolveParams params{
        .cache = cache.bind(clampSamples), .exposure = exposure, .lightChangeHistory = 0, .movingLightHistory = 1};
    test::runKernel(gpu, resolve, params, cache.capacity(), {},
                    {cache.fingerprints, cache.accumulation, cache.squares, cache.overflow, cache.resolved,
                     cache.moments, cache.cuts});
}

bool withinOne(uint32_t a, uint32_t b) {
    return (a > b ? a - b : b - a) <= 1;
}

// Squared luminances, where one rounding step of the luminance moves the word by more than one unit once it's large.
bool closeSquare(uint32_t a, uint32_t b) {
    return static_cast<double>(a > b ? a - b : b - a) <= 1.0 + (2e-6 * static_cast<double>(std::max(a, b)));
}

} // namespace

// core.RadianceCache's sample words against the host copy, with and without the clamp: radiance from 2^-20 to 2^40
// stored units, negative channels, NaN and infinity. Exact but for one unit: the GPU may round the clamp's division
// differently; and the squared luminance's, which the GPU may fuse, within 2e-6 of itself.
TEST_CASE("the radiance cache's sample words on the GPU match the host copy") {
    runGpuTest([](GpuContext& gpu) {
        std::mt19937 random(31);
        std::uniform_real_distribution<float> exponent(-20.0F, 40.0F);
        std::uniform_real_distribution<float> exposure(0.01F, 4.0F);
        std::vector<float4> samples;
        std::vector<uint2> seeds;
        for (uint32_t i = 0; i < 50000; ++i) {
            float4 sample{.x = std::exp2(exponent(random)),
                          .y = std::exp2(exponent(random)),
                          .z = std::exp2(exponent(random)),
                          .w = exposure(random)};
            if (i % 101 == 0) {
                sample.x = std::numeric_limits<float>::quiet_NaN();
            } else if (i % 103 == 0) {
                sample.y = -sample.y;
            } else if (i % 107 == 0) {
                sample.z = std::numeric_limits<float>::infinity();
            }
            samples.push_back(sample);
            seeds.push_back({.x = i * 2654435761U, .y = i % 977});
        }
        TestCache cache(gpu, 1024);
        for (const bool clamp : {true, false}) {
            const std::vector<uint4> words = runCacheSamples(gpu, cache, clamp, samples, seeds, false);
            size_t mismatches = 0;
            size_t exact = 0;
            for (size_t i = 0; i < samples.size(); ++i) {
                const float4& sample = samples[i];
                const CacheSampleWords host =
                    cacheSampleWords({sample.x, sample.y, sample.z}, sample.w, clamp, seeds[i].x, seeds[i].y);
                const uint4& low = words[2 * i];
                const uint4& high = words[(2 * i) + 1];
                const bool same = (low.w != 0) == host.valid && withinOne(low.x, host.low.x) &&
                                  withinOne(low.y, host.low.y) && withinOne(low.z, host.low.z) &&
                                  withinOne(high.x, host.high.x) && withinOne(high.y, host.high.y) &&
                                  withinOne(high.z, host.high.z) && closeSquare(high.w, host.square);
                exact += low.x == host.low.x && low.y == host.low.y && low.z == host.low.z ? 1 : 0;
                if (!same && mismatches < 5) {
                    MESSAGE(std::format("case {} (clamp {}): ({}, {}, {}) at exposure {}: GPU low ({}, {}, {}) "
                                        "high ({}, {}, {}) square {}; host low ({}, {}, {}) high ({}, {}, {}) "
                                        "square {}",
                                        i, clamp, sample.x, sample.y, sample.z, sample.w, low.x, low.y, low.z, high.x,
                                        high.y, high.z, high.w, host.low.x, host.low.y, host.low.z, host.high.x,
                                        host.high.y, host.high.z, host.square));
                }
                mismatches += same ? 0 : 1;
            }
            MESSAGE(std::format("clamp {}: {} of {} cases' low words exact", clamp, exact, samples.size()));
            CAPTURE(clamp);
            CHECK(mismatches == 0);
        }
    });
}

// Four caps' worth of threads add the brightest sample the bound allows to one entry at once: the count cap drops the
// samples past it, so the 32-bit sums hold exactly 2^10 bounded samples, and the resolve pass gives their mean. Without
// the cap they would wrap. Without the clamp, 10^6 times display white survives through the overflow words.
TEST_CASE("the radiance cache's guards keep one entry's sums from wrapping under concurrent atomics") {
    runGpuTest([](GpuContext& gpu) {
        constexpr uint32_t kThreads = 4 * kCacheCountCap;
        constexpr float kExposure = 0.25F;
        constexpr uint32_t kEntry = 5;
        constexpr size_t kBase = size_t{kWords} * kEntry;
        for (const bool clamp : {true, false}) {
            TestCache cache(gpu, 64);
            std::vector<uint32_t> fingerprints(cache.capacity(), 0);
            fingerprints[kEntry] = 0x1234567U;
            cache.write(cache.fingerprints, std::span<const uint32_t>(fingerprints));
            const float radiance = 4e6F; // pre-exposed, 10^6 times display white
            const std::vector<float4> samples(kThreads,
                                              float4{.x = radiance, .y = radiance, .z = radiance, .w = kExposure});
            std::vector<uint2> seeds;
            seeds.reserve(kThreads);
            for (uint32_t i = 0; i < kThreads; ++i) {
                seeds.push_back({.x = i, .y = kEntry});
            }
            runCacheSamples(gpu, cache, clamp, samples, seeds, true);
            const std::vector<uint32_t> sums = test::readBuffer<uint32_t>(gpu, cache.accumulation, size_t{64} * kWords);
            CAPTURE(clamp);
            CHECK(sums[kBase + 3] == kThreads);
            // The clamp leaves the largest channel within rounding of the bound, so a few samples add one less.
            CHECK(sums[kBase] <= kCacheCountCap * kCacheSampleBound);
            CHECK(sums[kBase] >= kCacheCountCap * (kCacheSampleBound - 1));
            runCacheResolve(gpu, cache, clamp, kExposure);
            const std::vector<float4> resolved = test::readBuffer<float4>(gpu, cache.resolved, 64);
            const std::vector<uint32_t> cleared =
                test::readBuffer<uint32_t>(gpu, cache.accumulation, size_t{64} * kWords);
            CHECK(resolved[kEntry].w == static_cast<float>(kCacheCountCap));
            const float expected = clamp ? kCacheSampleLimit / kExposure : radiance;
            CHECK(resolved[kEntry].x == doctest::Approx(expected).epsilon(1e-4));
            CHECK(cleared[kBase] == 0);
            CHECK(cleared[kBase + 3] == 0);
        }
    });
}

// passes.CacheResolve on random entries against the host copy: empty slots left alone, sampled entries blended,
// unsampled ones aging, stale ones evicted, and every accumulation cleared. Each frame's sums come from real samples
// (the host's accumulation of exponential samples).
TEST_CASE("the radiance cache's resolve pass matches the host copy") {
    runGpuTest([](GpuContext& gpu) {
        constexpr uint32_t kEntries = 1U << 14U;
        constexpr float kExposure = 0.7F;
        std::mt19937 random(37);
        std::uniform_real_distribution<float> unit(0.0F, 1.0F);
        std::exponential_distribution<float> noise(1.0F);
        TestCache cache(gpu, kEntries);
        std::vector<uint32_t> fingerprints(kEntries);
        std::vector<uint32_t> accumulation(size_t{kEntries} * kWords);
        std::vector<uint32_t> squares(kEntries);
        std::vector<float4> resolved(kEntries);
        std::vector<uint2> moments(kEntries);
        std::vector<CacheEntryState> histories(kEntries);
        std::vector<CacheFrameSums> frames(kEntries);
        for (uint32_t i = 0; i < kEntries; ++i) {
            fingerprints[i] = i % 5 == 0 ? 0 : i + 1;
            CacheEntryState& history = histories[i];
            if (i % 3 != 0) {
                history.mean = float3{unit(random), unit(random), unit(random)} * 3.0F;
                history.weight = 300.0F * unit(random);
                history.meanSquare = 4.0F * unit(random);
                history.stale = i % 7 == 0 ? kCacheStaleFrames - 1 : i % 11;
                history.age = i % 1000;
            }
            CacheFrameSums& frame = frames[i];
            if (fingerprints[i] != 0 && i % 4 != 0) {
                // Near history's mean, or (every third entry) a light that changed.
                const float scale = (i % 3 == 1 ? 3.0F : 0.3F) * (0.5F + unit(random));
                const float3 color{unit(random), unit(random), unit(random)};
                for (uint32_t s = 0; s < 1 + (i % 40); ++s) {
                    accumulateCacheSample(frame, color * (scale * noise(random)), kExposure, true, (i * 64) + s, i);
                }
            }
            accumulation[size_t{kWords} * i] = frame.low.x;
            accumulation[(size_t{kWords} * i) + 1] = frame.low.y;
            accumulation[(size_t{kWords} * i) + 2] = frame.low.z;
            accumulation[(size_t{kWords} * i) + 3] = frame.count;
            squares[i] = frame.squares;
            resolved[i] = {.x = history.mean.x, .y = history.mean.y, .z = history.mean.z, .w = history.weight};
            moments[i] = {.x = std::bit_cast<uint32_t>(history.meanSquare), .y = history.stale | (history.age << 16U)};
        }
        cache.write(cache.fingerprints, std::span<const uint32_t>(fingerprints));
        cache.write(cache.accumulation, std::span<const uint32_t>(accumulation));
        cache.write(cache.squares, std::span<const uint32_t>(squares));
        cache.write(cache.resolved, std::span<const float4>(resolved));
        cache.write(cache.moments, std::span<const uint2>(moments));
        runCacheResolve(gpu, cache, true, kExposure);
        const std::vector<uint32_t> gpuFingerprints = test::readBuffer<uint32_t>(gpu, cache.fingerprints, kEntries);
        const std::vector<uint32_t> gpuAccumulation =
            test::readBuffer<uint32_t>(gpu, cache.accumulation, size_t{kEntries} * kWords);
        const std::vector<float4> gpuResolved = test::readBuffer<float4>(gpu, cache.resolved, kEntries);
        const std::vector<uint2> gpuMoments = test::readBuffer<uint2>(gpu, cache.moments, kEntries);
        // The GPU's division is approximate (Vulkan allows a few ulps).
        const auto close = [](float a, float b) {
            return std::abs(a - b) <= 2e-4F * std::max({std::abs(a), std::abs(b), 1e-3F});
        };
        size_t mismatches = 0;
        size_t evicted = 0;
        for (uint32_t i = 0; i < kEntries; ++i) {
            bool same = true;
            if (fingerprints[i] == 0) {
                same = gpuFingerprints[i] == 0 && gpuResolved[i] == resolved[i] && gpuMoments[i] == moments[i];
            } else {
                bool evict = false;
                const CacheEntryState host = resolveCacheEntry(histories[i], frames[i], kExposure, evict);
                evicted += evict ? 1 : 0;
                if (evict) {
                    same = gpuFingerprints[i] == 0 && gpuResolved[i] == float4{} && gpuMoments[i] == uint2{};
                } else {
                    same =
                        gpuFingerprints[i] == fingerprints[i] && close(gpuResolved[i].x, host.mean.x) &&
                        close(gpuResolved[i].y, host.mean.y) && close(gpuResolved[i].z, host.mean.z) &&
                        close(gpuResolved[i].w, host.weight) &&
                        close(std::bit_cast<float>(gpuMoments[i].x), host.meanSquare) &&
                        gpuMoments[i].y == (host.stale |
                                            (std::min((frames[i].count + (1U << VCPT_CACHE_FRAME_COUNT_SHIFT) - 1U) >>
                                                          VCPT_CACHE_FRAME_COUNT_SHIFT,
                                                      0xFFU)
                                             << 8U) |
                                            (host.age << 16U));
                }
                for (uint32_t w = 0; w < kWords; ++w) {
                    same = same && gpuAccumulation[(size_t{kWords} * i) + w] == 0;
                }
            }
            if (!same && mismatches < 5) {
                bool evict = false;
                const CacheEntryState host = resolveCacheEntry(histories[i], frames[i], kExposure, evict);
                MESSAGE(std::format("entry {} ({} samples, history weight {}): GPU ({}, {}, {}, {}), "
                                    "moments ({}, {}); host ({}, {}, {}, {}), moments ({}, {})",
                                    i, frames[i].count, histories[i].weight, gpuResolved[i].x, gpuResolved[i].y,
                                    gpuResolved[i].z, gpuResolved[i].w, std::bit_cast<float>(gpuMoments[i].x),
                                    gpuMoments[i].y, host.mean.x, host.mean.y, host.mean.z, host.weight,
                                    host.meanSquare, host.stale | (host.age << 16U)));
            }
            mismatches += same ? 0 : 1;
        }
        CHECK(evicted > 0);
        CHECK(mismatches == 0);
    });
}
