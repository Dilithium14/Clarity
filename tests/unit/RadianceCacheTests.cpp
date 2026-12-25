// The radiance cache's entries on the host (core/RadianceCache.h; the design notes,
// "Accumulation in fixed point" and "Resolve"; decision 0052): dithered rounding, the overflow guards, the clamp, and
// the resolve's history window and eviction. The GPU tests check that the shader agrees.

#include "core/RadianceCache.h"
#include "shared/CacheConstants.h"

#include <doctest/doctest.h>

#include <cmath>
#include <cstdint>
#include <format>
#include <limits>
#include <random>

using vcpt::accumulateCacheSample;
using vcpt::CacheEntryState;
using vcpt::CacheFrameSums;
using vcpt::CacheSampleWords;
using vcpt::cacheSampleWords;
using vcpt::float3;
using vcpt::kCacheCountCap;
using vcpt::kCacheFixedScale;
using vcpt::kCacheSampleBound;
using vcpt::resolveCacheEntry;

// The host copy's constants are shaders/shared/CacheConstants.h's.
static_assert(vcpt::kCacheFixedScaleLog2 == VCPT_CACHE_FIXED_SCALE_LOG2);
static_assert(vcpt::kCacheSampleBoundLog2 == VCPT_CACHE_SAMPLE_BOUND_LOG2);
static_assert(vcpt::kCacheCountCapLog2 == VCPT_CACHE_COUNT_CAP_LOG2);
static_assert(vcpt::kCacheSquareScaleLog2 == VCPT_CACHE_SQUARE_SCALE_LOG2);
static_assert(vcpt::kCacheHistoryFrames == VCPT_CACHE_HISTORY_FRAMES);
static_assert(vcpt::kCacheStaleFrames == VCPT_CACHE_STALE_FRAMES);
// The guard holds by construction: a frame's 32-bit sum of capped, bounded samples can't wrap.
static_assert(uint64_t{kCacheCountCap} * kCacheSampleBound < (uint64_t{1} << 32U));

namespace {

constexpr float kExposure = 0.5F;

// One frame of `count` samples of `radiance` into a fresh entry, seeds from `seed` on.
CacheFrameSums frameOf(const float3& radiance, uint32_t count, uint32_t seed, bool clampSamples = true) {
    CacheFrameSums sums;
    for (uint32_t i = 0; i < count; ++i) {
        accumulateCacheSample(sums, radiance, kExposure, clampSamples, seed + i, 7);
    }
    return sums;
}

} // namespace

TEST_CASE("the cache's dithered rounding is unbiased however dim the light") {
    constexpr uint32_t kSamples = 200000;
    for (const float display : {0.00005F, 0.0003F, 0.3F, 1.7F, 40.0F}) {
        const float3 radiance{display / kExposure, 0.0F, 0.0F};
        double sum = 0.0;
        double sumSquares = 0.0;
        for (uint32_t i = 0; i < kSamples; ++i) {
            const double word = cacheSampleWords(radiance, kExposure, true, i, 3).low.x;
            sum += word;
            sumSquares += word * word;
        }
        const double mean = sum / kSamples;
        const double standardError = std::sqrt(((sumSquares / kSamples) - (mean * mean)) / kSamples);
        const double expected = static_cast<double>(display) * kCacheFixedScale;
        CAPTURE(display);
        CHECK(std::abs(mean - expected) <= (4.0 * standardError) + 1e-6);
    }
}

TEST_CASE("the cache's sample words stay within their bound") {
    const float infinity = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    // Non-finite samples are dropped uncounted; negative channels count as 0.
    CHECK(!cacheSampleWords({nan, 1.0F, 1.0F}, kExposure, true, 1, 1).valid);
    CHECK(!cacheSampleWords({infinity, 1.0F, 1.0F}, kExposure, true, 1, 1).valid);
    CHECK(!cacheSampleWords({1.0F, 1.0F, 1.0F}, infinity, true, 1, 1).valid);
    const CacheSampleWords negative = cacheSampleWords({-5.0F, 1.0F, 1.0F}, kExposure, true, 1, 1);
    CHECK(negative.valid);
    CHECK(negative.low.x == 0);
    CacheFrameSums dropped;
    accumulateCacheSample(dropped, {nan, 0.0F, 0.0F}, kExposure, true, 1, 1);
    CHECK(dropped.count == 0);

    std::mt19937 random(5);
    std::uniform_real_distribution<float> exponent(-20.0F, 40.0F);
    for (int i = 0; i < 20000; ++i) {
        const float3 radiance{std::exp2(exponent(random)), std::exp2(exponent(random)), std::exp2(exponent(random))};
        for (const bool clamp : {true, false}) {
            const CacheSampleWords words = cacheSampleWords(radiance, kExposure, clamp, static_cast<uint32_t>(i), 9);
            REQUIRE(words.valid);
            CHECK(words.low.x <= kCacheSampleBound);
            CHECK(words.low.y <= kCacheSampleBound);
            CHECK(words.low.z <= kCacheSampleBound);
            CHECK(words.high.x <= kCacheSampleBound);
            CHECK(words.square <= kCacheSampleBound);
            if (clamp) {
                CHECK(words.high.x == 0);
            }
        }
    }
}

TEST_CASE("the cache's count cap drops samples past it, so the sums can't wrap") {
    // The brightest sample the bound allows, three caps' worth of times.
    const float3 bright{1e6F, 1e6F, 1e6F};
    const CacheFrameSums sums = frameOf(bright, 3 * kCacheCountCap, 0);
    CHECK(sums.count == 3 * kCacheCountCap);
    // The clamp leaves the largest channel within rounding of the bound, so a few samples add one less.
    CHECK(sums.low.x <= kCacheCountCap * kCacheSampleBound);
    CHECK(sums.low.x >= kCacheCountCap * (kCacheSampleBound - 1));
    CHECK(sums.squares <= kCacheCountCap * kCacheSampleBound);
    CHECK(sums.squares >= kCacheCountCap * (kCacheSampleBound - 2));
    bool evict = true;
    const CacheEntryState resolved = resolveCacheEntry({}, sums, kExposure, evict);
    CHECK(!evict);
    CHECK(resolved.weight == static_cast<float>(kCacheCountCap));
    // The clamp held the largest channel at the bound: 1024 times display white, unexposed.
    CHECK(resolved.mean.x == doctest::Approx(vcpt::kCacheSampleLimit / kExposure).epsilon(1e-6));
}

TEST_CASE("the cache's clamp keeps hue, and without it the overflow words keep the light") {
    const float3 radiance{4000.0F, 1000.0F, 100.0F}; // 2000 times display white at the largest channel, pre-exposed
    const CacheSampleWords clamped = cacheSampleWords(radiance, kExposure, true, 11, 2);
    CHECK(static_cast<float>(clamped.low.x) == doctest::Approx(kCacheSampleBound).epsilon(1e-5));
    CHECK(static_cast<float>(clamped.low.y) / static_cast<float>(clamped.low.x) == doctest::Approx(0.25).epsilon(1e-4));
    CHECK(static_cast<float>(clamped.low.z) / static_cast<float>(clamped.low.x) ==
          doctest::Approx(0.025).epsilon(1e-3));
    // Unclamped, the mean of a frame's samples (the count cap's 1024) is the light itself. The overflow words count
    // 2^22 units (1024 times display white) each, so each sample's excess is dithered coarsely: about 0.35% of noise
    // at 4000 over 1024 samples, and none at 100, below the bound.
    const CacheFrameSums sums = frameOf(radiance, kCacheCountCap, 100, false);
    bool evict = true;
    const CacheEntryState resolved = resolveCacheEntry({}, sums, kExposure, evict);
    CHECK(std::abs((resolved.mean.x / 4000.0F) - 1.0F) < 0.012F);
    CHECK(std::abs((resolved.mean.y / 1000.0F) - 1.0F) < 0.012F);
    CHECK(std::abs((resolved.mean.z / 100.0F) - 1.0F) < 1e-4F);
}

TEST_CASE("the cache's resolve keeps a window of 32 frames and evicts after 64 empty ones") {
    const float3 light{0.8F, 0.4F, 0.2F};
    CacheEntryState state;
    for (uint32_t frame = 0; frame < 400; ++frame) {
        bool evict = true;
        state = resolveCacheEntry(state, frameOf(light, 4, frame * 4), kExposure, evict);
        CHECK(!evict);
    }
    // Steady state: W = W · 31/32 + 4, so W = 128, 32 frames of 4 samples.
    CHECK(state.weight == doctest::Approx(128.0).epsilon(1e-3));
    CHECK(state.mean.x == doctest::Approx(0.8).epsilon(1e-3));
    CHECK(state.age == 400);
    // Without samples the mean stays, the weight shrinks, and the 64th empty frame evicts.
    const float3 mean = state.mean;
    for (uint32_t frame = 1; frame <= vcpt::kCacheStaleFrames; ++frame) {
        bool evict = false;
        state = resolveCacheEntry(state, {}, kExposure, evict);
        CHECK(state.mean.x == mean.x);
        CHECK(state.stale == frame);
        CHECK(evict == (frame == vcpt::kCacheStaleFrames));
    }
    CHECK(state.weight < 128.0F * 0.2F);
}

// A light change's cut (M7 step 7): an entry marked near a group's change keeps none of its history, so its mean is
// the frame's at once; one near moving emitters keeps at most the frame's samples' worth, so the two weigh alike; and
// no cap (negative) leaves the window as it was.
TEST_CASE("the cache's resolve caps history at a light change") {
    const float3 before{0.8F, 0.4F, 0.2F};
    const float3 after{0.1F, 0.1F, 0.1F};
    CacheEntryState steady;
    for (uint32_t frame = 0; frame < 400; ++frame) {
        bool evict = true;
        steady = resolveCacheEntry(steady, frameOf(before, 4, frame * 4), kExposure, evict);
    }
    REQUIRE(steady.weight == doctest::Approx(128.0).epsilon(1e-3));
    const CacheFrameSums changed = frameOf(after, 4, 7);
    bool evict = true;
    const CacheEntryState group = resolveCacheEntry(steady, changed, kExposure, evict, 0.0F);
    CHECK(group.weight == doctest::Approx(4.0));
    CHECK(group.mean.x == doctest::Approx(0.1).epsilon(1e-3));
    const CacheEntryState moved = resolveCacheEntry(steady, changed, kExposure, evict, 1.0F);
    CHECK(moved.weight == doctest::Approx(8.0));
    CHECK(moved.mean.x == doctest::Approx(0.45).epsilon(1e-3));
    const CacheEntryState uncapped = resolveCacheEntry(steady, changed, kExposure, evict);
    CHECK(uncapped.weight == doctest::Approx((steady.weight * 31.0F / 32.0F) + 4.0F).epsilon(1e-5));
    // Marked without a sample this frame, the entry keeps its mean at no weight, so the next frame's samples replace
    // it.
    const CacheEntryState empty = resolveCacheEntry(steady, {}, kExposure, evict, 0.0F);
    CHECK(empty.weight == 0.0F);
    CHECK(empty.mean.x == steady.mean.x);
}

// A noisy light, held and then switched off, at three sample rates: while it holds, history keeps its whole window and
// the mean stays within 2% of the light, and without a light change's cut the entry drains over the window.
TEST_CASE("the cache's resolve holds a noisy light's mean and drains over its window") {
    std::mt19937 random(23);
    std::exponential_distribution<float> noise(1.0F); // path-traced samples: as noisy as their mean
    for (const uint32_t kSamplesPerFrame : {16U, 8U, 1U}) {
        const auto noisyFrame = [&](float mean, uint32_t frame) {
            CacheFrameSums sums;
            for (uint32_t i = 0; i < kSamplesPerFrame; ++i) {
                accumulateCacheSample(sums, float3{1.0F, 1.0F, 1.0F} * (mean * noise(random)), kExposure, true,
                                      (frame * kSamplesPerFrame) + i, 5);
            }
            return sums;
        };
        CacheEntryState state;
        double weightSum = 0.0;
        double meanSum = 0.0;
        const uint32_t kSteadyFrames = 32000 / kSamplesPerFrame; // the same number of samples for every rate
        for (uint32_t frame = 0; frame < 100 + kSteadyFrames; ++frame) {
            bool evict = false;
            state = resolveCacheEntry(state, noisyFrame(1.0F, frame), kExposure, evict);
            if (frame >= 100) {
                weightSum += state.weight;
                meanSum += state.mean.y;
            }
        }
        const double meanWeight = weightSum / kSteadyFrames;
        const double steadyMean = meanSum / kSteadyFrames;
        uint32_t framesToDrain = 0;
        while (state.mean.y > 0.1F && framesToDrain < 1000) {
            bool evict = false;
            state = resolveCacheEntry(state, noisyFrame(0.0F, 0), kExposure, evict);
            ++framesToDrain;
        }
        MESSAGE(std::format("{} samples a frame: history weight while steady {:.1f} of {}, "
                            "mean {:.4f}, {} frames to drain to 10%",
                            kSamplesPerFrame, meanWeight, kSamplesPerFrame * vcpt::kCacheHistoryFrames, steadyMean,
                            framesToDrain));
        CAPTURE(kSamplesPerFrame);
        CHECK(steadyMean == doctest::Approx(1.0).epsilon(0.02));
        CHECK(meanWeight > 0.95 * kSamplesPerFrame * vcpt::kCacheHistoryFrames);
        CHECK(framesToDrain >= 60);
    }
}
