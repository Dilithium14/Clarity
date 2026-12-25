// The radiance cache's training where the glass and dispersion batch fixed it by measurement on the Backrooms
// (decisions 0204 and 0205), each against its switch, which brings the old behavior back.

#include "GpuContext.h"
#include "ReferenceRunner.h"
#include "RestirRunner.h"
#include "core/Math.h"
#include "renderer/RealtimeFrame.h"
#include "scene/Package.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <random>
#include <string>
#include <vector>

using namespace vcpt;
using namespace vcpt::test;

namespace {

constexpr VkExtent2D kSize{.width = 320, .height = 180};

// The trained cells' relative second moments (each one's mean squared luminance over its squared mean luminance:
// 1 + its samples' squared coefficient of variation) after `frames` still frames: the 50th, 99th and 99.9th
// percentiles. A sample boosted past its cell's light raises its cell's.
std::array<double, 3> cellMoments(GpuContext& gpu, const scene::Package& package, renderer::RealtimeSettings settings,
                                  uint32_t frames) {
    RestirRunner runner(gpu, package, kSize);
    std::mt19937 random(0);
    LightImages last;
    runner.readImages(false);
    runner.render(packageCamera(package), settings, frames - 1, random, last, false);
    runner.readImages(true);
    runner.readCache(true);
    runner.render(packageCamera(package), settings, 1, random, last, false, true);
    CHECK(runner.finiteReports().empty());
    std::vector<double> ratios;
    for (size_t i = 0; i < last.cacheFingerprints.size(); ++i) {
        const float4& resolved = last.cacheResolved[i];
        const double mean = luminance(float3{resolved.x, resolved.y, resolved.z});
        if (last.cacheFingerprints[i] == 0 || resolved.w <= 0.0F || mean <= 0.0) {
            continue;
        }
        ratios.push_back(static_cast<double>(std::bit_cast<float>(last.cacheMoments[i].x)) / (mean * mean));
    }
    REQUIRE(!ratios.empty());
    std::ranges::sort(ratios);
    const auto at = [&](double share) {
        return ratios[static_cast<size_t>(share * static_cast<double>(ratios.size() - 1))];
    };
    return {at(0.5), at(0.99), at(0.999)};
}

// The trained cells' light by color: each cell's chroma, (|R - G| + |B - G|) / (R + G + B), averaged over the trained
// cells by their history weight.
double cellChroma(GpuContext& gpu, const scene::Package& package, renderer::RealtimeSettings settings,
                  uint32_t frames) {
    RestirRunner runner(gpu, package, kSize);
    std::mt19937 random(0);
    LightImages last;
    runner.readImages(false);
    runner.render(packageCamera(package), settings, frames - 1, random, last, false);
    runner.readImages(true);
    runner.readCache(true);
    runner.render(packageCamera(package), settings, 1, random, last, false, true);
    CHECK(runner.finiteReports().empty());
    double chroma = 0.0;
    double weights = 0.0;
    for (size_t i = 0; i < last.cacheFingerprints.size(); ++i) {
        const float4& resolved = last.cacheResolved[i];
        const double sum = static_cast<double>(resolved.x) + resolved.y + resolved.z;
        if (last.cacheFingerprints[i] == 0 || resolved.w <= 0.0F || sum <= 0.0) {
            continue;
        }
        chroma += resolved.w * (std::abs(resolved.x - resolved.y) + std::abs(resolved.z - resolved.y)) / sum;
        weights += resolved.w;
    }
    REQUIRE(weights > 0.0);
    return chroma / weights;
}

} // namespace

// Cache training's Russian roulette decides on the throughput since the last written vertex (decision 0204): every
// written vertex estimates its own cell, and decided on the whole path's throughput (pbrt-v4's rule, `Path`), a vertex
// that still carries most of its own light took the survivor's boost for the path's darkness before it, a sample many
// times its cell's light, held for the history's frames as a cell-sized blotch. The cells' relative second moments
// show those samples where the image averages them away (at 320 x 180 the Backrooms' image showed no difference; the
// decision measured its blotches at 1440p): the 99th percentile over the trained cells, `Vertex` against `Path`, on
// thin_wall (light behind a partition, reached by dark paths) and mirror_room. Measured 2026-12-08 (one seed, 60 still
// frames): thin_wall 43.39 against 23.61, median 2.74 against 1.71; mirror_room 47.44 against 24.97.
TEST_CASE("cache training's roulette boosts no written vertex for the path's darkness before it") {
    runGpuTest([](GpuContext& gpu) {
        for (const char* scene : {"thin_wall", "mirror_room"}) {
            CAPTURE(scene);
            const scene::Package package = loadCooked(scene);
            renderer::RealtimeSettings settings;
            settings.trainingRoulette = renderer::TrainingRoulette::Path;
            const std::array<double, 3> path = cellMoments(gpu, package, settings, 60);
            settings.trainingRoulette = renderer::TrainingRoulette::Vertex;
            const std::array<double, 3> vertex = cellMoments(gpu, package, settings, 60);
            MESSAGE(std::format("{}: the cells' relative second moments, median {:.3f} and 99th percentile {:.2f} with "
                                "the whole path's roulette, {:.3f} and {:.2f} with the vertex's",
                                scene, path[0], path[1], vertex[0], vertex[1]));
            CHECK(vertex[1] < 0.75 * path[1]);
        }
    });
}

// Cache training refracts at n_d (decision 0205): with dispersion's wavelengths (`cacheTrainingDispersion`, 0201's
// training), a cell reached by a few paths through dispersive glass held a colored mean, which the glass's leftover
// light shows undenoised as a colored blob. On dispersive_glass, a gray room lit white, the trained cells' mean chroma
// with training at n_d against with wavelengths. Measured 2026-12-08 (one seed, 60 still frames): 0.00142 against
// 0.03764.
TEST_CASE("cache training at n_d keeps the cells' light uncolored by dispersion") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("dispersive_glass");
        renderer::RealtimeSettings settings;
        const double nd = cellChroma(gpu, package, settings, 60);
        settings.cacheTrainingDispersion = true;
        const double dispersed = cellChroma(gpu, package, settings, 60);
        MESSAGE(std::format("dispersive_glass: the cells' mean chroma {:.5f} trained at n_d, {:.5f} with wavelengths",
                            nd, dispersed));
        CHECK(nd < 0.5 * dispersed);
    });
}
