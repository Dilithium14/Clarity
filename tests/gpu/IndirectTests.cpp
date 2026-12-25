// The indirect path (the design notes, "Testing", GPU tests 1 and 2): without the radiance
// cache and with the reference's bounce limit, the real-time indirect light must converge to the reference's indirect
// layer, and ReSTIR's direct light plus the indirect light to the reference's direct and indirect layers together, so
// nothing is counted twice or left out (invariant 1). Compared block by block as RestirRunner.h describes.

#include "GpuContext.h"
#include "ReferenceRunner.h"
#include "RestirRunner.h"
#include "renderer/ExrFile.h"
#include "renderer/FiniteCheck.h"
#include "renderer/RealtimeFrame.h"
#include "renderer/Reference.h"
#include "scene/GpuScene.h"
#include "scene/Package.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <functional>
#include <memory>
#include <numbers>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

using namespace vcpt;
using namespace vcpt::test; // RestirRunner.h's runner, constants and comparisons

namespace {

// What a comparison sums on each side.
enum class Layers : uint8_t {
    Indirect,          // the real-time indirect light against the reference's indirect layer
    DirectAndIndirect, // ReSTIR's direct light plus the indirect light against both layers
};

// The reference's bounce limit, which the real-time path matches with one bounce fewer: the reference counts the
// primary hit's.
constexpr uint32_t kReferenceBounces = renderer::kReferenceMaxBounces;

std::vector<float4> sum(const std::vector<float4>& a, const std::vector<float4>& b) {
    std::vector<float4> result(a.size());
    for (size_t i = 0; i < a.size(); ++i) {
        result[i] = a[i] + b[i];
    }
    return result;
}

// Renders the configuration on both sides and compares `layers` block by block (returning the comparison, whose
// image mean a caller may hold too). The configuration's settings must have the indirect path on.
BlockComparison compareIndirect(GpuContext& gpu, const Configuration& configuration, Layers layers, bool check = true) {
    CAPTURE(configuration.name);
    REQUIRE(configuration.settings.indirectBounces > 0);
    const scene::Package package = loadCooked(configuration.scene);
    const renderer::Camera camera = configuration.camera ? *configuration.camera : packageCamera(package);

    BlockMeans reference;
    {
        ReferenceRunner runner(gpu, package, kExtent);
        if (configuration.prepare) {
            configuration.prepare(runner.scene());
        }
        for (uint32_t run = 0; run < kRuns; ++run) {
            const Means means = runner.render(camera, {.maxBounces = kReferenceBounces, .seed = run}, kFramesPerRun);
            addBlockMeans(reference, layers == Layers::Indirect ? means.indirect : sum(means.direct, means.indirect));
        }
        CHECK(runner.finiteReports().empty());
    }

    BlockMeans ours;
    {
        RestirRunner runner(gpu, package, kExtent,
                            {.name = "scene", .emitterPieceSize = configuration.emitterPieceSize});
        if (configuration.prepare) {
            configuration.prepare(runner.scene());
        }
        for (uint32_t run = 0; run < kRuns; ++run) {
            renderer::RealtimeSettings settings = layerComparable(configuration.settings);
            settings.seed = run;
            std::mt19937 random(run);
            LightImages last;
            const std::vector<float4> direct = runner.render(camera, settings, kFramesPerRun, random, last);
            REQUIRE(last.indirectMean.size() == direct.size());
            addBlockMeans(ours, layers == Layers::Indirect ? last.indirectMean : sum(direct, last.indirectMean));
        }
        const std::vector<renderer::FiniteReport> reports = runner.finiteReports();
        for (const renderer::FiniteReport& report : reports) {
            INFO(std::format("{} at ({}, {})", report.check, report.x, report.y));
        }
        CHECK(reports.empty());
    }

    const BlockComparison comparison = compareBlocks(ours, reference, check);
    MESSAGE(std::format("{}: {}; {} x {} frames a side", configuration.name, comparison.summary, kRuns, kFramesPerRun));
    return comparison;
}

// The validation scenes with indirect light worth testing: the direct-light set (glossy and mirror metal among them),
// plus the thin wall, whose partition must not leak.
std::vector<Configuration> indirectScenes(const renderer::RealtimeSettings& settings, const std::string& suffix) {
    std::vector<Configuration> scenes = directLightScenes(settings, suffix);
    scenes.push_back({.scene = "thin_wall", .name = "thin_wall" + suffix, .settings = settings});
    return scenes;
}

// ReSTIR GI's reuse tests' scenes: the indirect set, plus lit_crease's close view of a lit corner, where most sample
// points lie within the reconnection distance of some receiver (decision 0101), so a one-sided distance test shows.
std::vector<Configuration> giScenes(const renderer::RealtimeSettings& settings, const std::string& suffix) {
    std::vector<Configuration> scenes = indirectScenes(settings, suffix);
    scenes.push_back({.scene = "lit_crease", .name = "lit_crease" + suffix, .settings = settings});
    return scenes;
}

// The unbiased mode: the cache off, the reference's depth, every pixel traced; ReSTIR without reuse (its direct light
// isn't compared here, and reuse would only cost time).
renderer::RealtimeSettings unbiasedIndirect(renderer::IndirectResolution resolution) {
    return {.temporalReuse = false,
            .spatialReuse = false,
            .indirectBounces = renderer::kMaxIndirectBounces,
            .indirectResolution = resolution,
            .radianceCache = false};
}

} // namespace

// Primary surface replacement (M8 step 9; decision 0096) by the total: through smooth mirrors, which are deltas, the
// replaced surface's light times the mirrors' reflectance is exactly what the reference's paths bring through them.
// The lit view without the denoiser or the resolve (the raw estimators: emission, ReSTIR DI's direct light and the
// indirect path, unbiased: no cache, the reference's depth), at mip 0 as the reference reads textures, block by block
// against the reference's total. mirror_room's mirrors show its patterned room once and twice and the ceiling panel;
// mirror_corridor's shows a glossy wall and the emitter at its end. Light layers can't be compared through mirrors
// (layerComparable), so this is replacement's check against the reference. Measured 2026-10-28: mirror_room -0.13%
// (-1.0 se), worst block 3.15 se; mirror_corridor -0.16% (-1.4 se), 2.20 se. The deliberate breakage, the replaced
// surface seen from the camera instead of its virtual eye, fails mirror_corridor's glossy wall at 106.6 se.
// Through smooth glass (M10 step 2, stage 3 part 3, decision 0173): the refracted chain's surface plus the glass's
// leftover light (passes.Indirect's glassReflections, unclamped, its inner reflections as the path: the cache is off).
// Measured 2026-12-02: glass_spheres +0.36% (+0.9 se), worst block 2.66 se; glass_spheres_smooth_shaded +0.27%
// (+0.8 se), 2.38 se. Without the leftover light both fail (6.90 and 9.13 se, the smooth sphere's block 12% dark);
// without its inner reflections the smooth-shaded spheres' worst block is 3.99 se (6% dark).
// Through thin glass panes (M10 step 3, stage 3 part 3): the chain goes straight on through the slanted pane, and the
// pane's reflection is its leftover light. Measured 2026-12-06: thin_glass +0.29% (+0.7 se), worst block 3.24 se.
// Through colored glass (M10 step 7): the chain takes each refraction's tint and the absorption along each segment
// inside, as do the leftover light's tree and paths. Measured 2026-12-07: see the decision record.
// Through a 3 cm slab of IOR 2.42 standing on the floor onto the floor behind it (glass_slab_floor, the Backrooms'
// diamond pane's shape): measured 2026-12-16, worst block 3.62 se, image mean +0.13% (+0.4 se); with the light made
// light-only, 5.74 se and -0.16% (-1.8 se).
// Through an absorbing slab the floor runs through (colored_slab_floor): the inner branch's path starts inside the
// glass and may end on the floor there, its first segment absorbed.
// Through a smooth clear coat's own reflection (clear_coat, decision 0238): measured 2026-12-18, worst block 3.17 se,
// image mean +0.48% (+1.2 se). With that reflection lost it fails at 11.8 se, counted twice at 12.0.
// With an orange pane between that coat and the light it mirrors (coat_under_pane): measured 2026-12-21, worst block
// 2.28 se; with the light's tint lost, 13.89 se.
// Of smooth coats seen directly, in a mirror, through solid glass and a pane, and in each other, under light-only
// lamps (coat_views, decision 0255): measured 2026-12-24, worst block 3.00 se, image mean -0.12% (-2.4 se).
// Beside metal whose lobe is a near-mirror's only across its brush (stretched_mirrors, decision 0243), which isn't
// replaced: measured 2026-12-21, worst block 3.08 se; followed as a mirror, 10.97 se.
TEST_CASE("primary surface replacement's lit view converges to the reference's total through mirrors") {
    runGpuTest([](GpuContext& gpu) {
        renderer::RealtimeSettings settings = unbiasedIndirect(renderer::IndirectResolution::Full);
        settings.primarySurfaceReplacement = true;
        settings.primaryTextureFiltering = false;
        settings.denoise = false;
        settings.resolve = false;
        settings.glassReflectionLimit = 0.0F; // the glass's leftover light whole and unclamped: unbiased
        // And so without what its layer biases: the history's firefly guard (decision 0219), the clip of curved faces'
        // history on frames that aren't still (0224), and the filter, whose stops drop rare bright samples.
        settings.glassLayerFireflyScale = 0.0F;
        settings.stillAccumulationDelay = 0;
        settings.glassLayerFilterSteps = 0;
        settings.glassInnerReflections = true;
        for (const char* scene :
             {"mirror_room", "mirror_corridor", "glass_spheres", "glass_spheres_smooth_shaded", "thin_glass",
              "colored_glass", "pane_before_glass", "pane_pair_before_glass", "glass_slab_floor", "colored_slab_floor",
              "clear_coat", "coat_under_pane", "coat_views", "stretched_mirrors"}) {
            CAPTURE(scene);
            const scene::Package package = loadCooked(scene);
            const renderer::Camera camera = packageCamera(package);
            BlockMeans reference;
            {
                ReferenceRunner runner(gpu, package, kExtent);
                for (uint32_t run = 0; run < kRuns; ++run) {
                    const Means means =
                        runner.render(camera, {.maxBounces = kReferenceBounces, .seed = run}, kFramesPerRun);
                    addBlockMeans(reference, sum(means.emission, sum(means.direct, means.indirect)));
                }
                CHECK(runner.finiteReports().empty());
            }
            BlockMeans ours;
            {
                RestirRunner runner(gpu, package, kExtent);
                for (uint32_t run = 0; run < kRuns; ++run) {
                    renderer::RealtimeSettings seeded = settings;
                    seeded.seed = run;
                    std::mt19937 random(run);
                    LightImages last;
                    runner.render(camera, seeded, kFramesPerRun, random, last);
                    REQUIRE(!last.litMean.empty());
                    addBlockMeans(ours, last.litMean);
                }
                CHECK(runner.finiteReports().empty());
            }
            const BlockComparison comparison = compareBlocks(ours, reference, true);
            MESSAGE(std::format("{}, replaced, by the total: {}; {} x {} frames a side", scene, comparison.summary,
                                kRuns, kFramesPerRun));
        }
    });
}

// The leftover light's tree (glassTreeToCache, what the default settings trace) through an absorbing slab whose foot
// the floor runs through (colored_slab_floor): a ray inside that ends on the floor is absorbed along that segment too,
// as the reference's is. The view is a centimeter up the slab's front face, 45 degrees down: the chain leaves by the
// back face just above the floor, and its reflection back inside ends on the strip glowing there. Blue, which the glass
// absorbs most, over red. Measured 2026-12-18: 0.973 of the reference's, 1.819 with that segment unabsorbed.
TEST_CASE("the glass's reflections inside are absorbed where they end on a surface inside the body") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("colored_slab_floor");
        const renderer::Camera camera{
            .viewToWorld = lookAt({0.278F, 0.1905F, 0.1732F}, {0.278F, 0.0137F, 0.35F}, {0.0F, 1.0F, 0.0F}),
            .verticalFov = 1.4F * std::numbers::pi_v<float> / 180.0F};
        const auto mean = [](const std::vector<float4>& image) {
            std::array<double, 3> total{};
            for (const float4& pixel : image) {
                total[0] += pixel.x / static_cast<double>(image.size());
                total[1] += pixel.y / static_cast<double>(image.size());
                total[2] += pixel.z / static_cast<double>(image.size());
            }
            return total;
        };
        std::array<double, 3> reference{};
        {
            ReferenceRunner runner(gpu, package, kExtent);
            const Means means = runner.render(camera, {.maxBounces = kReferenceBounces}, 4 * kFramesPerRun);
            reference = mean(sum(means.emission, sum(means.direct, means.indirect)));
        }
        const auto realtime = [&](bool inner) {
            renderer::RealtimeSettings settings;
            settings.denoise = false;
            settings.resolve = false;
            settings.fireflyClamp = false;
            settings.glassInnerReflections = inner;
            RestirRunner runner(gpu, package, kExtent);
            std::mt19937 random(3);
            LightImages last;
            runner.render(camera, settings, 256, random, last); // the cache warms up
            runner.render(camera, settings, kFramesPerRun, random, last, false, true);
            return mean(last.litMean);
        };
        const std::array<double, 3> with = realtime(true);
        const std::array<double, 3> without = realtime(false);
        const double bias = (with[2] / with[0]) / (reference[2] / reference[0]);
        MESSAGE(
            std::format("colored_slab_floor through the foot: reference {:.4f} {:.4f} {:.4f}, real time {:.4f} "
                        "{:.4f} {:.4f}, without the inner reflections {:.4f} {:.4f} {:.4f}; blue over red {:.4f} of "
                        "the reference's",
                        reference[0], reference[1], reference[2], with[0], with[1], with[2], without[0], without[1],
                        without[2], bias));
        CHECK(bias == doctest::Approx(1.0).epsilon(0.1));
    });
}

// Dispersion in the real-time view (decision 0200): the three bands, resampled from the lit view, against the spectral
// reference on dispersive_glass, whose ball lens and faceted gem split the strip light's colors. The bands are an
// approximation (each band's wavelengths take the band's response; a gem's facets map the screen to unrelated places,
// and there a band keeps the pixel's own color), so the test is that they bring the view closer to the reference's
// colors than refracting at the d line alone, not that they converge to it: the error of each pixel's chroma (R - G and
// B - G, linear), summed over the image, with the bands on and off, both at the raw estimators (no denoiser, no
// resolve). The other light through the glass (its leftover reflections, the paths, the cache) still refracts at the
// d line. Measured 2026-12-07: bands 0.00366, d line 0.0117 (ratio 0.313), with the paths and caustics dispersing
// (decision 0201); before that, 0.249, and 0.330 drawing each band's wavelength by the visible distribution instead of
// its channel's response (decision 0200).
TEST_CASE("Dispersion's bands bring the view through dispersive glass closer to the spectral reference") {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kDispersionExtent{.width = 240, .height = 180};
        constexpr uint32_t kDispersionRuns = 4;
        constexpr uint32_t kDispersionFrames = 128;
        const scene::Package package = loadCooked("dispersive_glass");
        const renderer::Camera camera = packageCamera(package);
        const size_t pixels = size_t{kDispersionExtent.width} * kDispersionExtent.height;
        std::vector<float4> reference(pixels, float4{});
        {
            ReferenceRunner runner(gpu, package, kDispersionExtent);
            for (uint32_t run = 0; run < kDispersionRuns; ++run) {
                const Means means =
                    runner.render(camera, {.maxBounces = kReferenceBounces, .seed = run}, kDispersionFrames);
                const std::vector<float4> total = sum(means.emission, sum(means.direct, means.indirect));
                for (size_t i = 0; i < pixels; ++i) {
                    reference[i] += total[i] * (1.0F / kDispersionRuns);
                }
            }
            CHECK(runner.finiteReports().empty());
        }
        const auto render = [&](bool bands) {
            renderer::RealtimeSettings settings = unbiasedIndirect(renderer::IndirectResolution::Full);
            settings.primarySurfaceReplacement = true;
            settings.primaryTextureFiltering = false;
            settings.denoise = false;
            settings.resolve = false;
            settings.glassReflectionLimit = 0.0F;
            settings.glassInnerReflections = true;
            settings.dispersionBands = bands;
            std::vector<float4> mean(pixels, float4{});
            RestirRunner runner(gpu, package, kDispersionExtent);
            for (uint32_t run = 0; run < kDispersionRuns; ++run) {
                renderer::RealtimeSettings seeded = settings;
                seeded.seed = run;
                std::mt19937 random(run);
                LightImages last;
                runner.render(camera, seeded, kDispersionFrames, random, last);
                REQUIRE(!last.litMean.empty());
                for (size_t i = 0; i < pixels; ++i) {
                    mean[i] += last.litMean[i] * (1.0F / kDispersionRuns);
                }
            }
            CHECK(runner.finiteReports().empty());
            return mean;
        };
        const auto chromaError = [&](const std::vector<float4>& image) {
            double error = 0.0;
            double scale = 0.0;
            for (size_t i = 0; i < pixels; ++i) {
                const float4 d = image[i] - reference[i];
                const double rg = d.x - d.y;
                const double bg = d.z - d.y;
                error += (rg * rg) + (bg * bg);
                const double y = (0.2126 * reference[i].x) + (0.7152 * reference[i].y) + (0.0722 * reference[i].z);
                scale += y * y;
            }
            return error / scale;
        };
        const double on = chromaError(render(true));
        const double off = chromaError(render(false));
        MESSAGE(std::format("dispersive_glass, chroma error against the reference: bands {:.4g}, d line alone {:.4g} "
                            "(ratio {:.3f}); {} x {} frames a side at {} x {}",
                            on, off, on / off, kDispersionRuns, kDispersionFrames, kDispersionExtent.width,
                            kDispersionExtent.height));
        CHECK(on < off);
    });
}

namespace {

// Each block's luminance variance between runs: how noisy one run's image is there.
std::vector<double> blockVariances(const BlockMeans& runs) {
    std::vector<double> variances;
    for (size_t b = 0; b < runs.front().size(); ++b) {
        std::vector<double> values;
        values.reserve(runs.size());
        for (const auto& run : runs) {
            values.push_back(luminance(run[b]));
        }
        variances.push_back(spread(values).variance);
    }
    return variances;
}

} // namespace

// Caustics by manifold next event estimation (M10 step 2, caustics option (a)): glass_room's floor in the glass
// sphere's shadow and caustic, lit only through the sphere. The lit view without the denoiser, the resolve or the
// cache, block by block against the reference's total, as replacement's test above: the manifold samples and the
// paths' BSDF hits through the glass share that light by MIS, so neither half alone passes. And the point of it: one
// run's image is far less noisy than with the paths alone, over the quarter of the blocks where the paths are noisiest.
// Measured 2026-12-03: worst block 4.66 se, image mean -0.18% (-0.9 se); variance 0.147 of the paths' alone.
// Deliberately broken, the manifold sample at weight 1 (the caustic counted twice), the worst block reads 9.75 se and
// the image mean +3.1% (+14.5 se).
constexpr double kCausticVarianceRatio = 0.3; // twice the measured 0.147

TEST_CASE("Caustics by manifold next event estimation converge to the reference's total, with less noise") {
    runGpuTest([](GpuContext& gpu) {
        renderer::RealtimeSettings settings = unbiasedIndirect(renderer::IndirectResolution::Full);
        settings.primarySurfaceReplacement = true;
        settings.primaryTextureFiltering = false;
        settings.denoise = false;
        settings.resolve = false;
        settings.glassReflectionLimit = 0.0F;
        settings.glassInnerReflections = true;
        const scene::Package package = loadCooked("glass_room");
        // Down at the floor in the sphere's shadow and caustic, the sphere itself out of view.
        const renderer::Camera camera{.viewToWorld = lookAt({1.6F, 1.4F, 2.4F}, {1.0F, 0.0F, 1.6F}, {0.0F, 1.0F, 0.0F}),
                                      .verticalFov = 60.0F * std::numbers::pi_v<float> / 180.0F};
        BlockMeans reference;
        {
            ReferenceRunner runner(gpu, package, kExtent);
            for (uint32_t run = 0; run < kRuns; ++run) {
                const Means means =
                    runner.render(camera, {.maxBounces = kReferenceBounces, .seed = run}, kFramesPerRun);
                addBlockMeans(reference, sum(means.emission, sum(means.direct, means.indirect)));
            }
            CHECK(runner.finiteReports().empty());
        }
        const auto render = [&](bool caustics) {
            BlockMeans ours;
            RestirRunner runner(gpu, package, kExtent);
            for (uint32_t run = 0; run < kRuns; ++run) {
                renderer::RealtimeSettings seeded = settings;
                seeded.seed = run;
                seeded.causticMnee = caustics;
                std::mt19937 random(run);
                LightImages last;
                runner.render(camera, seeded, kFramesPerRun, random, last);
                REQUIRE(!last.litMean.empty());
                addBlockMeans(ours, last.litMean);
            }
            CHECK(runner.finiteReports().empty());
            return ours;
        };
        const BlockMeans caustics = render(true);
        const BlockComparison comparison = compareBlocks(caustics, reference, true);
        const BlockMeans paths = render(false);
        // Over the quarter of the blocks where the paths alone are noisiest: where the caustics are.
        const std::vector<double> withCaustics = blockVariances(caustics);
        const std::vector<double> withPaths = blockVariances(paths);
        std::vector<size_t> order(withPaths.size());
        std::ranges::iota(order, size_t{0});
        std::ranges::sort(order, [&](size_t a, size_t b) { return withPaths[a] > withPaths[b]; });
        double numerator = 0.0;
        double denominator = 0.0;
        for (size_t i = 0; i < order.size() / 4; ++i) {
            numerator += withCaustics[order[i]];
            denominator += withPaths[order[i]];
        }
        const double ratio = numerator / denominator;
        MESSAGE(
            std::format("glass_room, caustics by MNEE, by the total: {}; variance {:.3f} of the paths' alone; {} x {} "
                        "frames a side",
                        comparison.summary, ratio, kRuns, kFramesPerRun));
        CHECK(ratio < kCausticVarianceRatio);
    });
}

namespace {

// The raw frame's chroma noise (R - G and B - G, linear) between seeds of a still view, its root mean square over the
// image relative to the image's mean luminance, after `frames` frames (decisions 0212 and 0214).
double seedChromaNoise(GpuContext& gpu, const scene::Package& package, const renderer::Camera& camera,
                       renderer::RealtimeSettings settings, VkExtent2D extent, uint32_t frames) {
    static constexpr uint32_t kSeeds = 4;
    const size_t pixels = size_t{extent.width} * extent.height;
    std::array<std::vector<float4>, kSeeds> images;
    for (uint32_t seed = 0; seed < kSeeds; ++seed) {
        settings.denoise = false;
        settings.resolve = false;
        settings.seed = seed;
        RestirRunner runner(gpu, package, extent);
        std::mt19937 random(seed);
        LightImages last;
        runner.readImages(false);
        runner.render(camera, settings, frames, random, last, false);
        runner.readImages(true);
        runner.render(camera, settings, 1, random, last, false, true);
        CHECK(runner.finiteReports().empty());
        REQUIRE(last.litMean.size() == pixels);
        images[seed] = last.litMean;
    }
    double squares = 0.0;
    double light = 0.0;
    for (size_t i = 0; i < pixels; ++i) {
        std::array<double, 2> mean{};
        for (const std::vector<float4>& image : images) {
            mean[0] += (double(image[i].x) - image[i].y) / kSeeds;
            mean[1] += (double(image[i].z) - image[i].y) / kSeeds;
            light += luminance(float3{image[i].x, image[i].y, image[i].z}) / kSeeds;
        }
        for (const std::vector<float4>& image : images) {
            const double red = double(image[i].x) - image[i].y - mean[0];
            const double blue = double(image[i].z) - image[i].y - mean[1];
            squares += (red * red) + (blue * blue);
        }
    }
    const double count = static_cast<double>(pixels) * kSeeds;
    return std::sqrt(squares / count) / (light / static_cast<double>(pixels));
}

} // namespace

// Glossy surfaces' paths refract at n_d (decision 0212): dispersive_glass_metal's rough metal plate (alpha 0.12) where
// the ball lens's caustic lands, seen from the caustic test's camera below. A path off the metal that takes one
// wavelength in the glass comes back saturated, and the metal shows it nearly as sharply as it arrives: in the
// Backrooms, single blue, green and red pixels on the signs' metal letters that changed every frame. The raw frame's
// chroma noise between seeds (seedChromaNoise) over the plate's view, with the glossy surfaces' wavelengths and
// without. Measured 2026-12-09: 0.0565 at n_d, 9.39 with wavelengths.
TEST_CASE("Glossy surfaces' paths through dispersive glass carry no wavelength's color noise") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("dispersive_glass_metal");
        const renderer::Camera camera{.viewToWorld =
                                          lookAt({0.17F, 0.32F, -0.12F}, {0.19F, 0.0F, 0.06F}, {0.0F, 1.0F, 0.0F}),
                                      .verticalFov = 30.0F * std::numbers::pi_v<float> / 180.0F};
        const auto chromaNoise = [&](bool glossy) {
            renderer::RealtimeSettings settings;
            settings.glossyPathDispersion = glossy;
            return seedChromaNoise(gpu, package, camera, settings, {.width = 160, .height = 120}, 24);
        };
        const double without = chromaNoise(false);
        const double with = chromaNoise(true);
        MESSAGE(
            std::format("dispersive_glass_metal's plate: chroma noise {:.4f} of its luminance with glossy surfaces at "
                        "n_d, {:.4f} with their wavelengths (ratio {:.3f})",
                        without, with, without / with));
        CHECK(without < 0.5 * with);
    });
}

// A path's wavelength colors only the emission its glass chain finds (decision 0214): past the glass, its first rough
// vertex ends the wavelength, so the room the glass refracts reaches the camera's surface uncolored. dispersive_glass
// from below the strip light, looking down at the floor between the back wall and the two glass objects (the glass out
// of view), which sees the lit floor before them through the glass. With each path's wavelength coloring all its
// light, one wavelength's saturated color reached the surface wherever a path crossed the glass (the Backrooms'
// colored blotches on walls behind the showcase). The raw frame's chroma noise between seeds over the paths' light
// samples and cache reads alone, with the chain's rule and with decision 0201's. Measured 2026-12-09: 0.0010 of the
// luminance with the chain's rule, 1.2183 with decision 0201's.
TEST_CASE("Paths through dispersive glass color only the emission their glass chain finds") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("dispersive_glass");
        const renderer::Camera camera{.viewToWorld =
                                          lookAt({0.28F, 0.28F, 0.55F}, {0.28F, 0.0F, 0.43F}, {0.0F, 1.0F, 0.0F}),
                                      .verticalFov = 30.0F * std::numbers::pi_v<float> / 180.0F};
        const auto chromaNoise = [&](bool broad) {
            renderer::RealtimeSettings settings;
            settings.broadPathDispersion = broad;
            // The light the rule uncolors alone: the paths' light samples and cache reads, without the emission their
            // BSDF rays find (the chain's caustic, colored either way) and the manifold samples (the same caustic).
            settings.indirectTerms = VCPT_INDIRECT_TERM_ALL & ~VCPT_INDIRECT_TERM_EMISSION;
            settings.causticMnee = false;
            return seedChromaNoise(gpu, package, camera, settings, {.width = 160, .height = 120}, 24);
        };
        const double chain = chromaNoise(false);
        const double broad = chromaNoise(true);
        MESSAGE(std::format("dispersive_glass behind the glass: chroma noise {:.4f} of its luminance with the chain's "
                            "rule, {:.4f} with every path's light colored (ratio {:.3f})",
                            chain, broad, chain / broad));
        CHECK(chain < 0.1 * broad);
    });
}

namespace {

// The squared chroma bias of the real time's converged view of the floor before `scene`'s ball lens against the
// reference, in its standard errors (the tests below).
double dispersedCausticBias(GpuContext& gpu, const char* scene) {
    constexpr VkExtent2D kCausticExtent{.width = 160, .height = 120};
    constexpr uint32_t kCausticRuns = 8;
    constexpr uint32_t kCausticFrames = 512;
    renderer::RealtimeSettings settings = unbiasedIndirect(renderer::IndirectResolution::Full);
    settings.primarySurfaceReplacement = true;
    settings.primaryTextureFiltering = false;
    settings.denoise = false;
    settings.resolve = false;
    settings.glassReflectionLimit = 0.0F;
    settings.glassInnerReflections = true;
    const scene::Package package = loadCooked(scene);
    // Down at the floor before the ball lens, the glass out of view.
    const renderer::Camera camera{.viewToWorld =
                                      lookAt({0.17F, 0.32F, -0.12F}, {0.19F, 0.0F, 0.06F}, {0.0F, 1.0F, 0.0F}),
                                  .verticalFov = 30.0F * std::numbers::pi_v<float> / 180.0F};
    const size_t pixels = size_t{kCausticExtent.width} * kCausticExtent.height;
    // Per pixel: each run's chroma (R - G, B - G) and luminance.
    using Runs = std::vector<std::vector<std::array<double, 3>>>;
    const auto chroma = [&](const std::vector<float4>& image) {
        std::vector<std::array<double, 3>> values(pixels);
        for (size_t i = 0; i < pixels; ++i) {
            values[i] = {double(image[i].x) - image[i].y, double(image[i].z) - image[i].y,
                         (0.2126 * image[i].x) + (0.7152 * image[i].y) + (0.0722 * image[i].z)};
        }
        return values;
    };
    Runs reference;
    {
        ReferenceRunner runner(gpu, package, kCausticExtent);
        for (uint32_t run = 0; run < kCausticRuns; ++run) {
            const Means means = runner.render(camera, {.maxBounces = kReferenceBounces, .seed = run}, kCausticFrames);
            reference.push_back(chroma(sum(means.emission, sum(means.direct, means.indirect))));
        }
        CHECK(runner.finiteReports().empty());
    }
    Runs ours;
    {
        RestirRunner runner(gpu, package, kCausticExtent);
        for (uint32_t run = 0; run < kCausticRuns; ++run) {
            renderer::RealtimeSettings seeded = settings;
            seeded.seed = run;
            std::mt19937 random(run);
            LightImages last;
            runner.render(camera, seeded, kCausticFrames, random, last);
            REQUIRE(!last.litMean.empty());
            ours.push_back(chroma(last.litMean));
        }
        CHECK(runner.finiteReports().empty());
    }
    const auto moments = [&](const Runs& runs, size_t i, size_t k, double& mean, double& varianceOfMean) {
        mean = 0.0;
        for (const auto& run : runs) {
            mean += run[i][k] / static_cast<double>(runs.size());
        }
        double squares = 0.0;
        for (const auto& run : runs) {
            squares += (run[i][k] - mean) * (run[i][k] - mean);
        }
        varianceOfMean = squares / static_cast<double>((runs.size() - 1) * runs.size());
    };
    double bias = 0.0;
    double biasSquares = 0.0;
    double scale = 0.0;
    for (size_t i = 0; i < pixels; ++i) {
        double pixelBias = 0.0;
        for (size_t k = 0; k < 2; ++k) {
            double a = 0.0;
            double va = 0.0;
            double b = 0.0;
            double vb = 0.0;
            moments(ours, i, k, a, va);
            moments(reference, i, k, b, vb);
            pixelBias += ((a - b) * (a - b)) - va - vb;
        }
        double y = 0.0;
        double vy = 0.0;
        moments(reference, i, 2, y, vy);
        bias += pixelBias;
        biasSquares += pixelBias * pixelBias;
        scale += y * y;
    }
    const auto n = static_cast<double>(pixels);
    const double standardError = std::sqrt(std::max(biasSquares - (bias * bias / n), 0.0) / (n - 1.0) * n);
    MESSAGE(std::format("{}, dispersed caustics: squared chroma bias {:.4g} ({:+.2f} standard errors) "
                        "of the reference's squared luminance; {} x {} frames a side at {} x {}",
                        scene, bias / scale, bias / standardError, kCausticRuns, kCausticFrames, kCausticExtent.width,
                        kCausticExtent.height));
    return bias / standardError;
}

} // namespace

// Dispersed caustics (decision 0201): dispersive_glass's floor before the ball lens, where the strip light comes
// through it in colored fringes, the glass out of view. Each path follows a wavelength from its first dispersive glass,
// as the reference's, and the manifold samples walk at a wavelength of their own, their MIS weights against the paths
// at the paths' wavelengths: unbiased. The fringes are narrower than the block comparison's blocks, and the
// wavelengths' color noise outweighs them in each pixel's error, so the test estimates each pixel's squared chroma bias
// (R - G and B - G, linear) against the reference without the noise: the squared difference of the means less both
// sides' variances of their means (from the runs' spread), summed over the image relative to the reference's squared
// luminance, and against its standard error (from the pixels' spread). Measured 2026-12-07: -0.12 standard errors
// (0.000129 of the squared luminance, negative: within the noise); with the paths and manifold samples at the d line,
// +9.50 (0.0070). About two minutes: the noise terms shrink with the frames, the bias doesn't.
TEST_CASE("Dispersed caustics converge to the reference's colors") {
    runGpuTest([](GpuContext& gpu) { CHECK(dispersedCausticBias(gpu, "dispersive_glass") < 4.0); });
}

// The same where the paths find the strip light through the glass and then off a smooth mirror
// (dispersive_glass_mirror): the wavelength lasts through a delta bounce, as its direction does. Ended at the mirror,
// the fringes came back white.
TEST_CASE("Dispersed caustics keep the reference's colors past a smooth mirror") {
    runGpuTest([](GpuContext& gpu) { CHECK(dispersedCausticBias(gpu, "dispersive_glass_mirror") < 4.0); });
}

// Light-only emitters' caustics (decision 0175): glass_room_light_only's ceiling panel is light-only, so no ray finds
// it and its light reaches the floor in the sphere's shadow only through manifold samples, in both renderers, at the
// first rough vertex the camera sees through delta bounces. The same view and settings as above, by the total.
// Measured 2026-12-03: see the decision. With the reference's samples off, the shadowed floor loses its light.
TEST_CASE("Light-only emitters' caustics converge to the reference's total") {
    runGpuTest([](GpuContext& gpu) {
        renderer::RealtimeSettings settings = unbiasedIndirect(renderer::IndirectResolution::Full);
        settings.primarySurfaceReplacement = true;
        settings.primaryTextureFiltering = false;
        settings.denoise = false;
        settings.resolve = false;
        settings.glassReflectionLimit = 0.0F;
        settings.glassInnerReflections = true;
        settings.causticMnee = true;
        settings.causticLightOnly = true;
        const scene::Package package = loadCooked("glass_room_light_only");
        const renderer::Camera camera{.viewToWorld = lookAt({1.6F, 1.4F, 2.4F}, {1.0F, 0.0F, 1.6F}, {0.0F, 1.0F, 0.0F}),
                                      .verticalFov = 60.0F * std::numbers::pi_v<float> / 180.0F};
        const auto reference = [&](bool caustics) {
            BlockMeans means;
            ReferenceRunner runner(gpu, package, kExtent);
            for (uint32_t run = 0; run < kRuns; ++run) {
                const Means layers =
                    runner.render(camera, {.maxBounces = kReferenceBounces, .seed = run, .causticLightOnly = caustics},
                                  kFramesPerRun);
                addBlockMeans(means, sum(layers.emission, sum(layers.direct, layers.indirect)));
            }
            CHECK(runner.finiteReports().empty());
            return means;
        };
        const BlockMeans withCaustics = reference(true);
        BlockMeans ours;
        {
            RestirRunner runner(gpu, package, kExtent);
            for (uint32_t run = 0; run < kRuns; ++run) {
                renderer::RealtimeSettings seeded = settings;
                seeded.seed = run;
                std::mt19937 random(run);
                LightImages last;
                runner.render(camera, seeded, kFramesPerRun, random, last);
                REQUIRE(!last.litMean.empty());
                addBlockMeans(ours, last.litMean);
            }
            CHECK(runner.finiteReports().empty());
        }
        const BlockComparison comparison = compareBlocks(ours, withCaustics, true);
        const BlockComparison without = compareBlocks(reference(false), withCaustics, false);
        // What the rule leaves out (a measurement): the same room with an ordinary panel, whose caustics the
        // reference's paths find at every vertex and from every solution.
        BlockMeans hittable;
        {
            const scene::Package twin = loadCooked("glass_room");
            ReferenceRunner runner(gpu, twin, kExtent);
            for (uint32_t run = 0; run < kRuns; ++run) {
                const Means layers =
                    runner.render(camera, {.maxBounces = kReferenceBounces, .seed = run}, kFramesPerRun);
                addBlockMeans(hittable, sum(layers.emission, sum(layers.direct, layers.indirect)));
            }
        }
        const BlockComparison ruleCost = compareBlocks(withCaustics, hittable, false);
        MESSAGE(std::format("glass_room_light_only, light-only caustics, by the total: {}; the reference without them: "
                            "{}; the reference against an ordinary panel's: {}; {} x {} frames a side",
                            comparison.summary, without.summary, ruleCost.summary, kRuns, kFramesPerRun));
        CHECK(without.worst > 10.0); // the separation: the shadowed floor's light is theirs alone
    });
}

// The bound on the slot scene's image mean, in standard errors (decision 0068).
constexpr double kSlotMeanStandardErrors = 4.0;

TEST_CASE("The indirect path converges to the reference's indirect light") {
    runGpuTest([](GpuContext& gpu) {
        std::vector<Configuration> configurations =
            indirectScenes(unbiasedIndirect(renderer::IndirectResolution::Full), ", indirect");
        // The slot scene in pieces, where wall vertices see the panel through the slot: light most samples miss. Its
        // image mean is held as well, since its blocks are too noisy to say much. (An emission MIS weight with 4 times
        // the light's density takes the mean down 17%, 3.6 standard errors; mirror_corridor above catches that at 70.)
        configurations.push_back({.scene = "light_through_slot",
                                  .name = "light_through_slot in 0.5 m pieces, indirect",
                                  .settings = unbiasedIndirect(renderer::IndirectResolution::Full),
                                  .emitterPieceSize = 0.5F});
        // Glass seen by the camera (M10 step 2, stage 3 part 2) with interpolated normals; glass_spheres' flat
        // facets are in the scene set.
        configurations.push_back({.scene = "glass_spheres_smooth_shaded",
                                  .name = "glass_spheres_smooth_shaded, indirect",
                                  .settings = unbiasedIndirect(renderer::IndirectResolution::Full)});
        for (const Configuration& configuration : configurations) {
            const BlockComparison comparison = compareIndirect(gpu, configuration, Layers::Indirect);
            if (configuration.scene == "light_through_slot") {
                CHECK(std::abs(comparison.meanStandardErrors) < kSlotMeanStandardErrors);
            }
        }
    });
}

// Glass at path vertices (M10 step 2, stage 3 part 1): the floor in front of glass_spheres' smooth and rough spheres,
// whose light arrives reflected and refracted by them (the path's first bounce hits glass), against the reference.
// The camera looks down at the floor and never sees a sphere: the camera's own hit on glass is part 2's. And the same
// view of colored_glass (M10 step 7): the glass vertices' crossing tints and the absorption along the segments inside.
TEST_CASE("The indirect path through glass converges to the reference's indirect light") {
    runGpuTest([](GpuContext& gpu) {
        const float3 eye{0.278F, 0.2F, 0.0F};
        const float3 target{0.278F, 0.0F, 0.04F};
        const renderer::Camera camera{.viewToWorld = lookAt(eye, target, {0.0F, 1.0F, 0.0F}),
                                      .verticalFov = 60.0F * std::numbers::pi_v<float> / 180.0F};
        for (const char* scene : {"glass_spheres", "colored_glass"}) {
            CAPTURE(scene);
            compareIndirect(gpu,
                            {.scene = scene,
                             .name = std::string(scene) + "'s floor, indirect",
                             .settings = unbiasedIndirect(renderer::IndirectResolution::Full),
                             .camera = camera},
                            Layers::Indirect);
        }
    });
}

// Thin glass (M10 step 3, stage 3): thin_glass's room lit through a tinted pane, seen through a clear one at a slant,
// against the reference, direct and indirect together: ReSTIR DI's samples dimmed by the panes' transmittance, the
// paths' pane crossings and reflections, and ReSTIR GI's reconnections through the panes. Light layers are compared
// without replacement (layerComparable), so the camera's hit on the slanted pane is the pane itself: its light is all
// the indirect path's, which starts with the slab's choice (passes.Indirect's beginPaneThread). Replacement through the
// pane is the lit view's test above. Measured 2026-12-06: worst block 3.14 se, image mean -0.20% (-0.5 se). With the
// pane shaded as its material at the camera's hit (before beginPaneThread), the room behind it read 45% dark: worst
// block 53.6 se, image mean -7.2% (-21.8 se).
TEST_CASE("Light through thin glass panes converges to the reference's") {
    runGpuTest([](GpuContext& gpu) {
        compareIndirect(gpu,
                        {.scene = "thin_glass",
                         .name = "thin_glass, direct and indirect",
                         .settings = unbiasedIndirect(renderer::IndirectResolution::Full)},
                        Layers::DirectAndIndirect);
    });
}

// At half resolution, rotating through each 2 x 2 block (decision 0047): over a multiple of four frames every pixel
// of a block is traced equally often, and the block's pixels all show the traced value, so the mean over a block of
// whole 2 x 2 blocks is the mean of every pixel's own estimate. Without ReSTIR GI's reuse between blocks, which the
// next test covers, so each block's sample is the path's own.
TEST_CASE("The indirect path at half resolution converges to the reference's indirect light block by block") {
    static_assert(kFramesPerRun % 4 == 0 && kBlock % 2 == 0);
    runGpuTest([](GpuContext& gpu) {
        renderer::RealtimeSettings settings = unbiasedIndirect(renderer::IndirectResolution::HalfRotating);
        settings.restirGiHalfResolutionReuse = false;
        for (const Configuration& configuration :
             {Configuration{.scene = "cornell_box", .name = "cornell_box, half resolution", .settings = settings},
              Configuration{
                  .scene = "mirror_corridor", .name = "mirror_corridor, half resolution", .settings = settings}}) {
            compareIndirect(gpu, configuration, Layers::Indirect);
        }
    });
}

// ReSTIR GI's sample and shading (the design notes, step 2): without reuse, each traced pixel's GI
// reservoir is the indirect path's own sample (the bounce hit, the light the path brought back through it, and 1 / p
// in area measure on the hit), so shading it reproduces the path's light up to rounding, at either resolution. Same
// seeds and the radiance cache off (its slots are claimed by atomics, in an order timing decides); near-mirrors keep
// the path's light by design. Not bit for bit: the light is stored as halves (about 0.05%), and the shading recomputes
// the direction from the surface's point to the stored hit where the path used the sampled direction from the offset
// ray origin, which moves rough metal's value or tips a very close hit below the horizon (measured: image means within
// 0.06%, single pixels up to 100%). Hence the image mean within 0.2%, and at most 1% of the pixels off by over 1%.
TEST_CASE("ReSTIR GI's sample without reuse reproduces the indirect path's light") {
    runGpuTest([](GpuContext& gpu) {
        for (const auto resolution : {renderer::IndirectResolution::Full, renderer::IndirectResolution::HalfRotating}) {
            for (const char* scene : {"cornell_box", "tiny_emitter", "mirror_corridor"}) {
                CAPTURE(scene);
                CAPTURE(static_cast<int>(resolution));
                const scene::Package package = loadCooked(scene);
                const renderer::Camera camera = packageCamera(package);
                RestirRunner runner(gpu, package);
                renderer::RealtimeSettings settings = unbiasedIndirect(resolution);
                settings.indirectBounces = 2;
                settings.restirGiTemporalReuse = false;
                settings.restirGiSpatialNeighbors = 0;
                const auto run = [&](bool gi) {
                    settings.restirGi = gi;
                    std::mt19937 random(9);
                    LightImages last;
                    runner.render(camera, settings, 3, random, last, false);
                    return last.indirectMean;
                };
                const std::vector<float4> path = run(false);
                const std::vector<float4> gi = run(true);
                REQUIRE(path.size() == gi.size());
                double worst = 0.0;
                double sumPath = 0.0;
                double sumGi = 0.0;
                double off = 0.0;
                for (size_t i = 0; i < path.size(); ++i) {
                    const double a = luminance(float3{path[i].x, path[i].y, path[i].z});
                    const double b = luminance(float3{gi[i].x, gi[i].y, gi[i].z});
                    sumPath += a;
                    sumGi += b;
                    const double relative = std::abs(a - b) / std::max(a, 1e-4);
                    worst = std::max(worst, relative);
                    off += relative > 1e-2 ? 1.0 : 0.0;
                }
                const double offShare = off / static_cast<double>(path.size());
                MESSAGE(std::format("{}: image mean {:+.4f}%, pixels off by over 1% {:.3f}%, worst {:.2e}", scene,
                                    100.0 * (sumGi / sumPath - 1.0), 100.0 * offShare, worst));
                CHECK(std::abs(sumGi / sumPath - 1.0) < 2e-3);
                CHECK(offShare < 0.01);
            }
        }
    });
}

// ReSTIR GI's temporal reuse (the design notes, step 3): each traced pixel's sample combined with last
// frame's reservoir by the generalized balance heuristic, ray-traced visibility at last frame's surface, a history
// sample traced again from this surface. Unbiased where reconnection is exact: in these scenes every surface a bounce
// ray finds is purely diffuse (specular factor 0) or an emitter, so the indirect light converges to the reference's.
TEST_CASE("ReSTIR GI with temporal reuse converges to the reference's indirect light") {
    runGpuTest([](GpuContext& gpu) {
        renderer::RealtimeSettings settings = unbiasedIndirect(renderer::IndirectResolution::Full);
        settings.restirGi = true;
        settings.restirGiSpatialNeighbors = 0;
        const std::vector<Configuration> all = giScenes(settings, ", ReSTIR GI temporal");
        for (const Configuration& configuration : all) {
            if (configuration.scene == "cornell_box" || configuration.scene == "many_lights" ||
                configuration.scene == "light_groups" || configuration.scene == "thin_wall" ||
                configuration.scene == "lit_crease" || configuration.scene == "glass_spheres") {
                compareIndirect(gpu, configuration, Layers::Indirect);
            }
        }
    });
}

// ReSTIR GI's spatial reuse (the design notes, step 4): its default neighbors after temporal reuse, and
// alone, in the scenes above plus the rough and glossy metal scenes, whose glossy sample points mustn't move between
// receivers (decision 0070). Each image's mean is held within kGiMeanStandardErrors as well (decision 0071): without
// the visibility ray from this surface to a neighbor's sample every block stayed within the block test while the means
// rose by 4.6 to 6.1 standard errors (unbroken: at most 2.2). Breakages caught by the block test: without the ray from
// the neighbor's surface, 14 standard errors (cornell_box -7.5%); normalization 1 instead of 1 + k, past 30; glossy
// sample points moved, mirror_corridor 8.9; the reconnection distance tested at the new receiver only (decision 0101),
// lit_crease 7.2, its mean +2.4% (+9.4 standard errors).
constexpr double kGiMeanStandardErrors = 4.0;

TEST_CASE("ReSTIR GI with spatial reuse converges to the reference's indirect light") {
    runGpuTest([](GpuContext& gpu) {
        renderer::RealtimeSettings settings = unbiasedIndirect(renderer::IndirectResolution::Full);
        settings.restirGi = true;
        renderer::RealtimeSettings alone = settings;
        alone.restirGiTemporalReuse = false;
        for (const auto& [base, suffix] :
             {std::pair{settings, ", ReSTIR GI temporal and spatial"}, std::pair{alone, ", ReSTIR GI spatial alone"}}) {
            for (const Configuration& configuration : giScenes(base, suffix)) {
                if (configuration.scene == "cornell_box" || configuration.scene == "many_lights" ||
                    configuration.scene == "light_groups" || configuration.scene == "thin_wall" ||
                    configuration.scene == "tiny_emitter" || configuration.scene == "mirror_corridor" ||
                    configuration.scene == "lit_crease" || configuration.scene == "glass_spheres") {
                    const BlockComparison comparison = compareIndirect(gpu, configuration, Layers::Indirect);
                    CHECK(std::abs(comparison.meanStandardErrors) <= kGiMeanStandardErrors);
                }
            }
        }
    });
}

// ReSTIR GI's reuse at half resolution (the design notes, step 2): temporal and spatial reuse
// between 2 x 2 blocks, each block's reservoir received by its traced pixel, which rotates through the block (decision
// 0047). Only which surface receives a sample changes, so the same scenes converge within the same bound as at full
// resolution, compared by blocks of whole 2 x 2 blocks as the half-resolution path's own test.
TEST_CASE("ReSTIR GI's reuse at half resolution converges to the reference's indirect light") {
    static_assert(kFramesPerRun % 4 == 0 && kBlock % 2 == 0);
    runGpuTest([](GpuContext& gpu) {
        renderer::RealtimeSettings settings = unbiasedIndirect(renderer::IndirectResolution::HalfRotating);
        settings.restirGi = true;
        settings.restirGiHalfResolutionReuse = true;
        for (const Configuration& configuration : giScenes(settings, ", ReSTIR GI at half resolution")) {
            if (configuration.scene == "cornell_box" || configuration.scene == "many_lights" ||
                configuration.scene == "light_groups" || configuration.scene == "thin_wall" ||
                configuration.scene == "tiny_emitter" || configuration.scene == "mirror_corridor" ||
                configuration.scene == "lit_crease") {
                const BlockComparison comparison = compareIndirect(gpu, configuration, Layers::Indirect);
                CHECK(std::abs(comparison.meanStandardErrors) <= kGiMeanStandardErrors);
            }
        }
    });
}

// ReSTIR GI at the Backrooms' thin wall (decision 0101; run by gpu_backrooms once cook_backrooms has written the
// package): the recorded camera at the base of the thin wall's lit end, at 1440p, the jitter off (each pixel's point
// the same every frame) and the radiance cache off (no other source of light at the crease). The frame's demodulated GI
// diffuse light in a window around the base, frame by frame: a pixel that stays above 100 times the window's median for
// 10 frames in a row has run away. Without the reconnection distance a pixel in the crease, a fraction of a millimeter
// from the floor point its bounce finds every frame, sees that point far more strongly than its neighbors do, and
// pairwise MIS between their copies of it grows its weight frame after frame (measured over frames 20 to 39: runs of
// 20 frames, thousands of pixels above, the brightest at half's largest value); with it, the longest run was 1 frame.
// Synthetic creases at 0.2 mm a pixel didn't reproduce it, in six variants.
TEST_CASE("Backrooms: ReSTIR GI doesn't run away at the thin wall's base" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        static constexpr float kRadiansPerDegree = std::numbers::pi_v<float> / 180.0F;
        static constexpr VkExtent2D kFull{.width = 2560, .height = 1440};
        static constexpr uint32_t kX0 = 600;
        static constexpr uint32_t kY0 = 850;
        static constexpr uint32_t kWidth = 1000;
        static constexpr uint32_t kHeight = 250;
        static constexpr uint32_t kFrames = 40;
        static constexpr uint32_t kCounted = 20; // the frames before build history, unread
        static constexpr uint32_t kRunaway = 10;
        const scene::Package package = loadCooked("backrooms");
        renderer::Camera camera = packageCamera(package);
        // The app's --camera "-11.17,1.55,23.76,-55.0,-11.8" (yaw about +y, then pitch).
        camera.viewToWorld = mulAffine(makeTranslation({-11.17F, 1.55F, 23.76F}),
                                       mulAffine(makeRotation({0.0F, 1.0F, 0.0F}, -55.0F * kRadiansPerDegree),
                                                 makeRotation({1.0F, 0.0F, 0.0F}, -11.8F * kRadiansPerDegree)));
        const auto longestRun = [&](float distance) {
            RestirRunner runner(gpu, package, kFull);
            renderer::RealtimeSettings settings{};
            settings.jitter = false;
            settings.radianceCache = false;
            settings.restirGiReconnectionDistance = distance;
            std::mt19937 random(0);
            std::vector<uint32_t> run(size_t{kWidth} * kHeight, 0);
            std::vector<float> values(run.size());
            uint32_t longest = 0;
            for (uint32_t frame = 0; frame < kFrames; ++frame) {
                runner.readImages(frame >= kCounted);
                LightImages last;
                runner.render(camera, settings, 1, random, last, false, frame > 0);
                if (frame < kCounted) {
                    continue;
                }
                for (uint32_t y = 0; y < kHeight; ++y) {
                    for (uint32_t x = 0; x < kWidth; ++x) {
                        const float4& pixel = last.indirectDiffuse[(size_t{kY0 + y} * kFull.width) + kX0 + x];
                        values[(size_t{y} * kWidth) + x] = luminance(float3{pixel.x, pixel.y, pixel.z});
                    }
                }
                std::vector<float> sorted = values;
                std::ranges::nth_element(sorted, sorted.begin() + static_cast<std::ptrdiff_t>(sorted.size() / 2));
                const float median = sorted[sorted.size() / 2];
                for (size_t i = 0; i < values.size(); ++i) {
                    run[i] = values[i] > 100.0F * median ? run[i] + 1 : 0;
                    longest = std::max(longest, run[i]);
                }
            }
            CHECK(runner.finiteReports().empty());
            return longest;
        };
        const uint32_t without = longestRun(0.0F);
        const uint32_t with = longestRun(renderer::RealtimeSettings{}.restirGiReconnectionDistance);
        MESSAGE(
            std::format("longest run above 100 x the median: {} frames without the reconnection distance, {} with it",
                        without, with));
        CHECK(without >= kRunaway); // the view still reproduces the runaway
        CHECK(with < kRunaway);
    });
}

// ReSTIR GI on the gymnasium's wood floor in motion (decision 0160; run by gpu_wood_floor once cook_backrooms has
// written the package): the recorded camera at a corner at 1600x900, rocking 4 cm side to side every 8 frames, so the
// last frame is back at the start pose. The floor is glossy (GGX α about 0.12); moving GI samples between its receivers
// kept one point of the wall beside it for many frames and between neighbors, sparkles along the walls that the
// denoiser could not average. Seeds differ only by noise: the strips along the two walls' base, against the open floor.
TEST_CASE("wood floor: ReSTIR GI leaves no sparkles along the gymnasium's walls in motion" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        static constexpr float kRadiansPerDegree = std::numbers::pi_v<float> / 180.0F;
        static constexpr VkExtent2D kSize{.width = 1600, .height = 900};
        static constexpr uint32_t kSeeds = 4;
        static constexpr uint32_t kWarmFrames = 20;
        static constexpr uint32_t kMovingFrames = 64; // 8 cycles
        struct Region {
            uint32_t x0, y0, x1, y1;
        };
        // Floor only, 5 to 50 pixels below the base of the left and right walls, and the open floor nearer the camera
        // (from the geometric-normal view at the start pose).
        static constexpr std::array kStrips{Region{.x0 = 640, .y0 = 500, .x1 = 840, .y1 = 520},
                                            Region{.x0 = 1000, .y0 = 545, .x1 = 1200, .y1 = 565}};
        static constexpr Region kOpen{.x0 = 700, .y0 = 750, .x1 = 900, .y1 = 850};
        const scene::Package package = loadCooked("backrooms_no_glass");
        const renderer::Camera camera = packageCamera(package);
        // The app's --camera "-8.70,1.24,41.11,-127.8,-11.0" (yaw about +y, then pitch).
        const float3x4 rotation = mulAffine(makeRotation({0.0F, 1.0F, 0.0F}, -127.8F * kRadiansPerDegree),
                                            makeRotation({1.0F, 0.0F, 0.0F}, -11.0F * kRadiansPerDegree));
        const float3 start{-8.70F, 1.24F, 41.11F};
        const auto cameraAt = [&](uint32_t frame) {
            // A triangle wave along world x: 0, 1, 2, 3, 4, 3, 2, 1 cm.
            const uint32_t phase = frame % 8;
            const float offset = 0.01F * static_cast<float>(phase <= 4 ? phase : 8 - phase);
            renderer::Camera moved = camera;
            moved.viewToWorld = mulAffine(makeTranslation(start + float3{offset, 0.0F, 0.0F}), rotation);
            return moved;
        };
        struct Scores {
            double strip = 0.0; // seed-to-seed noise: half the mean squared luminance difference
            double open = 0.0;
            double stripMean = 0.0;
        };
        const auto measure = [&](bool roughReceivers) {
            std::array<std::vector<float>, kSeeds> frames;
            for (uint32_t seed = 0; seed < kSeeds; ++seed) {
                RestirRunner runner(gpu, package, kSize);
                renderer::RealtimeSettings settings{};
                settings.seed = seed;
                settings.restirGiRoughReceivers = roughReceivers;
                // The bounds were measured without decision 0227's motion cap, which since takes most of the sparkles
                // away by itself (2026-12-16: strip noise without the rough-receiver test 4.2e-6 against 1.34e-5).
                settings.restirGiMotionHistoryLimit = 0;
                std::mt19937 random(seed);
                LightImages last;
                runner.readImages(false);
                runner.render(cameraAt(0), settings, kWarmFrames, random, last);
                for (uint32_t frame = 1; frame <= kMovingFrames; ++frame) {
                    runner.readImages(frame == kMovingFrames);
                    runner.render(cameraAt(frame), settings, 1, random, last, true, true);
                }
                CHECK(runner.finiteReports().empty());
                frames[seed].resize(last.litMean.size());
                for (size_t i = 0; i < last.litMean.size(); ++i) {
                    frames[seed][i] = luminance(float3{last.litMean[i].x, last.litMean[i].y, last.litMean[i].z});
                }
            }
            const auto noise = [&](const Region& region, double& mean) {
                double squared = 0.0;
                double sum = 0.0;
                double count = 0.0;
                for (uint32_t y = region.y0; y < region.y1; ++y) {
                    for (uint32_t x = region.x0; x < region.x1; ++x) {
                        const size_t i = (size_t{y} * kSize.width) + x;
                        for (uint32_t pair = 0; pair < kSeeds; pair += 2) {
                            const double difference = frames[pair][i] - frames[pair + 1][i];
                            squared += 0.5 * difference * difference;
                            sum += frames[pair][i] + frames[pair + 1][i];
                            count += 1.0;
                        }
                    }
                }
                mean = sum / (2.0 * count);
                return squared / count;
            };
            Scores scores;
            double unused = 0.0;
            for (const Region& strip : kStrips) {
                double mean = 0.0;
                scores.strip += noise(strip, mean) / kStrips.size();
                scores.stripMean += mean / kStrips.size();
            }
            scores.open = noise(kOpen, unused);
            return scores;
        };
        const Scores before = measure(false);
        const Scores after = measure(true);
        MESSAGE(std::format("noise along the walls {:.3g} without the rough-receiver test, {:.3g} with it (open floor "
                            "{:.3g} and {:.3g}); the strips' mean {:+.2f}%",
                            before.strip, after.strip, before.open, after.open,
                            100.0 * (after.stripMean / before.stripMean - 1.0)));
        CHECK(before.strip > 3.0 * before.open); // the view still reproduces the sparkles
        CHECK(after.strip < 0.4 * before.strip);
        CHECK(std::abs(after.stripMean / before.stripMean - 1.0) < 0.04);
    });
}

// The wood floor's reflection of a far wall in motion (decisions 0164 and 0165; run by gpu_wood_floor once
// cook_backrooms has written the package): the recorded camera along the gymnasium's perimeter, 15 m from the far wall,
// at 1600x900, rocking along its right axis 6 cm a frame for one 32-frame cycle back to the start pose. The floor's
// first rows below the wall's base reflect the wall 30 to 100 cm away. Their specular history held a few frames in
// motion (shortened by the virtual read's trust every frame, under the roughness cap), and at decision 0122's narrow
// fraction the lobe weight refused every tap there, so the reflection's rare bright samples stayed lone dots. Seeds
// differ only by noise: the band below the wall's base against the open floor, with both switches off, each alone, and
// both on.
TEST_CASE("wood floor: the walls' contact reflection calms in motion" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        static constexpr float kRadiansPerDegree = std::numbers::pi_v<float> / 180.0F;
        static constexpr VkExtent2D kSize{.width = 1600, .height = 900};
        static constexpr uint32_t kSeeds = 8;
        static constexpr uint32_t kWarmFrames = 20;
        static constexpr uint32_t kMovingFrames = 32;
        static constexpr float kStep = 0.06F;
        struct Region {
            uint32_t x0, y0, x1, y1;
        };
        // Floor only: the 8 rows below the far wall's base (rows 554 to 560 across, from the start pose's frame), and
        // the open floor nearer the camera.
        static constexpr Region kJunction{.x0 = 100, .y0 = 560, .x1 = 1500, .y1 = 568};
        static constexpr Region kOpen{.x0 = 500, .y0 = 750, .x1 = 1100, .y1 = 850};
        const scene::Package package = loadCooked("backrooms_no_glass");
        const renderer::Camera camera = packageCamera(package);
        // The app's --camera "-12.7722,1.7858,30.5478,901.527,-1.859" (yaw about +y, then pitch).
        const float3x4 rotation = mulAffine(makeRotation({0.0F, 1.0F, 0.0F}, 901.527F * kRadiansPerDegree),
                                            makeRotation({1.0F, 0.0F, 0.0F}, -1.859F * kRadiansPerDegree));
        const float3 start{-12.7722F, 1.7858F, 30.5478F};
        const auto cameraAt = [&](uint32_t frame) {
            // A triangle wave along the camera's right axis: out 16 steps and back.
            const uint32_t phase = frame % kMovingFrames;
            const float offset = kStep * static_cast<float>(phase <= kMovingFrames / 2 ? phase : kMovingFrames - phase);
            renderer::Camera moved = camera;
            moved.viewToWorld =
                mulAffine(makeTranslation(start), mulAffine(rotation, makeTranslation({offset, 0.0F, 0.0F})));
            return moved;
        };
        struct Scores {
            double junction = 0.0; // seed-to-seed noise: half the mean squared luminance difference
            double open = 0.0;
            double junctionMean = 0.0;
        };
        const auto measure = [&](bool lobeHistory, bool confidenceCaps) {
            std::array<std::vector<float>, kSeeds> frames;
            for (uint32_t seed = 0; seed < kSeeds; ++seed) {
                RestirRunner runner(gpu, package, kSize);
                renderer::RealtimeSettings settings{};
                settings.seed = seed;
                settings.denoiseSpecularLobeHistory = lobeHistory;
                settings.specularConfidenceCaps = confidenceCaps;
                // The bounds were measured under decision 0148's checkerboard, whose half-resolution indirect light
                // in motion made most of this band's noise; without it (decision 0228, the default) the band reads
                // 1.1e-4 with neither switch and the two cut 12%.
                settings.checkerboard = renderer::Checkerboard::Moving;
                // As are the normal maps filtered at grazing views: unfiltered there (decision 0244, the default) the
                // two take 2.1% of the band's light instead of 0.9%, toward the reference's (+6.6% before, +4.4%
                // after).
                settings.normalMapGrazingMip0 = false;
                std::mt19937 random(seed);
                LightImages last;
                runner.readImages(false);
                runner.render(cameraAt(0), settings, kWarmFrames, random, last);
                for (uint32_t frame = 1; frame <= kMovingFrames; ++frame) {
                    runner.readImages(frame == kMovingFrames);
                    runner.render(cameraAt(frame), settings, 1, random, last, true, true);
                }
                CHECK(runner.finiteReports().empty());
                frames[seed].resize(last.litMean.size());
                for (size_t i = 0; i < last.litMean.size(); ++i) {
                    frames[seed][i] = luminance(float3{last.litMean[i].x, last.litMean[i].y, last.litMean[i].z});
                }
            }
            const auto noise = [&](const Region& region, double& mean) {
                double squared = 0.0;
                double sum = 0.0;
                double count = 0.0;
                for (uint32_t y = region.y0; y < region.y1; ++y) {
                    for (uint32_t x = region.x0; x < region.x1; ++x) {
                        const size_t i = (size_t{y} * kSize.width) + x;
                        for (uint32_t pair = 0; pair < kSeeds; pair += 2) {
                            const double difference = frames[pair][i] - frames[pair + 1][i];
                            squared += 0.5 * difference * difference;
                            sum += frames[pair][i] + frames[pair + 1][i];
                            count += 1.0;
                        }
                    }
                }
                mean = sum / (2.0 * count);
                return squared / count;
            };
            Scores scores;
            double unused = 0.0;
            scores.junction = noise(kJunction, scores.junctionMean);
            scores.open = noise(kOpen, unused);
            return scores;
        };
        const Scores before = measure(false, false);
        const Scores lobe = measure(true, false);
        const Scores caps = measure(false, true);
        const Scores after = measure(true, true);
        MESSAGE(std::format("noise below the wall's base {:.3g} with neither, {:.3g} with the lobe widened by history "
                            "(0164) alone, {:.3g} with the confidence caps (0165) alone, {:.3g} with both (open floor "
                            "{:.3g} and {:.3g}); the band's mean {:+.2f}%",
                            before.junction, lobe.junction, caps.junction, after.junction, before.open, after.open,
                            100.0 * (after.junctionMean / before.junctionMean - 1.0)));
        CHECK(before.junction > 2.0 * before.open); // the view still reproduces the dots
        CHECK(lobe.junction < 0.8 * before.junction);
        CHECK(caps.junction < 0.8 * before.junction);
        CHECK(after.junction < 0.65 * before.junction);
        CHECK(after.open < 1.1 * before.open);
        CHECK(std::abs(after.junctionMean / before.junctionMean - 1.0) < 0.02);
    });
}

// The wood floor near the camera in motion (decision 0166; run by gpu_wood_floor once cook_backrooms has written the
// package): the gymnasium landmark at 1600x900, rocking along the camera's right axis 6 cm a frame, 32 frames out and
// back. The floor's normal map turns neighboring texels' normals by about the lobe's width, so virtual motion's normal
// test failed most taps and the specular history restarted every few frames: lone bright and dark pixels that change
// from frame to frame. With the clip those taps count and their history is clipped to the frame's neighborhood. The
// same pose a cycle apart differs only by what changes in time: the share of the near floor's pixels that change by
// more than a quarter of their value, two seeds, the clip off against on.
TEST_CASE("wood floor: the near floor's bumpy reflections keep their history in motion" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        static constexpr float kRadiansPerDegree = std::numbers::pi_v<float> / 180.0F;
        static constexpr VkExtent2D kSize{.width = 1600, .height = 900};
        static constexpr uint32_t kSeeds = 2;
        static constexpr uint32_t kWarmFrames = 20;
        static constexpr uint32_t kCycle = 32;
        static constexpr float kStep = 0.06F;
        static constexpr double kChange = 0.25;
        // Floor only, below row 760 (the start pose's frame), clear of the frame's edges.
        static constexpr uint32_t kX0 = 300;
        static constexpr uint32_t kX1 = 1300;
        static constexpr uint32_t kY0 = 760;
        static constexpr uint32_t kY1 = 880;
        const scene::Package package = loadCooked("backrooms_no_glass");
        const renderer::Camera camera = packageCamera(package);
        // The app's --camera "-20.23,1.41,32.29,239.8,-1.0" (yaw about +y, then pitch).
        const float3x4 rotation = mulAffine(makeRotation({0.0F, 1.0F, 0.0F}, 239.8F * kRadiansPerDegree),
                                            makeRotation({1.0F, 0.0F, 0.0F}, -1.0F * kRadiansPerDegree));
        const float3 start{-20.23F, 1.41F, 32.29F};
        const auto cameraAt = [&](uint32_t frame) {
            const uint32_t phase = frame % kCycle;
            const float offset = kStep * static_cast<float>(phase <= kCycle / 2 ? phase : kCycle - phase);
            renderer::Camera moved = camera;
            moved.viewToWorld =
                mulAffine(makeTranslation(start), mulAffine(rotation, makeTranslation({offset, 0.0F, 0.0F})));
            return moved;
        };
        const auto floorLuminance = [&](const LightImages& images) {
            std::vector<double> values;
            values.reserve(size_t{kX1 - kX0} * (kY1 - kY0));
            for (uint32_t y = kY0; y < kY1; ++y) {
                for (uint32_t x = kX0; x < kX1; ++x) {
                    const float4& pixel = images.litMean[(size_t{y} * kSize.width) + x];
                    values.push_back(luminance(float3{pixel.x, pixel.y, pixel.z}));
                }
            }
            return values;
        };
        // The share of pixels changing by more than kChange of their mean between frames kCycle and 2 kCycle (the
        // start pose both times), and the floor's mean.
        const auto measure = [&](bool clip) {
            double changed = 0.0;
            double sum = 0.0;
            double count = 0.0;
            for (uint32_t seed = 0; seed < kSeeds; ++seed) {
                RestirRunner runner(gpu, package, kSize);
                renderer::RealtimeSettings settings{};
                settings.seed = seed;
                settings.specularHistoryClip = clip;
                std::mt19937 random(seed);
                LightImages last;
                runner.readImages(false);
                runner.render(cameraAt(0), settings, kWarmFrames, random, last);
                std::vector<double> first;
                for (uint32_t frame = 1; frame <= 2 * kCycle; ++frame) {
                    runner.readImages(frame % kCycle == 0);
                    runner.render(cameraAt(frame), settings, 1, random, last, true, true);
                    if (frame == kCycle) {
                        first = floorLuminance(last);
                    }
                }
                CHECK(runner.finiteReports().empty());
                const std::vector<double> second = floorLuminance(last);
                for (size_t i = 0; i < first.size(); ++i) {
                    const double mean = 0.5 * (first[i] + second[i]);
                    changed += std::abs(first[i] - second[i]) > kChange * mean ? 1.0 : 0.0;
                    sum += mean;
                    count += 1.0;
                }
            }
            return std::pair{changed / count, sum / count};
        };
        const auto [before, beforeMean] = measure(false);
        const auto [after, afterMean] = measure(true);
        MESSAGE(
            std::format("near floor pixels changing by over {:.0f}% a cycle apart: {:.3f}% without the clip, {:.3f}% "
                        "with it; its mean {:+.2f}%",
                        100.0 * kChange, 100.0 * before, 100.0 * after, 100.0 * (afterMean / beforeMean - 1.0)));
        CHECK(after < 0.6 * before);
        CHECK(std::abs(afterMean / beforeMean - 1.0) < 0.02);
    });
}

// The cache's coarser cell on a moving camera (decision 0105; run by gpu_backrooms once cook_backrooms has written the
// package): the last stretch of the recorded path through the Backrooms, 20 cm a frame after a warm-up at its first
// pose, at 1600x900. Seeds differ only by noise, so a pixel well above the seeds' median, on an image blurred past its
// grain, is a cell read too soon: the visible blobs. Then the camera holds for a few frames, the coarse cell still in
// use, and the plenum seen through a missing tile has to stay dark: a coarse cell along the walls reads the lit room
// behind the ceiling otherwise.
TEST_CASE("Backrooms: the cache's coarse cell calms a moving camera's blobs and keeps the plenum dark" *
          doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        static constexpr float kRadiansPerDegree = std::numbers::pi_v<float> / 180.0F;
        static constexpr VkExtent2D kSize{.width = 1600, .height = 900};
        static constexpr uint32_t kSeeds = 8;
        static constexpr uint32_t kWarmFrames = 30;
        static constexpr uint32_t kMovingFrames = 60;
        static constexpr uint32_t kHeldFrames = 8; // within the coarse cell's fade (VCPT_CACHE_COARSE_SETTLE_FRAMES)
        static constexpr int kBlurRadius = 8;
        static constexpr uint32_t kCountedFromRow = kSize.height / 3; // above it, the ceiling's real detail
        const scene::Package package = loadCooked("backrooms");
        const renderer::Camera camera = packageCamera(package);
        const float3x4 rotation = mulAffine(makeRotation({0.0F, 1.0F, 0.0F}, 0.8577F * kRadiansPerDegree),
                                            makeRotation({1.0F, 0.0F, 0.0F}, -3.4838F * kRadiansPerDegree));
        const float3 start{-6.2213F, 1.2483F, 22.9347F};
        const float3 end{-3.6035F, 0.5421F, 11.2940F};
        const auto cameraAt = [&](float t) {
            renderer::Camera moved = camera;
            moved.viewToWorld = mulAffine(makeTranslation(start + (end - start) * t), rotation);
            return moved;
        };
        const auto regionMean = [&](const std::vector<float4>& image, uint32_t x0, uint32_t y0, uint32_t x1,
                                    uint32_t y1) {
            double sum = 0.0;
            for (uint32_t y = y0; y < y1; ++y) {
                for (uint32_t x = x0; x < x1; ++x) {
                    const float4& pixel = image[(size_t{y} * kSize.width) + x];
                    sum += luminance(float3{pixel.x, pixel.y, pixel.z});
                }
            }
            return sum / (static_cast<double>(x1 - x0) * static_cast<double>(y1 - y0));
        };
        // A separable box blur of the frame's luminance (a sum: only ratios of it are read).
        const auto blurred = [&](const std::vector<float4>& image) {
            const auto width = static_cast<int>(kSize.width);
            const auto height = static_cast<int>(kSize.height);
            const auto index = [&](int x, int y) {
                return (static_cast<size_t>(y) * kSize.width) + static_cast<size_t>(x);
            };
            std::vector<float> rows(image.size());
            std::vector<float> result(image.size());
            for (int y = 0; y < height; ++y) {
                for (int x = 0; x < width; ++x) {
                    for (int i = std::max(x - kBlurRadius, 0); i <= std::min(x + kBlurRadius, width - 1); ++i) {
                        const float4& pixel = image[index(i, y)];
                        rows[index(x, y)] += luminance(float3{pixel.x, pixel.y, pixel.z});
                    }
                }
            }
            for (int y = 0; y < height; ++y) {
                for (int x = 0; x < width; ++x) {
                    for (int i = std::max(y - kBlurRadius, 0); i <= std::min(y + kBlurRadius, height - 1); ++i) {
                        result[index(x, y)] += rows[index(x, i)];
                    }
                }
            }
            return result;
        };
        struct Scores {
            double hotShare = 0.0; // of the frame's lower two thirds, over the seeds
            double plenum = 0.0;   // its mean indirect light as the camera stops
            double tile = 0.0;     // the tiles' beside it
        };
        const auto measure = [&](bool coarse) {
            std::array<std::vector<float>, kSeeds> frames;
            Scores scores;
            for (uint32_t seed = 0; seed < kSeeds; ++seed) {
                RestirRunner runner(gpu, package, kSize);
                renderer::RealtimeSettings settings{};
                settings.jitter = false;
                settings.seed = seed;
                settings.cacheCoarse = coarse;
                // The bound was measured under decision 0148's checkerboard (half-resolution indirect light in
                // motion); without it (decision 0228, the default) the hot share reads 0.00392 without the coarse cell
                // and 0.00337 with it (-14%).
                settings.checkerboard = renderer::Checkerboard::Moving;
                std::mt19937 random(seed);
                LightImages last;
                runner.readImages(false);
                runner.render(cameraAt(0.0F), settings, kWarmFrames, random, last, false);
                for (uint32_t frame = 1; frame <= kMovingFrames; ++frame) {
                    runner.readImages(frame == kMovingFrames);
                    runner.render(cameraAt(static_cast<float>(frame) / static_cast<float>(kMovingFrames)), settings, 1,
                                  random, last, false, true);
                }
                frames[seed] = blurred(last.indirectMean);
                runner.readImages(true);
                runner.render(cameraAt(1.0F), settings, kHeldFrames, random, last, false, true);
                scores.plenum += regionMean(last.indirectMean, 668, 32, 728, 44) / kSeeds;
                scores.tile += regionMean(last.indirectMean, 590, 30, 650, 44) / kSeeds;
                CHECK(runner.finiteReports().empty());
            }
            size_t hot = 0;
            const size_t first = size_t{kCountedFromRow} * kSize.width;
            for (size_t i = first; i < frames[0].size(); ++i) {
                std::array<float, kSeeds> values{};
                for (uint32_t seed = 0; seed < kSeeds; ++seed) {
                    values[seed] = frames[seed][i];
                }
                std::ranges::sort(values);
                const float median = 0.5F * (values[kSeeds / 2 - 1] + values[kSeeds / 2]);
                for (const float value : values) {
                    hot += value > 1.3F * median ? 1U : 0U;
                }
            }
            scores.hotShare = static_cast<double>(hot) / (static_cast<double>(frames[0].size() - first) * kSeeds);
            return scores;
        };
        const Scores without = measure(false);
        const Scores with = measure(true);
        MESSAGE(std::format("hot share {:.5f} without the coarse cell, {:.5f} with it; plenum over tile {:.4f}, {:.4f}",
                            without.hotShare, with.hotShare, without.plenum / without.tile, with.plenum / with.tile));
        // Decision 0123: 0.64 to 0.66 at 8 and 12 seeds since the Backrooms' wallpaper and new ceilings (0.29 before
        // them, and a bound of half); 4 seeds read 0.74, too few.
        CHECK(with.hotShare < 0.8 * without.hotShare);
        CHECK(with.plenum / with.tile < 1.25 * (without.plenum / without.tile));
    });
}

// ReSTIR GI's boiling filter (decision 0073; a bias, off by default): it empties a temporal reservoir only where its
// luminance times W exceeds its 16 x 16 group's mean over nonzero ones by (10 / strength - 9) times. At a strength of
// 1e-4 (a reservoir 99,991 times its group's mean) nothing in the Cornell box qualifies, so the image matches the
// filter off exactly (same seeds, the radiance cache off: its slots are claimed in an order timing decides); at 1,
// every reservoir above its group's mean goes, which must take a large share of the light (measured: -64%).
TEST_CASE("ReSTIR GI's boiling filter empties only reservoirs far above their group's") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("cornell_box");
        const renderer::Camera camera = packageCamera(package);
        RestirRunner runner(gpu, package);
        renderer::RealtimeSettings settings = unbiasedIndirect(renderer::IndirectResolution::Full);
        settings.restirGi = true;
        const auto run = [&](float strength) {
            settings.restirGiBoilingFilter = strength;
            std::mt19937 random(9);
            LightImages last;
            runner.render(camera, settings, 4, random, last, false);
            double sum = 0.0;
            for (const float4& pixel : last.indirectMean) {
                sum += luminance(float3{pixel.x, pixel.y, pixel.z});
            }
            return std::pair{last.indirectMean, sum};
        };
        const auto [off, offSum] = run(0.0F);
        const auto [gentle, gentleSum] = run(1e-4F);
        const auto [full, fullSum] = run(1.0F);
        MESSAGE(std::format("image mean against the filter off: strength 1e-4 {:+.4f}%, strength 1 {:+.2f}%",
                            100.0 * (gentleSum / offSum - 1.0), 100.0 * (fullSum / offSum - 1.0)));
        REQUIRE(off.size() == gentle.size());
        size_t differing = 0;
        for (size_t i = 0; i < off.size(); ++i) {
            differing += off[i].x != gentle[i].x || off[i].y != gentle[i].y || off[i].z != gentle[i].z ? 1 : 0;
        }
        CHECK(differing == 0);
        CHECK(fullSum < 0.8 * offSum);
    });
}

// Half-resolution indirect light with the checkerboard at a size odd both ways: the last block is one pixel, and when
// it was outside the frame's active field both flips left the frame, so it went untraced on every other frame and its
// light was last frame's. With the resources that hold nothing filled with NaN, every block must be written each frame.
TEST_CASE("half-resolution indirect light traces every block at a size odd both ways") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("cornell_box");
        RestirRunner runner(gpu, package, {.width = 81, .height = 61});
        runner.poison(true);
        renderer::RealtimeSettings settings = unbiasedIndirect(renderer::IndirectResolution::HalfRotating);
        settings.checkerboard = renderer::Checkerboard::Always;
        std::mt19937 random(5);
        LightImages last;
        runner.render(packageCamera(package), settings, 6, random, last, false);
        const std::vector<renderer::FiniteReport> reports = runner.finiteReports();
        for (const renderer::FiniteReport& report : reports) {
            INFO(std::format("{} at ({}, {})", report.check, report.x, report.y));
        }
        CHECK(reports.empty());
    });
}

// When the checkerboard halves the indirect light while the camera moves, its resources keep the requested resolution's
// size, so on the frame the resolution switches ReSTIR GI's reservoirs still hold last frame's layout and its history
// must start over (SceneFrame::indirectResolutionChanged), as it did when they were recreated. The first still frame
// after a move traces at full resolution again: its reservoirs (temporal reuse only) hold the fresh sample's count
// alone, where a still frame after it carries history.
TEST_CASE("ReSTIR GI's history starts over when the checkerboard changes the indirect resolution") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("cornell_box");
        renderer::Camera camera = packageCamera(package);
        RestirRunner runner(gpu, package);
        renderer::RealtimeSettings settings = unbiasedIndirect(renderer::IndirectResolution::Full);
        settings.restirGi = true;
        settings.restirGiSpatialNeighbors = 0;
        settings.checkerboard = renderer::Checkerboard::Moving;
        std::mt19937 random(3);
        LightImages last;
        runner.render(camera, settings, 8, random, last, false);
        for (uint32_t i = 0; i < 3; ++i) {
            camera.viewToWorld[0][3] += 0.01F;
            runner.render(camera, settings, 1, random, last, false, true);
        }
        runner.readGi(true);
        const auto largestCount = [&] {
            runner.render(camera, settings, 1, random, last, false, true);
            uint32_t largest = 0;
            for (size_t i = 1; i < last.giReservoirs.size(); i += 2) {
                largest = std::max(largest, last.giReservoirs[i].w & 0xFFFFU);
            }
            return largest;
        };
        const uint32_t stopped = largestCount();
        const uint32_t still = largestCount();
        MESSAGE(std::format("largest reservoir count: {} on the first still frame, {} on the next", stopped, still));
        CHECK(stopped <= 1);
        CHECK(still > 1);
    });
}

// ReSTIR GI's mutations (the design notes, option A): a cache-ended final sample moved to nearby
// points whose light is the cache's there, its weight corrected by p̂(x_0) / p̂(x_k). The cache's light is the
// approximation either way, so with the cache on the indirect light must converge to what it is without mutations,
// through temporal and spatial reuse of the mutated samples, block by block (independent runs a side: the cache's slots
// are claimed in an order timing decides). Wide steps too, as decision 0067's test: at the default steps (up to 0.05
// radians) accepting in area measure instead of solid angle stays within the test, with wide steps it fails (blocks at
// 8.0 and 12.8 standard errors). Breakage caught too: the weight left uncorrected, cornell_box +28% (14 standard
// errors), many_lights +9.9%.
TEST_CASE("ReSTIR GI's mutations leave its light where it converges without them") {
    runGpuTest([](GpuContext& gpu) {
        renderer::RealtimeSettings settings{.indirectResolution = renderer::IndirectResolution::Full};
        settings.restirGi = true;
        for (const char* name : {"cornell_box", "many_lights", "thin_wall"}) {
            CAPTURE(name);
            const scene::Package package = loadCooked(name);
            const renderer::Camera camera = packageCamera(package);
            RestirRunner runner(gpu, package);
            const auto runs = [&](const renderer::RealtimeSettings& base, uint32_t firstSeed) {
                BlockMeans means;
                for (uint32_t run = 0; run < kRuns; ++run) {
                    renderer::RealtimeSettings configured = base;
                    configured.seed = firstSeed + run;
                    std::mt19937 random(firstSeed + run);
                    LightImages last;
                    runner.render(camera, configured, kFramesPerRun, random, last);
                    addBlockMeans(means, last.indirectMean);
                }
                return means;
            };
            const BlockMeans without = runs(settings, 0);
            renderer::RealtimeSettings mutated = settings;
            mutated.restirGiMutations = 2;
            renderer::RealtimeSettings wide = settings;
            wide.restirGiMutations = 4;
            wide.restirMutationAngleMin = 0.05F;
            wide.restirMutationAngleMax = 0.5F;
            for (const auto& [configured, label, firstSeed] :
                 {std::tuple{mutated, "2 GI mutations", 100U}, std::tuple{wide, "4 GI mutations, wide steps", 200U}}) {
                const BlockComparison comparison = compareBlocks(runs(configured, firstSeed), without, true);
                MESSAGE(std::format("{}, {} against none: {}; {} x {} frames a side", name, label, comparison.summary,
                                    kRuns, kFramesPerRun));
                CHECK(std::abs(comparison.meanStandardErrors) <= kGiMeanStandardErrors);
            }
            CHECK(runner.finiteReports().empty());
        }
    });
}

// A measurement, not a check (run it by name, in release; it needs the cooked Sponza): the bias of ReSTIR GI's
// reconnection at rough sample points (the design notes, "Testing"; decision 0070), per threshold
// (RealtimeSettings::restirGiRoughAlpha): temporal and spatial reuse in the unbiased mode (the cache off, the
// reference's depth), so the reconnection is the only approximation, against the reference's indirect light, block by
// block, at mip 0 at the primary hit (decision 0057: its ray cone filtering alone puts lit Sponza's indirect light
// 2.5 to 3% high at this size; measured here, +3.0% for the indirect path alone). A threshold above 1 shares no sample
// point (reuse within each pixel only). The diffuse Cornell box is the
// control; the rough and glossy metal scenes and lit Sponza's courtyard have specular lobes at rough points.
TEST_CASE("ReSTIR GI's rough reconnection (measurement)" * doctest::skip()) {
    static constexpr float kRadiansPerDegree = std::numbers::pi_v<float> / 180.0F;
    runGpuTest([](GpuContext& gpu) {
        const renderer::Camera courtyard{
            .viewToWorld = mulAffine(makeTranslation({-9.0F, 1.5F, 0.4F}),
                                     mulAffine(makeRotation({0.0F, 1.0F, 0.0F}, -90.0F * kRadiansPerDegree),
                                               makeRotation({1.0F, 0.0F, 0.0F}, 8.0F * kRadiansPerDegree))),
            .verticalFov = 60.0F * kRadiansPerDegree};
        const auto addLights = [](scene::GpuScene& scene) {
            requireOk(scene.addPackage(loadCooked("sponza_lights"), {.name = "sponza_lights"}));
        };
        // Lit Sponza's own baseline: the indirect path alone, and GI's temporal or spatial reuse alone, no point
        // shared.
        {
            renderer::RealtimeSettings path = unbiasedIndirect(renderer::IndirectResolution::Full);
            path.primaryTextureFiltering = false;
            renderer::RealtimeSettings temporalOnly = path;
            temporalOnly.restirGi = true;
            temporalOnly.restirGiSpatialNeighbors = 0;
            temporalOnly.restirGiRoughAlpha = 2.0F;
            renderer::RealtimeSettings spatialOnly = temporalOnly;
            spatialOnly.restirGiSpatialNeighbors = 3;
            spatialOnly.restirGiTemporalReuse = false;
            for (const auto& [settings, suffix] : {std::pair{path, ", the indirect path alone"},
                                                   std::pair{temporalOnly, ", GI temporal only, no point shared"},
                                                   std::pair{spatialOnly, ", GI spatial only, no point shared"}}) {
                compareIndirect(gpu,
                                {.scene = "sponza",
                                 .name = std::string("lit Sponza, courtyard") + suffix,
                                 .settings = settings,
                                 .prepare = addLights,
                                 .camera = courtyard},
                                Layers::Indirect, false);
            }
        }
        for (const float alpha : {0.1F, 0.2F, 0.3F, 0.5F, 2.0F}) {
            renderer::RealtimeSettings settings = unbiasedIndirect(renderer::IndirectResolution::Full);
            settings.restirGi = true;
            settings.restirGiRoughAlpha = alpha;
            settings.primaryTextureFiltering = false;
            const std::string suffix = std::format(", GI shared from α {}", alpha);
            const std::array configurations = {
                Configuration{.scene = "cornell_box", .name = "cornell_box" + suffix, .settings = settings},
                Configuration{
                    .scene = "tiny_emitter", .name = "tiny_emitter (rough metal)" + suffix, .settings = settings},
                Configuration{.scene = "mirror_corridor",
                              .name = "mirror_corridor (mirror and glossy metal)" + suffix,
                              .settings = settings},
                Configuration{.scene = "sponza",
                              .name = "lit Sponza, courtyard" + suffix,
                              .settings = settings,
                              .prepare = addLights,
                              .camera = courtyard},
            };
            for (const Configuration& configuration : configurations) {
                compareIndirect(gpu, configuration, Layers::Indirect, false);
            }
        }
    });
}

// ReSTIR GI's temporal reuse behind moving lights: moving_lights' clip playing at 60 frames a second from 0.1 s (an
// emissive cube on an animated node and a skinned emissive bar, which light the room and block its light), each checked
// frame's indirect light against its pose's converged indirect light from the indirect path alone (validated against
// the reference above), in the default settings. A history sample carries the light its point sent last frame, so with
// the whole history kept near the moving emitters (movingLightHistoryLimit 20) the image lagged: blocks up to 20
// standard errors off (15%) by frame 47, image mean +1.2%; the default cap (1) keeps it within the block test (worst
// 3.2, mean within 1.2 standard errors; measured). The two visibility rays (at last frame's surface against last
// frame's TLAS, and a history sample's from this surface) aren't covered: here only emitters move, under the cap, and
// leaving either out stayed within the block test; spatial reuse's tests exercise them, where receivers differ.
TEST_CASE("ReSTIR GI's temporal reuse doesn't lag behind moving lights") {
    static constexpr uint32_t kFrames = 48;
    static constexpr uint32_t kMovingRuns = 64;
    static constexpr std::array<uint32_t, 3> kChecked{8, 24, 47};
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("moving_lights");
        const renderer::Camera camera = packageCamera(package);
        const auto pose = [](scene::GpuScene& scene, uint32_t frame) {
            scene.setAnimation(scene.packages().front(),
                               {.clip = 0, .time = 0.1F + (static_cast<float>(frame) / 60.0F)});
        };
        const renderer::RealtimeSettings path = unbiasedIndirect(renderer::IndirectResolution::Full);
        RestirRunner runner(gpu, package);
        std::array<BlockMeans, kChecked.size()> converged;
        for (size_t c = 0; c < kChecked.size(); ++c) {
            pose(runner.scene(), kChecked[c]);
            for (uint32_t run = 0; run < kRuns; ++run) {
                renderer::RealtimeSettings settings = path;
                settings.seed = 1000 + run;
                std::mt19937 random(run);
                LightImages last;
                runner.render(camera, settings, kFramesPerRun, random, last, false);
                addBlockMeans(converged[c], last.indirectMean);
            }
        }
        std::array<BlockMeans, kChecked.size()> ours;
        for (uint32_t run = 0; run < kMovingRuns; ++run) {
            renderer::RealtimeSettings settings = path;
            settings.restirGi = true;
            settings.seed = run;
            std::mt19937 random(run);
            LightImages last;
            for (uint32_t frame = 0; frame < kFrames; ++frame) {
                pose(runner.scene(), frame);
                runner.render(camera, settings, 1, random, last, false, frame > 0);
                const auto checked = std::ranges::find(kChecked, frame);
                if (checked != kChecked.end()) {
                    addBlockMeans(ours[static_cast<size_t>(checked - kChecked.begin())], last.indirectMean);
                }
            }
        }
        CHECK(runner.finiteReports().empty());
        for (size_t c = 0; c < kChecked.size(); ++c) {
            CAPTURE(kChecked[c]);
            const BlockComparison comparison = compareBlocks(ours[c], converged[c], true);
            MESSAGE(std::format("moving_lights frame {}, ReSTIR GI temporal: {}", kChecked[c], comparison.summary));
        }
    });
}

// Light path ownership (invariant 1): ReSTIR's direct light (with its default reuse, unbiased in a still view) plus
// the indirect light against the reference's direct and indirect layers, so light the two both count, such as the
// emission ReSTIR's BSDF ray finds, or that neither counts, shows as a bias.
TEST_CASE("ReSTIR's direct light and the indirect path's together match the reference") {
    runGpuTest([](GpuContext& gpu) {
        const renderer::RealtimeSettings settings{.indirectBounces = renderer::kMaxIndirectBounces,
                                                  .indirectResolution = renderer::IndirectResolution::Full,
                                                  .radianceCache = false};
        for (const char* scene : {"cornell_box", "many_lights", "tiny_emitter", "mirror_corridor", "light_only",
                                  "light_only_glossy", "receive_only", "glass_spheres"}) {
            compareIndirect(
                gpu, {.scene = scene, .name = std::string(scene) + ", direct and indirect", .settings = settings},
                Layers::DirectAndIndirect);
        }
        // light_only_glossy with decision 0126 on (off by default: the loop above ran light-only emitters by light
        // samples alone at weight 1): glossy vertices' BSDF rays finding the quad too, at the α 0.04 wall alone and
        // at both walls. The same integral each way.
        renderer::RealtimeSettings nearMirrors = settings;
        nearMirrors.lightOnlyMisAlpha = 0.1F;
        compareIndirect(gpu,
                        {.scene = "light_only_glossy",
                         .name = "light_only_glossy, direct and indirect, the smooth wall's BSDF rays",
                         .settings = nearMirrors},
                        Layers::DirectAndIndirect);
        renderer::RealtimeSettings bothWalls = settings;
        bothWalls.lightOnlyMisAlpha = 0.3F;
        compareIndirect(gpu,
                        {.scene = "light_only_glossy",
                         .name = "light_only_glossy, direct and indirect, both walls' BSDF rays",
                         .settings = bothWalls},
                        Layers::DirectAndIndirect);
    });
}

namespace {

// The radiance cache's live entries after a run: count, and their light's luminance weighted by their history weight.
struct CacheSummary {
    size_t live = 0;
    size_t trained = 0; // with history (weight above 0)
    double weightedMean = 0.0;
    uint32_t maxAge = 0;
    uint32_t minAge = UINT32_MAX;
};

CacheSummary summarizeCache(const LightImages& last) {
    REQUIRE(last.cacheFingerprints.size() == renderer::kCacheCapacity);
    CacheSummary summary;
    double weighted = 0.0;
    double weights = 0.0;
    for (size_t i = 0; i < last.cacheFingerprints.size(); ++i) {
        if (last.cacheFingerprints[i] == 0) {
            continue;
        }
        ++summary.live;
        const uint32_t age = last.cacheMoments[i].y >> 16U;
        summary.maxAge = std::max(summary.maxAge, age);
        summary.minAge = std::min(summary.minAge, age);
        const float4& resolved = last.cacheResolved[i];
        if (resolved.w > 0.0F) {
            ++summary.trained;
            weighted += static_cast<double>(luminance(float3{resolved.x, resolved.y, resolved.z})) * resolved.w;
            weights += resolved.w;
        }
    }
    summary.weightedMean = weights > 0.0 ? weighted / weights : 0.0;
    return summary;
}

} // namespace

// The cache's training paths (M7 step 5, decision 0053) write unbiased reflected light: in the integrating sphere every
// surface reflects L_r = a · Le / (1 - a) = 1 toward every direction (albedo 0.5, emission 1), whatever the cell, so
// every entry converges to it, with no spatial bias to hide behind. A path cut at its written vertices would leave them
// short (the deepest by half: about 12% low on average), and writing a vertex's own emission would double them.
TEST_CASE("the radiance cache's training converges to the reflected light in the integrating sphere") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("integrating_sphere");
        const renderer::Camera camera = packageCamera(package);
        // An entry holds about 32 frames of samples (decision 0052's window), so the test needs many paths a frame:
        // at 80 x 60 the weighted mean's standard error was about 1.3%; at 320 x 240, 3072 paths a frame, about 0.33%.
        constexpr VkExtent2D kSize{.width = 320, .height = 240};
        RestirRunner runner(gpu, package, kSize);
        runner.readCache(true);
        std::mt19937 random(41);
        constexpr uint32_t kFrames = 96;
        LightImages last;
        runner.render(camera, {.indirectBounces = 1, .radianceCache = true}, kFrames, random, last);
        const CacheSummary summary = summarizeCache(last);
        MESSAGE(std::format("{} live entries, {} trained, weighted mean {:.4f} (expected 1); last frame {} paths, {} "
                            "samples, {} overflows",
                            summary.live, summary.trained, summary.weightedMean, last.cacheStats[VCPT_CACHE_STAT_PATHS],
                            last.cacheStats[VCPT_CACHE_STAT_SAMPLES], last.cacheStats[VCPT_CACHE_STAT_OVERFLOWS]));
        REQUIRE(summary.trained > 100);
        // Measured: 1.0018. Cutting paths at their written vertices reads about 12% low.
        CHECK(std::abs(summary.weightedMean - 1.0) < 0.015);
        CHECK(last.cacheStats[VCPT_CACHE_STAT_OVERFLOWS] == 0);
        CHECK(last.cacheStats[VCPT_CACHE_STAT_PATHS] >= (kSize.width / 5) * (kSize.height / 5));
        CHECK(runner.finiteReports().empty());
    });
}

// A cut empties the cache (decision 0053): after frames that trained it, a frame without history keeps only the entries
// that frame made, each one frame old.
TEST_CASE("the radiance cache starts over at a cut") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("cornell_box");
        const renderer::Camera camera = packageCamera(package);
        RestirRunner runner(gpu, package);
        runner.readCache(true);
        std::mt19937 random(43);
        const renderer::RealtimeSettings settings{.indirectBounces = 1, .radianceCache = true};
        LightImages last;
        runner.render(camera, settings, 24, random, last);
        const CacheSummary before = summarizeCache(last);
        runner.render(camera, settings, 1, random, last); // a new call without continueHistory: a cut
        const CacheSummary after = summarizeCache(last);
        MESSAGE(std::format("before the cut {} live entries, ages {} to {}; after {} entries, ages {} to {}",
                            before.live, before.minAge, before.maxAge, after.live, after.minAge, after.maxAge));
        CHECK(before.maxAge == 24);
        CHECK(after.live > 0);
        CHECK(after.live < before.live);
        CHECK(after.maxAge == 1);
    });
}

// The indirect path's noise: without reuse, one frame of the real-time indirect light is one path sample per pixel, the
// same estimator as one sample of the reference's indirect layer, so the two must be equally noisy. Per pixel, the
// variance of a frame's indirect luminance (the real-time mean of squares over frames, after 64 frames that warm the
// cache) against the variance of one reference sample (over independent 1-sample renders), with the indirect path at
// full resolution; and one frame's relative noise, the per-pixel standard deviation over the mean light (how flickery a
// frame is). The unbiased mode first, then the defaults (the cache, 2 bounces) and 2 bounces without the cache. Run it
// by name; it needs the cooked Sponza. Measured (2026-10-16, 160 x 90, 512 samples), unbiased mode: the variance ratio
// is 1.002 on cornell_box and 0.985 to 1.014 in lit Sponza (one run read 1.197: a few firefly pixels dominate the sum);
// one frame's relative noise 2.9 and about 7. The means agree on cornell_box; in Sponza the real-time indirect is 2.5
// to 2.9% brighter, from the primary hit's ray cone texture filtering alone (with mip 0 there, as the reference reads
// it: 0.0238 against 0.0237). At 160 x 90 a pixel's footprint is 16 times 1440p's.
namespace {

using NamedSettings = std::vector<std::pair<const char*, renderer::RealtimeSettings>>;

// The unbiased mode, the defaults, and the cache's switches one by one.
NamedSettings noiseConfigurations() {
    return {
        {"unbiased (no cache, 63 bounces)",
         {.seed = 9,
          .indirectBounces = renderer::kMaxIndirectBounces,
          .indirectResolution = renderer::IndirectResolution::Full,
          .radianceCache = false}},
        {"the cache, 2 bounces (defaults)", {.seed = 9, .indirectResolution = renderer::IndirectResolution::Full}},
        {"no cache, 2 bounces",
         {.seed = 9, .indirectResolution = renderer::IndirectResolution::Full, .radianceCache = false}},
        {"the cache with its clamp (off by default, decision 0072)",
         {.seed = 9, .indirectResolution = renderer::IndirectResolution::Full, .cacheClamp = true}},
    };
}

void measureIndirectNoise(GpuContext& gpu, VkExtent2D kSize, uint32_t kSamples, bool cornellBox,
                          const NamedSettings& configurations) {
    constexpr uint32_t kWarmup = 64;
    static constexpr float kRadiansPerDegree = std::numbers::pi_v<float> / 180.0F;
    struct View {
        const char* name;
        std::vector<const char*> packages;
        std::optional<renderer::Camera> camera;
    };
    std::vector<View> views = {
        {.name = "cornell_box", .packages = {"cornell_box"}, .camera = std::nullopt},
        {.name = "lit Sponza, courtyard",
         .packages = {"sponza", "sponza_lights"},
         .camera = renderer::Camera{.viewToWorld = mulAffine(
                                        makeTranslation({-9.0F, 1.5F, 0.4F}),
                                        mulAffine(makeRotation({0.0F, 1.0F, 0.0F}, -90.0F * kRadiansPerDegree),
                                                  makeRotation({1.0F, 0.0F, 0.0F}, 8.0F * kRadiansPerDegree))),
                                    .verticalFov = 60.0F * kRadiansPerDegree}},
    };
    if (!cornellBox) {
        views.erase(views.begin());
    }
    for (const View& view : views) {
        const scene::Package package = loadCooked(view.packages.front());
        const renderer::Camera camera = view.camera ? *view.camera : packageCamera(package);
        const size_t pixels = size_t{kSize.width} * kSize.height;
        std::vector<double> sum(pixels, 0.0);
        std::vector<double> sumSquares(pixels, 0.0);
        auto start = std::chrono::steady_clock::now();
        const auto elapsed = [&start] {
            const auto now = std::chrono::steady_clock::now();
            const double seconds = std::chrono::duration<double>(now - start).count();
            start = now;
            return seconds;
        };
        {
            ReferenceRunner runner(gpu, package, kSize);
            for (size_t p = 1; p < view.packages.size(); ++p) {
                requireOk(runner.scene().addPackage(loadCooked(view.packages[p])));
            }
            for (uint32_t run = 0; run < kSamples; ++run) {
                const Means means = runner.render(camera, {.seed = 7000 + run}, 1);
                for (size_t i = 0; i < pixels; ++i) {
                    const float4& v = means.indirect[i];
                    const double l = luminance(float3{v.x, v.y, v.z});
                    sum[i] += l;
                    sumSquares[i] += l * l;
                }
            }
        }
        double referenceTotal = 0.0;
        double referenceLight = 0.0;
        for (size_t i = 0; i < pixels; ++i) {
            const double mean = sum[i] / kSamples;
            referenceTotal += std::max((sumSquares[i] / kSamples) - (mean * mean), 0.0) * kSamples / (kSamples - 1);
            referenceLight += mean;
        }
        MESSAGE(std::format("{}: reference indirect luminance {:.4f}, one sample's relative noise {:.2f} ({:.0f} s)",
                            view.name, referenceLight / pixels,
                            std::sqrt(referenceTotal / pixels) / (referenceLight / pixels), elapsed()));
        // Over blocks of a 24th of the height, the mean |relative difference| of their mean luminance against the
        // reference's: local bias (and noise; the unbiased mode's figure is the noise alone).
        const uint32_t block = std::max(kSize.height / 24, 4U);
        const auto blockError = [&](const std::vector<double>& ours) {
            double error = 0.0;
            size_t blocks = 0;
            for (uint32_t by = 0; by + block <= kSize.height; by += block) {
                for (uint32_t bx = 0; bx + block <= kSize.width; bx += block) {
                    double a = 0.0;
                    double b = 0.0;
                    for (uint32_t y = by; y < by + block; ++y) {
                        for (uint32_t x = bx; x < bx + block; ++x) {
                            const size_t i = (size_t{y} * kSize.width) + x;
                            a += ours[i];
                            b += sum[i] / kSamples;
                        }
                    }
                    if (b / (block * block) > 0.1 * referenceLight / static_cast<double>(pixels)) {
                        error += std::abs((a / b) - 1.0);
                        ++blocks;
                    }
                }
            }
            return blocks > 0 ? error / static_cast<double>(blocks) : 0.0;
        };
        for (const auto& [name, settings] : configurations) {
            RestirRunner runner(gpu, package, kSize);
            for (size_t p = 1; p < view.packages.size(); ++p) {
                requireOk(runner.scene().addPackage(loadCooked(view.packages[p])));
            }
            std::mt19937 random(53);
            LightImages last;
            runner.render(camera, settings, kWarmup, random, last);
            runner.render(camera, settings, kSamples, random, last, true, true);
            double total = 0.0;
            double light = 0.0;
            std::vector<double> means(pixels);
            for (size_t i = 0; i < pixels; ++i) {
                const float4& m = last.indirectMean[i];
                const double mean = luminance(float3{m.x, m.y, m.z});
                total += std::max(static_cast<double>(m.w) - (mean * mean), 0.0);
                light += mean;
                means[i] = mean;
            }
            MESSAGE(std::format("{}, {}: mean indirect luminance {:.4f} ({:+.1f}% against the reference); blocks "
                                "{:.2f}% off on average; a frame's variance {:.3f} of a reference sample's; relative "
                                "noise {:.2f} ({:.0f} s)",
                                view.name, name, light / pixels, 100.0 * ((light / referenceLight) - 1.0),
                                100.0 * blockError(means), total / referenceTotal,
                                std::sqrt(total / pixels) / (light / pixels), elapsed()));
        }
    }
}

} // namespace

TEST_CASE("the indirect path's noise per frame against the reference's per sample (measurement)" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        measureIndirectNoise(gpu, {.width = 160, .height = 90}, 512, true, noiseConfigurations());
    });
}

// The same in the Sponza courtyard at 1440p (2560 x 1440), where the cache's cells have their real size: about 25
// pixels (decision 0054), against 1.5 at 160 x 90 for the same world size, or the same pixels and 16 times the size.
TEST_CASE("the indirect path's noise per frame at 1440p (measurement)" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        measureIndirectNoise(gpu, {.width = 2560, .height = 1440}, 128, false, noiseConfigurations());
    });
}

// The primary hit's texture filtering against the reference (M7 step 9): lit Sponza's courtyard at 160 x 90, where the
// indirect light read 2.5 to 2.9% brighter than the reference's, and at 1440p, where footprints are 16 times smaller.
// The real-time mode with its ray cone's LOD at the primary hit and at mip 0 (the reference's), the indirect path
// unbiased (no cache, 63 bounces) so filtering is the only difference: the image means of the direct and indirect
// light, and the mean |difference| of blocks a 24th of the height, against the reference's.
TEST_CASE("the primary hit's texture filtering against the reference (measurement)" * doctest::skip()) {
    static constexpr float kRadiansPerDegree = std::numbers::pi_v<float> / 180.0F;
    const renderer::Camera camera{.viewToWorld =
                                      mulAffine(makeTranslation({-9.0F, 1.5F, 0.4F}),
                                                mulAffine(makeRotation({0.0F, 1.0F, 0.0F}, -90.0F * kRadiansPerDegree),
                                                          makeRotation({1.0F, 0.0F, 0.0F}, 8.0F * kRadiansPerDegree))),
                                  .verticalFov = 60.0F * kRadiansPerDegree};
    const auto luminances = [](const std::vector<float4>& image) {
        std::vector<double> l(image.size());
        for (size_t i = 0; i < image.size(); ++i) {
            l[i] = luminance(float3{image[i].x, image[i].y, image[i].z});
        }
        return l;
    };
    const auto compare = [](const std::vector<double>& ours, const std::vector<double>& reference, VkExtent2D size) {
        double a = 0.0;
        double b = 0.0;
        for (size_t i = 0; i < ours.size(); ++i) {
            a += ours[i];
            b += reference[i];
        }
        const uint32_t block = std::max(size.height / 24, 4U);
        double error = 0.0;
        size_t blocks = 0;
        for (uint32_t by = 0; by + block <= size.height; by += block) {
            for (uint32_t bx = 0; bx + block <= size.width; bx += block) {
                double x = 0.0;
                double y = 0.0;
                for (uint32_t py = by; py < by + block; ++py) {
                    for (uint32_t px = bx; px < bx + block; ++px) {
                        const size_t i = (size_t{py} * size.width) + px;
                        x += ours[i];
                        y += reference[i];
                    }
                }
                if (y > 0.1 * b * block * block / static_cast<double>(ours.size())) {
                    error += std::abs((x / y) - 1.0);
                    ++blocks;
                }
            }
        }
        return std::format("mean {:+.2f}%, blocks {:.2f}%", 100.0 * ((a / b) - 1.0),
                           100.0 * error / static_cast<double>(std::max<size_t>(blocks, 1)));
    };
    struct Size {
        VkExtent2D extent;
        uint32_t referenceSamples;
        uint32_t frames;
    };
    const std::array sizes = {Size{.extent = {.width = 160, .height = 90}, .referenceSamples = 4096, .frames = 4096},
                              Size{.extent = {.width = 2560, .height = 1440}, .referenceSamples = 256, .frames = 256}};
    runGpuTest([&](GpuContext& gpu) {
        for (const Size& size : sizes) {
            std::vector<double> referenceDirect;
            std::vector<double> referenceIndirect;
            {
                ReferenceRunner reference(gpu, loadCooked("sponza"), size.extent);
                requireOk(reference.scene().addPackage(loadCooked("sponza_lights")));
                const Means means = reference.render(camera, {.seed = 77}, size.referenceSamples);
                referenceDirect = luminances(means.direct);
                referenceIndirect = luminances(means.indirect);
            }
            RestirRunner runner(gpu, loadCooked("sponza"), size.extent);
            requireOk(runner.scene().addPackage(loadCooked("sponza_lights")));
            for (const bool filtering : {true, false}) {
                const renderer::RealtimeSettings settings{.seed = 3,
                                                          .primaryTextureFiltering = filtering,
                                                          .indirectBounces = renderer::kMaxIndirectBounces,
                                                          .indirectResolution = renderer::IndirectResolution::Full,
                                                          .radianceCache = false};
                std::mt19937 random(29);
                LightImages last;
                const std::vector<float4> direct = runner.render(camera, settings, size.frames, random, last);
                MESSAGE(std::format("{} x {}, primary texture filtering {}: direct {}; indirect {}", size.extent.width,
                                    size.extent.height, filtering ? "on" : "off",
                                    compare(luminances(direct), referenceDirect, size.extent),
                                    compare(luminances(last.indirectMean), referenceIndirect, size.extent)));
            }
            CHECK(runner.finiteReports().empty());
        }
    });
}

// The cache's cell size and training density (M7 step 8), in the Sponza courtyard at 1440p: cells of 16 to 64 pixels'
// footprint (25 by decision 0054) and one training path per 3 x 3 to 6 x 6 tile (5 x 5 by decision 0053), against the
// unbiased mode. Smaller cells blur less light across surfaces but hold fewer samples each; denser training costs time
// (the timings are the app's, `--cache-pixels-per-cell` and `--cache-training-tile`).
TEST_CASE("the cache's cell size and training density at 1440p (measurement)" * doctest::skip()) {
    const auto cache = [](float pixelsPerCell, uint32_t tile) {
        return renderer::RealtimeSettings{.seed = 9,
                                          .indirectResolution = renderer::IndirectResolution::Full,
                                          .cachePixelsPerCell = pixelsPerCell,
                                          .cacheTrainingTile = tile};
    };
    const NamedSettings configurations = {
        {"unbiased (no cache, 63 bounces)",
         {.seed = 9,
          .indirectBounces = renderer::kMaxIndirectBounces,
          .indirectResolution = renderer::IndirectResolution::Full,
          .radianceCache = false}},
        {"cells 25 px, tile 5 (defaults)", cache(25.0F, 5)},
        {"cells 16 px, tile 5", cache(16.0F, 5)},
        {"cells 36 px, tile 5", cache(36.0F, 5)},
        {"cells 64 px, tile 5", cache(64.0F, 5)},
        {"cells 25 px, tile 3", cache(25.0F, 3)},
        {"cells 25 px, tile 4", cache(25.0F, 4)},
        {"cells 25 px, tile 6", cache(25.0F, 6)},
    };
    runGpuTest([&](GpuContext& gpu) {
        measureIndirectNoise(gpu, {.width = 2560, .height = 1440}, 128, false, configurations);
    });
}

namespace {

// A 3 x 3 binomial blur of a luminance image, edges clamped: decision 0045's stand-in for a spatial denoiser.
std::vector<double> binomialBlur(const std::vector<double>& image, VkExtent2D size) {
    const auto width = static_cast<int64_t>(size.width);
    const auto height = static_cast<int64_t>(size.height);
    const auto index = [&](int64_t x, int64_t y) {
        return (static_cast<size_t>(std::clamp<int64_t>(y, 0, height - 1)) * size.width) +
               static_cast<size_t>(std::clamp<int64_t>(x, 0, width - 1));
    };
    std::vector<double> rows(image.size());
    for (int64_t y = 0; y < height; ++y) {
        for (int64_t x = 0; x < width; ++x) {
            rows[index(x, y)] = (image[index(x - 1, y)] + (2.0 * image[index(x, y)]) + image[index(x + 1, y)]) / 4.0;
        }
    }
    std::vector<double> blurred(image.size());
    for (int64_t y = 0; y < height; ++y) {
        for (int64_t x = 0; x < width; ++x) {
            blurred[index(x, y)] = (rows[index(x, y - 1)] + (2.0 * rows[index(x, y)]) + rows[index(x, y + 1)]) / 4.0;
        }
    }
    return blurred;
}

// The indirect light along lit Sponza's courtyard walk at 1440p (2 cm and 0.25 degrees a frame), or held at its start,
// `runs` runs per configuration, at frames 8, 24 and 47 against the reference at each pose (256 samples): the image
// mean's difference and the mean |difference| of 120 x 120 blocks for the runs' mean (lag and bias: a frame is far too
// noisy to judge alone), and one frame's relative MSE averaged over the runs (noise too), raw and after a 3 x 3
// binomial blur (decision 0045's stand-in for a spatial denoiser, which blue noise is made for).
void measureCourtyardWalk(GpuContext& gpu, const NamedSettings& configurations, bool moving, uint32_t runs) {
    static constexpr float kRadiansPerDegree = std::numbers::pi_v<float> / 180.0F;
    constexpr VkExtent2D kSize{.width = 2560, .height = 1440};
    constexpr std::array<uint32_t, 3> kChecked = {8, 24, 47};
    constexpr uint32_t kMotionBlock = 120;
    const auto pose = [moving](uint32_t frame) {
        const float t = moving ? static_cast<float>(frame) : 0.0F;
        return renderer::Camera{
            .viewToWorld =
                mulAffine(makeTranslation(float3{-9.0F, 1.5F, 0.4F} + (float3{0.0F, 0.0F, 0.02F} * t)),
                          mulAffine(makeRotation({0.0F, 1.0F, 0.0F}, (-90.0F + (0.25F * t)) * kRadiansPerDegree),
                                    makeRotation({1.0F, 0.0F, 0.0F}, 8.0F * kRadiansPerDegree))),
            .verticalFov = 60.0F * kRadiansPerDegree};
    };
    const size_t pixels = size_t{kSize.width} * kSize.height;
    std::vector<std::vector<double>> references;
    {
        ReferenceRunner reference(gpu, loadCooked("sponza"), kSize);
        requireOk(reference.scene().addPackage(loadCooked("sponza_lights")));
        for (const uint32_t frame : kChecked) {
            const Means means = reference.render(pose(frame), {.seed = 4000 + frame}, 256);
            std::vector<double> l(pixels);
            for (size_t i = 0; i < pixels; ++i) {
                const float4& v = means.indirect[i];
                l[i] = luminance(float3{v.x, v.y, v.z});
            }
            references.push_back(std::move(l));
        }
    }
    std::vector<std::vector<double>> blurredReferences;
    std::vector<double> referenceSquares;
    std::vector<double> blurredSquares;
    for (const std::vector<double>& reference : references) {
        blurredReferences.push_back(binomialBlur(reference, kSize));
        double squares = 0.0;
        double blurred = 0.0;
        for (size_t i = 0; i < pixels; ++i) {
            squares += reference[i] * reference[i];
            blurred += blurredReferences.back()[i] * blurredReferences.back()[i];
        }
        referenceSquares.push_back(squares);
        blurredSquares.push_back(blurred);
    }
    RestirRunner runner(gpu, loadCooked("sponza"), kSize);
    requireOk(runner.scene().addPackage(loadCooked("sponza_lights")));
    for (const auto& [name, settings] : configurations) {
        const auto start = std::chrono::steady_clock::now();
        std::vector<std::vector<double>> sums(kChecked.size(), std::vector<double>(pixels, 0.0));
        std::vector<double> squaredErrors(kChecked.size(), 0.0);
        std::vector<double> blurredErrors(kChecked.size(), 0.0);
        for (uint32_t run = 0; run < runs; ++run) {
            renderer::RealtimeSettings runSettings = settings;
            runSettings.seed = run;
            std::mt19937 random(run);
            LightImages last;
            for (uint32_t frame = 0; frame <= kChecked.back(); ++frame) {
                const auto checked = std::ranges::find(kChecked, frame);
                runner.readImages(checked != kChecked.end());
                runner.render(pose(frame), runSettings, 1, random, last, true, frame > 0);
                if (checked == kChecked.end()) {
                    continue;
                }
                const auto c = static_cast<size_t>(checked - kChecked.begin());
                std::vector<double> l(pixels);
                for (size_t i = 0; i < pixels; ++i) {
                    const float4& v = last.indirectMean[i];
                    l[i] = luminance(float3{v.x, v.y, v.z});
                    sums[c][i] += l[i];
                    squaredErrors[c] += (l[i] - references[c][i]) * (l[i] - references[c][i]);
                }
                const std::vector<double> blurred = binomialBlur(l, kSize);
                for (size_t i = 0; i < pixels; ++i) {
                    const double d = blurred[i] - blurredReferences[c][i];
                    blurredErrors[c] += d * d;
                }
            }
        }
        runner.readImages(true);
        CHECK(runner.finiteReports().empty());
        std::string text = std::format("{}, {} ({:.0f} s)", moving ? "moving" : "still", name,
                                       std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        for (size_t c = 0; c < kChecked.size(); ++c) {
            const std::vector<double>& reference = references[c];
            double ours = 0.0;
            double theirs = 0.0;
            for (size_t i = 0; i < pixels; ++i) {
                ours += sums[c][i] / runs;
                theirs += reference[i];
            }
            double blockError = 0.0;
            size_t blocks = 0;
            for (uint32_t by = 0; by + kMotionBlock <= kSize.height; by += kMotionBlock) {
                for (uint32_t bx = 0; bx + kMotionBlock <= kSize.width; bx += kMotionBlock) {
                    double a = 0.0;
                    double b = 0.0;
                    for (uint32_t y = by; y < by + kMotionBlock; ++y) {
                        for (uint32_t x = bx; x < bx + kMotionBlock; ++x) {
                            const size_t i = (size_t{y} * kSize.width) + x;
                            a += sums[c][i] / runs;
                            b += reference[i];
                        }
                    }
                    if (b > 0.1 * theirs * kMotionBlock * kMotionBlock / static_cast<double>(pixels)) {
                        blockError += std::abs((a / b) - 1.0);
                        ++blocks;
                    }
                }
            }
            text +=
                std::format("; frame {}: mean {:+.1f}%, blocks {:.1f}%, a frame's relative MSE {:.2f} ({:.2f} "
                            "blurred)",
                            kChecked[c], 100.0 * ((ours / theirs) - 1.0),
                            100.0 * blockError / static_cast<double>(std::max<size_t>(blocks, 1)),
                            squaredErrors[c] / runs / referenceSquares[c], blurredErrors[c] / runs / blurredSquares[c]);
        }
        MESSAGE(text);
    }
}

} // namespace

// The cache's cell size and training density in motion (M7 step 8), on the courtyard walk, 16 runs. Where the camera
// reveals what the cache hasn't seen, denser training warms it sooner and smaller cells blur less.
TEST_CASE("the cache's cell size and training density in motion at 1440p (measurement)" * doctest::skip()) {
    const auto cache = [](float pixelsPerCell, uint32_t tile, bool boost = true) {
        return renderer::RealtimeSettings{.indirectResolution = renderer::IndirectResolution::Full,
                                          .cacheTrainingBoost = boost,
                                          .cachePixelsPerCell = pixelsPerCell,
                                          .cacheTrainingTile = tile};
    };
    const NamedSettings configurations = {
        {"unbiased (no cache, 63 bounces)",
         {.indirectBounces = renderer::kMaxIndirectBounces,
          .indirectResolution = renderer::IndirectResolution::Full,
          .radianceCache = false}},
        {"cells 25 px, tile 5 (defaults)", cache(25.0F, 5)},
        {"cells 25 px, tile 5, no boost", cache(25.0F, 5, false)},
        {"cells 16 px, tile 5", cache(16.0F, 5)},
        {"cells 36 px, tile 5", cache(36.0F, 5)},
        {"cells 64 px, tile 5", cache(64.0F, 5)},
        {"cells 25 px, tile 4", cache(25.0F, 4)},
        {"cells 25 px, tile 6", cache(25.0F, 6)},
    };
    runGpuTest([&](GpuContext& gpu) { measureCourtyardWalk(gpu, configurations, true, 16); });
}

// FAST blue noise on the indirect path (decision 0045's re-measurement, M7 step 8): 8c's light samples and BSDF
// directions from FAST (product or separate filters) against hashed Sobol, at full and half resolution, still and on
// the courtyard walk, 8 runs. Blue noise should show after the blur, not before; the runs' mean shows it stays
// unbiased.
TEST_CASE("FAST blue noise on the indirect path at 1440p (measurement)" * doctest::skip()) {
    using renderer::IndirectResolution;
    using renderer::Sampling;
    const auto with = [](Sampling sampling, IndirectResolution resolution) {
        return renderer::RealtimeSettings{.sampling = sampling, .indirectResolution = resolution};
    };
    const NamedSettings configurations = {
        {"full, Sobol", with(Sampling::Sobol, IndirectResolution::Full)},
        {"full, FAST product", with(Sampling::FastProduct, IndirectResolution::Full)},
        {"full, FAST separate", with(Sampling::FastSeparate, IndirectResolution::Full)},
        {"half, Sobol", with(Sampling::Sobol, IndirectResolution::HalfRotating)},
        {"half, FAST product", with(Sampling::FastProduct, IndirectResolution::HalfRotating)},
        {"half, FAST separate", with(Sampling::FastSeparate, IndirectResolution::HalfRotating)},
    };
    runGpuTest([&](GpuContext& gpu) {
        measureCourtyardWalk(gpu, configurations, false, 8);
        measureCourtyardWalk(gpu, configurations, true, 8);
    });
}

// The cache's occupancy while the camera moves (M7 step 8; the design note's open question 6: 2^21 entries to start,
// 2^22 if occupancy passes about 50% while moving): lit Sponza at 1440p, a walk (2 cm and 0.25 degrees a frame, the
// reuse measurements' path) from the courtyard and the gallery, and a spin in place (1 degree a frame, a whole turn),
// at cells of 25 and 16 pixels; the live entries' share of the table and the frame's overflows (inserts whose probe
// window was full) at a few frames.
TEST_CASE("the cache's occupancy while the camera moves at 1440p (measurement)" * doctest::skip()) {
    static constexpr float kRadiansPerDegree = std::numbers::pi_v<float> / 180.0F;
    struct Path {
        const char* name = "";
        float3 start;
        float yaw = 0.0F;
        float pitch = 0.0F;
        float3 step;
        float turn = 0.0F; // degrees a frame
    };
    const std::array paths = {
        Path{.name = "courtyard walk",
             .start = {-9.0F, 1.5F, 0.4F},
             .yaw = -90.0F,
             .pitch = 8.0F,
             .step = {0.0F, 0.0F, 0.02F},
             .turn = 0.25F},
        Path{.name = "gallery walk",
             .start = {-1.42F, 4.98F, 2.86F},
             .yaw = 90.0F,
             .pitch = 3.0F,
             .step = {0.0F, 0.0F, -0.02F},
             .turn = 0.25F},
        Path{.name = "courtyard spin",
             .start = {-9.0F, 1.5F, 0.4F},
             .yaw = -90.0F,
             .pitch = 8.0F,
             .step = {0.0F, 0.0F, 0.0F},
             .turn = 1.0F},
    };
    // In consecutive pairs: thinning by the last frame's count must not alternate between frames.
    constexpr std::array<uint32_t, 8> kChecked = {62, 63, 126, 127, 254, 255, 358, 359};
    runGpuTest([&](GpuContext& gpu) {
        RestirRunner runner(gpu, loadCooked("sponza"), {.width = 2560, .height = 1440});
        requireOk(runner.scene().addPackage(loadCooked("sponza_lights")));
        // The coarse cell's thinning (decision 0230): off, as before it, then the default.
        constexpr std::array<std::pair<float, bool>, 3> kVariants = {{{25.0F, false}, {25.0F, true}, {16.0F, true}}};
        for (const auto& [pixelsPerCell, thinning] : kVariants) {
            for (const Path& path : paths) {
                renderer::RealtimeSettings settings{.cachePixelsPerCell = pixelsPerCell};
                settings.cacheCoarseThinning = thinning;
                std::mt19937 random(17);
                LightImages last;
                std::string text = std::format("{}, cells {:.0f} px, thinning {}:", path.name, pixelsPerCell, thinning);
                for (uint32_t frame = 0; frame <= kChecked.back(); ++frame) {
                    const auto t = static_cast<float>(frame);
                    const renderer::Camera camera{
                        .viewToWorld =
                            mulAffine(makeTranslation(path.start + (path.step * t)),
                                      mulAffine(makeRotation({0.0F, 1.0F, 0.0F},
                                                             (path.yaw + (path.turn * t)) * kRadiansPerDegree),
                                                makeRotation({1.0F, 0.0F, 0.0F}, path.pitch * kRadiansPerDegree))),
                        .verticalFov = 60.0F * kRadiansPerDegree};
                    const bool checked = std::ranges::contains(kChecked, frame);
                    runner.readCache(checked);
                    runner.readImages(checked);
                    runner.render(camera, settings, 1, random, last, true, frame > 0);
                    if (checked) {
                        REQUIRE(last.cacheStats.size() == VCPT_CACHE_STAT_WORDS);
                        text += std::format(
                            " frame {}: {:.1f}% live, {} overflows of {} samples, {} entries past "
                            "the frame cap dropping {} samples;",
                            frame, 100.0 * last.cacheStats[VCPT_CACHE_STAT_LIVE] / renderer::kCacheCapacity,
                            last.cacheStats[VCPT_CACHE_STAT_OVERFLOWS], last.cacheStats[VCPT_CACHE_STAT_SAMPLES],
                            last.cacheStats[VCPT_CACHE_STAT_CAPPED], last.cacheStats[VCPT_CACHE_STAT_DROPPED]);
                    }
                }
                runner.readCache(false);
                runner.readImages(true);
                MESSAGE(text);
            }
        }
    });
}

// Decision 0054's glossy rule, where the indirect path may end in the cache, in the Sponza courtyard at 1440p: rule A
// (any vertex but a near-mirror; every vertex counts against the bounce limit), and ending only at vertices with α at
// least 0.1, 0.2 or 0.3 (rule B) or a small specular share, glossier ones not counting against the limit (up to 8
// vertices), against the unbiased mode. Rule C (rule B's vertices, every vertex counting) read the same as rule B here
// and fails the mirror corridor (the bias test's scenes' measurement).
TEST_CASE("the cache's glossy termination rules at 1440p (measurement)" * doctest::skip()) {
    const auto cache = [](float alpha, bool glossyFree) {
        return renderer::RealtimeSettings{.seed = 9,
                                          .indirectResolution = renderer::IndirectResolution::Full,
                                          .cacheTerminationAlpha = alpha,
                                          .cacheGlossyVerticesFree = glossyFree};
    };
    const NamedSettings configurations = {
        {"unbiased (no cache, 63 bounces)",
         {.seed = 9,
          .indirectBounces = renderer::kMaxIndirectBounces,
          .indirectResolution = renderer::IndirectResolution::Full,
          .radianceCache = false}},
        {"rule A (any vertex but a near-mirror)", cache(0.0F, false)},
        {"alpha 0.1, glossy free", cache(0.1F, true)},
        {"alpha 0.2, glossy free", cache(0.2F, true)},
        {"rule B (alpha 0.3, glossy free)", cache(0.3F, true)},
    };
    runGpuTest([&](GpuContext& gpu) {
        measureIndirectNoise(gpu, {.width = 2560, .height = 1440}, 128, false, configurations);
    });
}

namespace {

// The cache's tests run at 640 x 360 or more: cells are sized by the pixel footprint (decision 0054), so at the GPU
// tests' usual 80 x 60 a cell would span half the scene.
constexpr VkExtent2D kCacheTestSize{.width = 640, .height = 360};
// The bounds, set by measurement (decision 0054, at 640 x 360 and 1280 x 720): the image mean's relative difference
// (measured: at most 2.64%, the mirror corridor), the blocks' mean difference beyond the unbiased mode's (which is
// noise: at most 2.77 points, the corridor), and the thin wall's front strip against its control (0.39 points).
constexpr double kCacheBiasMean = 0.04;
constexpr double kCacheBiasBlocks = 0.04;
constexpr double kCacheLeakBound = 0.02;

// The reference's indirect layer at `size`, the mean of `samples` samples per pixel.
std::vector<float4> referenceIndirect(GpuContext& gpu, const scene::Package& package, const renderer::Camera& camera,
                                      VkExtent2D size, uint32_t samples) {
    ReferenceRunner runner(gpu, package, size);
    return runner.render(camera, {.seed = 77}, samples).indirect;
}

// The real-time indirect light at `size` with `settings` (the cache warmed by `warmup` frames first), the mean of
// `frames` frames.
std::vector<float4> realtimeIndirect(GpuContext& gpu, const scene::Package& package, const renderer::Camera& camera,
                                     VkExtent2D size, const renderer::RealtimeSettings& requested, uint32_t warmup,
                                     uint32_t frames) {
    const renderer::RealtimeSettings settings = layerComparable(requested); // compared with the reference's layer
    RestirRunner runner(gpu, package, size);
    std::mt19937 random(79);
    LightImages last;
    runner.render(camera, settings, warmup, random, last);
    runner.render(camera, settings, frames, random, last, true, true);
    CHECK(runner.finiteReports().empty());
    return last.indirectMean;
}

// The relative difference of two images' mean luminance over `pixels` (all with an empty list).
double relativeDifference(const std::vector<float4>& ours, const std::vector<float4>& reference,
                          const std::vector<size_t>& pixels = {}) {
    double a = 0.0;
    double b = 0.0;
    const auto add = [&](size_t i) {
        a += luminance(float3{ours[i].x, ours[i].y, ours[i].z});
        b += luminance(float3{reference[i].x, reference[i].y, reference[i].z});
    };
    if (pixels.empty()) {
        for (size_t i = 0; i < ours.size(); ++i) {
            add(i);
        }
    } else {
        for (const size_t i : pixels) {
            add(i);
        }
    }
    return (a / b) - 1.0;
}

// Over 32 x 32 pixel blocks with light, the mean |relative difference| of their means and the largest.
std::pair<double, double> blockDifferences(const std::vector<float4>& ours, const std::vector<float4>& reference,
                                           VkExtent2D size) {
    constexpr uint32_t kCacheBlock = 32;
    double imageMean = 0.0;
    for (const float4& v : reference) {
        imageMean += luminance(float3{v.x, v.y, v.z});
    }
    imageMean /= static_cast<double>(reference.size());
    double sum = 0.0;
    double worst = 0.0;
    size_t blocks = 0;
    for (uint32_t by = 0; by + kCacheBlock <= size.height; by += kCacheBlock) {
        for (uint32_t bx = 0; bx + kCacheBlock <= size.width; bx += kCacheBlock) {
            std::vector<size_t> pixels;
            for (uint32_t y = by; y < by + kCacheBlock; ++y) {
                for (uint32_t x = bx; x < bx + kCacheBlock; ++x) {
                    pixels.push_back((size_t{y} * size.width) + x);
                }
            }
            double light = 0.0;
            for (const size_t i : pixels) {
                light += luminance(float3{reference[i].x, reference[i].y, reference[i].z});
            }
            if (light / static_cast<double>(pixels.size()) < 0.1 * imageMean) {
                continue; // too dark to judge a ratio
            }
            const double difference = std::abs(relativeDifference(ours, reference, pixels));
            sum += difference;
            worst = std::max(worst, difference);
            ++blocks;
        }
    }
    return {blocks > 0 ? sum / static_cast<double>(blocks) : 0.0, worst};
}

} // namespace

// A path at the bounce limit whose cell can't be read goes on instead of ending dark. With cells of one pixel and a
// training path per 8 x 8 pixels an entry gets about 0.016 samples a frame, so its history settles near 0.5 samples,
// under VCPT_CACHE_MIN_SAMPLES: no read ever succeeds, and the paths must carry the unbiased mode's light. Ending at
// the limit lost everything past it, which is why the Backrooms' indirect-only room read 0.41 of the reference at 2
// pixels a cell.
TEST_CASE("a path goes on past a radiance cache cell it can't read") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("cornell_box");
        const renderer::Camera camera = packageCamera(package);
        renderer::RealtimeSettings unreadable{.indirectResolution = renderer::IndirectResolution::Full};
        unreadable.cachePixelsPerCell = 1.0F;
        unreadable.cacheTrainingTile = renderer::kMaxCacheTrainingTile;
        const std::vector<float4> ours = realtimeIndirect(gpu, package, camera, kCacheTestSize, unreadable, 0, 256);
        const std::vector<float4> unbiased = realtimeIndirect(gpu, package, camera, kCacheTestSize,
                                                              {.indirectBounces = renderer::kMaxIndirectBounces,
                                                               .indirectResolution = renderer::IndirectResolution::Full,
                                                               .radianceCache = false},
                                                              0, 256);
        const double mean = relativeDifference(ours, unbiased);
        MESSAGE(std::format("image mean against the unbiased mode: {:+.2f}%", 100.0 * mean));
        CHECK(std::abs(mean) < 0.02);
    });
}

// The radiance cache's bias (the design notes, GPU test 3; decision 0054): the indirect
// light with the defaults (the cache, 2 bounces) against the reference's indirect layer, by image mean and by 32 x 32
// pixel blocks. The cache trades this bias for noise (its frames' variance a quarter of the unbiased mode's in lit
// Sponza) and for shorter paths; the bounds are the measured values with a margin (decision 0054).
TEST_CASE("the indirect path with the radiance cache stays within its measured bias") {
    runGpuTest([](GpuContext& gpu) {
        // glass_spheres from above its floor, as the glass indirect test's view (M10 step 2): training paths cross
        // glass too, and the cache never ends a path on it.
        const renderer::Camera glassFloor{.viewToWorld =
                                              lookAt({0.278F, 0.2F, 0.0F}, {0.278F, 0.0F, 0.04F}, {0.0F, 1.0F, 0.0F}),
                                          .verticalFov = 60.0F * std::numbers::pi_v<float> / 180.0F};
        const std::array<std::pair<const char*, std::optional<renderer::Camera>>, 6> scenes = {{
            {"cornell_box", std::nullopt},
            {"many_lights", std::nullopt},
            {"mirror_corridor", std::nullopt},
            {"thin_wall", std::nullopt},
            {"glass_spheres", glassFloor},
            {"colored_glass", glassFloor},
        }};
        for (const auto& [scene, view] : scenes) {
            const scene::Package package = loadCooked(scene);
            const renderer::Camera camera = view ? *view : packageCamera(package);
            const std::vector<float4> reference = referenceIndirect(gpu, package, camera, kCacheTestSize, 256);
            const std::vector<float4> ours =
                realtimeIndirect(gpu, package, camera, kCacheTestSize,
                                 {.indirectResolution = renderer::IndirectResolution::Full}, 64, 256);
            // The unbiased mode, for the noise the block differences have without any bias.
            const std::vector<float4> unbiased =
                realtimeIndirect(gpu, package, camera, kCacheTestSize,
                                 {.indirectBounces = renderer::kMaxIndirectBounces,
                                  .indirectResolution = renderer::IndirectResolution::Full,
                                  .radianceCache = false},
                                 0, 256);
            const double mean = relativeDifference(ours, reference);
            const auto [blockMean, blockWorst] = blockDifferences(ours, reference, kCacheTestSize);
            const auto [noiseMean, noiseWorst] = blockDifferences(unbiased, reference, kCacheTestSize);
            MESSAGE(std::format("{}: image mean {:+.2f}% (unbiased mode {:+.2f}%), blocks {:.2f}% on average, {:.2f}% "
                                "at worst (unbiased mode {:.2f}% and {:.2f}%)",
                                scene, 100.0 * mean, 100.0 * relativeDifference(unbiased, reference), 100.0 * blockMean,
                                100.0 * blockWorst, 100.0 * noiseMean, 100.0 * noiseWorst));
            CAPTURE(scene);
            CHECK(std::abs(mean) < kCacheBiasMean);
            CHECK(blockMean < noiseMean + kCacheBiasBlocks);
        }
    });
}

// Caustics carried by the radiance cache (M10 step 2, caustics option (b); decision 0176): the MNEE test's view of
// glass_room's floor in the sphere's shadow and caustic, with the cache, as the cache's bias test measures it (its
// size, the cache warmed first, the indirect layer, which holds that light: through two faces to the light). The
// caustic cells by 32 x 32 blocks' relative difference from the reference: over 256 frames, the bias (the cells blur
// the caustic over their width), and over 4 against the paths alone (the cache's ordinary cells hold caustics too,
// read only past the first bounce), the noise a frame or two shows, which is the cells' point. Measured 2026-12-03,
// with manifold samples beside them in decision 0176: glass_room's cells -0.16%, blocks 2.18% on average; 4 frames,
// 5.53% against the paths' 8.90%. glass_room_light_only's -0.37%, 1.37%, where the paths alone read -60.5% (no path
// finds a light-only emitter). The paths keeping the light the cells own (counted twice) reads +58.9%.
constexpr double kCausticCellBlocks = 0.044;   // twice the measured 2.18%
constexpr double kCausticCellImageMean = 0.01; // the cache bias test's scale; measured -0.16%

TEST_CASE("Caustics from the radiance cache's caustic cells stay near the reference, with less noise") {
    runGpuTest([](GpuContext& gpu) {
        // glass_room_light_only's light-only panel too (decision 0175): its caustics are the cells' alone, no path
        // finds it.
        for (const std::string scene : {"glass_room", "glass_room_light_only"}) {
            CAPTURE(scene);
            const scene::Package package = loadCooked(scene);
            const renderer::Camera camera{.viewToWorld =
                                              lookAt({1.6F, 1.4F, 2.4F}, {1.0F, 0.0F, 1.6F}, {0.0F, 1.0F, 0.0F}),
                                          .verticalFov = 60.0F * std::numbers::pi_v<float> / 180.0F};
            const std::vector<float4> reference = referenceIndirect(gpu, package, camera, kCacheTestSize, 1024);
            struct Measured {
                double mean = 0.0;
                double blocks = 0.0;
            };
            const auto measure = [&](const char* name, bool mnee, bool cells, uint32_t frames) {
                const std::vector<float4> ours =
                    realtimeIndirect(gpu, package, camera, kCacheTestSize,
                                     {.indirectResolution = renderer::IndirectResolution::Full,
                                      .causticMnee = mnee,
                                      .causticCache = cells},
                                     64, frames);
                const auto [blockMean, blockWorst] = blockDifferences(ours, reference, kCacheTestSize);
                const double mean = relativeDifference(ours, reference);
                MESSAGE(
                    std::format("{}'s caustic floor, {}, {} frames: image mean {:+.2f}%, blocks {:.2f}% on average, "
                                "{:.2f}% at worst",
                                scene, name, frames, 100.0 * mean, 100.0 * blockMean, 100.0 * blockWorst));
                return Measured{.mean = mean, .blocks = blockMean};
            };
            const Measured cells = measure("the cache's caustic cells", false, true, 256);
            const Measured cellsShort = measure("the cache's caustic cells", false, true, 4);
            const Measured pathsShort = measure("the paths alone", false, false, 4);
            CHECK(std::abs(cells.mean) < kCausticCellImageMean);
            CHECK(cells.blocks < kCausticCellBlocks);
            CHECK(cellsShort.blocks < pathsShort.blocks);
        }
    });
}

// The radiance cache's caustic cells read at paths' ends too (decision 0177): glass_room at the view through the sphere
// onto its lower half, where the glass's reflections inside it show the floor around its foot. Training's BSDF rays
// find the light reaching that floor through the sphere as rare bright samples, which its ordinary cells held as clumps
// for their history. One frame's lit image, the cache warmed by 64 frames: the pixels at least kClumpRatio times their
// 15 x 15 neighborhood's median in the crop, with the caustic cells at paths' ends and without (four seeds each), and
// the crop's mean, which the move must leave in place. Measured 2026-12-04 at 2560 x 1440 in the app's frames: 19 to
// 26 clumps of 12 or more such pixels with them, 54 to 63 without, the reference 2; the crop's mean within 0.4%.
// Measured 2026-12-04 in the test (1280 x 720, four seeds): 330 hot pixels against 1102, the crop's mean -0.32%. The
// bounds: at most half the hot pixels, the crop's mean within 1%. Training keeping the light its paths' twins own as
// well (counted twice) reads +4.75%, with 1073 hot pixels.
constexpr double kCausticPathsCropMean = 0.01;

TEST_CASE("Caustic cells at paths' ends take the clumps out of glass's reflections") {
    static constexpr VkExtent2D kSize{.width = 1280, .height = 720};
    static constexpr float kRadiansPerDegree = std::numbers::pi_v<float> / 180.0F;
    static constexpr float kClumpRatio = 3.0F;
    static constexpr int kMedianRadius = 7;
    static constexpr uint32_t kX0 = 450;
    static constexpr uint32_t kY0 = 450;
    static constexpr uint32_t kX1 = 750;
    static constexpr uint32_t kY1 = 665;
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("glass_room");
        const renderer::Camera camera{
            .viewToWorld = mulAffine(makeTranslation({1.72F, 1.59F, 1.07F}),
                                     mulAffine(makeRotation({0.0F, 1.0F, 0.0F}, 81.6F * kRadiansPerDegree),
                                               makeRotation({1.0F, 0.0F, 0.0F}, -19.0F * kRadiansPerDegree))),
            .verticalFov = 60.0F * std::numbers::pi_v<float> / 180.0F};
        struct Score {
            size_t hot = 0;
            double mean = 0.0;
        };
        // The caustic cells are compared with the glass's first reflection read from the cache, where the clumps show:
        // gathering its light (decision 0251) takes them out with the cells on or off.
        const uint32_t gathered = renderer::RealtimeSettings{}.glassGatherCandidates;
        const auto score = [&](bool paths, uint32_t seed, uint32_t gather = 0) {
            RestirRunner runner(gpu, package, kSize);
            std::mt19937 random(seed);
            LightImages last;
            renderer::RealtimeSettings settings{.seed = seed, .causticCachePaths = paths};
            settings.glassGatherCandidates = gather;
            runner.readImages(false);
            runner.render(camera, settings, 64, random, last);
            runner.readImages(true);
            runner.render(camera, settings, 1, random, last, true, true);
            const auto at = [&](uint32_t x, uint32_t y) {
                const float4& c = last.litMean[(size_t{y} * kSize.width) + x];
                return (0.2126 * c.x) + (0.7152 * c.y) + (0.0722 * c.z);
            };
            Score result;
            std::vector<float> window;
            for (uint32_t y = kY0; y < kY1; ++y) {
                for (uint32_t x = kX0; x < kX1; ++x) {
                    window.clear();
                    for (int dy = -kMedianRadius; dy <= kMedianRadius; ++dy) {
                        for (int dx = -kMedianRadius; dx <= kMedianRadius; ++dx) {
                            window.push_back(static_cast<float>(at(x + dx, y + dy)));
                        }
                    }
                    const auto middle = window.begin() + static_cast<std::ptrdiff_t>(window.size() / 2);
                    std::ranges::nth_element(window, middle);
                    const double value = at(x, y);
                    result.hot += value > kClumpRatio * *middle ? 1U : 0U;
                    result.mean += value;
                }
            }
            result.mean /= double{kX1 - kX0} * double{kY1 - kY0};
            return result;
        };
        Score with;
        Score without;
        Score byDefault;
        for (uint32_t seed = 0; seed < 4; ++seed) {
            const Score on = score(true, seed);
            const Score off = score(false, seed);
            byDefault.hot += score(true, seed, gathered).hot;
            MESSAGE(std::format("seed {}: {} hot pixels with the caustic cells at paths' ends, {} without; the crop's "
                                "mean {:+.2f}%",
                                seed, on.hot, off.hot, 100.0 * (on.mean / off.mean - 1.0)));
            with.hot += on.hot;
            with.mean += on.mean;
            without.hot += off.hot;
            without.mean += off.mean;
        }
        MESSAGE(std::format("four seeds: {} hot pixels against {}, the crop's mean {:+.2f}%", with.hot, without.hot,
                            100.0 * (with.mean / without.mean - 1.0)));
        MESSAGE(std::format("four seeds, the default settings: {} hot pixels", byDefault.hot));
        CHECK(2 * with.hot < without.hot);
        CHECK(2 * byDefault.hot < without.hot);
        CHECK(std::abs((with.mean / without.mean) - 1.0) < kCausticPathsCropMean);
    });
}

// The Backrooms' metal room at the recorded view (2026-11-09; run by name once cook_backrooms has written the package):
// a cube, a sphere, and Suzanne, metallic, roughness 0.004 to 0.227 (GGX α at most 0.05: near-mirrors). Their indirect
// light against the reference's, by region mean and by 32 x 32 block, with the unbiased mode's blocks for the noise
// alone. Cache cells seen through the reflections showed as blotches; decision 0115's rule ends no path in the cache at
// a vertex the camera sees through near-mirror bounces.
TEST_CASE("Backrooms: the metal room's reflections against the reference (measurement)" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        static constexpr float kRadiansPerDegree = std::numbers::pi_v<float> / 180.0F;
        const scene::Package package = loadCooked("backrooms");
        renderer::Camera camera = packageCamera(package);
        camera.viewToWorld = mulAffine(makeTranslation({-17.21F, 1.48F, 7.19F}),
                                       mulAffine(makeRotation({0.0F, 1.0F, 0.0F}, 627.5F * kRadiansPerDegree),
                                                 makeRotation({1.0F, 0.0F, 0.0F}, -16.0F * kRadiansPerDegree)));
        const std::vector<float4> reference = referenceIndirect(gpu, package, camera, kCacheTestSize, 1024);
        const std::vector<float4> ours = realtimeIndirect(
            gpu, package, camera, kCacheTestSize, {.indirectResolution = renderer::IndirectResolution::Full}, 64, 256);
        const std::vector<float4> unbiased = realtimeIndirect(gpu, package, camera, kCacheTestSize,
                                                              {.indirectBounces = renderer::kMaxIndirectBounces,
                                                               .indirectResolution = renderer::IndirectResolution::Full,
                                                               .radianceCache = false},
                                                              0, 256);
        // The objects' boxes at 640 x 360 (a third of the 1920 x 1080 view they were read from).
        const auto box = [](uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
            std::vector<size_t> pixels;
            for (uint32_t y = y0; y < y1; ++y) {
                for (uint32_t x = x0; x < x1; ++x) {
                    pixels.push_back((size_t{y} * kCacheTestSize.width) + x);
                }
            }
            return pixels;
        };
        const std::array regions{std::pair{"cube", box(500, 113, 633, 273)}, std::pair{"sphere", box(7, 100, 100, 253)},
                                 std::pair{"suzanne", box(240, 167, 387, 273)},
                                 std::pair{"the wall (control)", box(133, 13, 433, 167)}};
        for (const auto& [name, pixels] : regions) {
            MESSAGE(std::format("{}: ours {:+.2f}%, the unbiased mode {:+.2f}%", name,
                                100.0 * relativeDifference(ours, reference, pixels),
                                100.0 * relativeDifference(unbiased, reference, pixels)));
        }
        const auto [blockMean, blockWorst] = blockDifferences(ours, reference, kCacheTestSize);
        const auto [noiseMean, noiseWorst] = blockDifferences(unbiased, reference, kCacheTestSize);
        MESSAGE(std::format("blocks: ours {:.2f}% on average, {:.2f}% at worst; the unbiased mode {:.2f}% and {:.2f}%",
                            100.0 * blockMean, 100.0 * blockWorst, 100.0 * noiseMean, 100.0 * noiseWorst));
    });
}

// Where the fireflies of decision 0115's extra bounce are born (the recorded view of the metal cube's top, 2026-11-10,
// at 1920 x 1080): one frame's raw specular indirect light (8c's output, before ReSTIR GI and the denoiser) over the
// cube's top, whole and with one of the path's terms alone (RealtimeSettings::indirectTerms). Per configuration, over
// 8 frames: the mean, the share of pixels above 8 and 64 times the region's median with the share of the light they
// carry, and the brightest pixel in medians.
TEST_CASE("metal cube: the sharp reflections' fireflies by the path's term (measurement)" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        static constexpr float kRadiansPerDegree = std::numbers::pi_v<float> / 180.0F;
        static constexpr VkExtent2D kSize{.width = 1920, .height = 1080};
        static constexpr uint32_t kFrames = 8;
        const scene::Package package = loadCooked("backrooms");
        renderer::Camera camera = packageCamera(package);
        camera.viewToWorld = mulAffine(makeTranslation({-14.48F, 1.78F, 8.80F}),
                                       mulAffine(makeRotation({0.0F, 1.0F, 0.0F}, -131.3F * kRadiansPerDegree),
                                                 makeRotation({1.0F, 0.0F, 0.0F}, -49.8F * kRadiansPerDegree)));
        struct Split {
            const char* name = nullptr;
            bool sharp = true;
            uint32_t terms = VCPT_INDIRECT_TERM_ALL;
        };
        constexpr std::array kSplits = {
            Split{.name = "sharp reflections off", .sharp = false},
            Split{.name = "sharp reflections on"},
            Split{.name = "  the bounce hit's light sample", .terms = VCPT_INDIRECT_TERM_FIRST_LIGHT},
            Split{.name = "  later light samples", .terms = VCPT_INDIRECT_TERM_LATER_LIGHT},
            Split{.name = "  a cache read at the bounce hit", .terms = VCPT_INDIRECT_TERM_FIRST_CACHE},
            Split{.name = "  a cache read later", .terms = VCPT_INDIRECT_TERM_LATER_CACHE},
            Split{.name = "  emission hits", .terms = VCPT_INDIRECT_TERM_EMISSION},
        };
        double wholeMedian = 0.0; // sharp reflections on, every term: the terms' pixels are scored against it
        for (const Split& split : kSplits) {
            RestirRunner runner(gpu, package, kSize);
            std::mt19937 random(79);
            LightImages last;
            const renderer::RealtimeSettings settings =
                layerComparable({.indirectTerms = split.terms,
                                 .indirectResolution = renderer::IndirectResolution::Full,
                                 .cacheSharpReflections = split.sharp});
            runner.render(camera, settings, 128, random, last);
            double mean = 0.0;
            double over8 = 0.0;
            double over64 = 0.0;
            double light8 = 0.0;
            double light64 = 0.0;
            double brightest = 0.0;
            double medians = 0.0;
            for (uint32_t frame = 0; frame < kFrames; ++frame) {
                runner.render(camera, settings, 1, random, last, true, true);
                std::vector<float> values;
                values.reserve(size_t{1000} * 600);
                for (uint32_t y = 300; y < 900; ++y) {
                    for (uint32_t x = 500; x < 1500; ++x) {
                        const float4& v = last.indirectSpecular[(size_t{y} * kSize.width) + x];
                        values.push_back(luminance(float3{v.x, v.y, v.z}));
                    }
                }
                std::vector<float> sorted = values;
                const auto middle = sorted.begin() + static_cast<std::ptrdiff_t>(sorted.size() / 2);
                std::ranges::nth_element(sorted, middle);
                const double median = split.terms == VCPT_INDIRECT_TERM_ALL ? double{*middle} : wholeMedian;
                medians += double{*middle};
                double sum = 0.0;
                for (const float value : values) {
                    sum += value;
                    over8 += value > 8.0 * median ? 1.0 : 0.0;
                    over64 += value > 64.0 * median ? 1.0 : 0.0;
                    light8 += value > 8.0 * median ? value : 0.0;
                    light64 += value > 64.0 * median ? value : 0.0;
                    brightest = std::max(brightest, value / std::max(median, 1e-20));
                }
                mean += sum;
            }
            const double count = static_cast<double>(kFrames) * 1000.0 * 600.0;
            if (split.sharp && split.terms == VCPT_INDIRECT_TERM_ALL) {
                wholeMedian = medians / kFrames;
            }
            MESSAGE(std::format("{}: mean {:.4f}, median {:.4f}; over 8 medians {:.3f}% of pixels with {:.1f}% of the "
                                "light, over 64 {:.4f}% with {:.1f}%; brightest {:.0f} medians",
                                split.name, mean / count, medians / kFrames, 100.0 * over8 / count,
                                100.0 * light8 / std::max(mean, 1e-20), 100.0 * over64 / count,
                                100.0 * light64 / std::max(mean, 1e-20), brightest));
        }
    });
}

// Decision 0054's glossy rule on the bias test's scenes (640 x 360): where the indirect path may end in the cache, from
// α 0 (rule A: any vertex but a near-mirror) to 0.3 (rule B, the default), glossier vertices not counting against the
// bounce limit, and rule C (0.3, every vertex counting); by image mean and 32 x 32 blocks against the reference.
TEST_CASE("the cache's glossy termination rules on the bias test's scenes (measurement)" * doctest::skip()) {
    struct Rule {
        const char* name = nullptr;
        float alpha = 0.0F;
        bool glossyFree = false;
    };
    constexpr std::array kRules = {
        Rule{.name = "rule A (alpha 0)", .alpha = 0.0F, .glossyFree = false},
        Rule{.name = "alpha 0.1, glossy free", .alpha = 0.1F, .glossyFree = true},
        Rule{.name = "alpha 0.2, glossy free", .alpha = 0.2F, .glossyFree = true},
        Rule{.name = "rule B (alpha 0.3, glossy free)", .alpha = 0.3F, .glossyFree = true},
        Rule{.name = "rule C (alpha 0.3, every vertex counting)", .alpha = 0.3F, .glossyFree = false},
    };
    runGpuTest([&](GpuContext& gpu) {
        for (const char* scene : {"cornell_box", "many_lights", "mirror_corridor", "thin_wall"}) {
            const scene::Package package = loadCooked(scene);
            const renderer::Camera camera = packageCamera(package);
            const std::vector<float4> reference = referenceIndirect(gpu, package, camera, kCacheTestSize, 256);
            for (const Rule& rule : kRules) {
                const std::vector<float4> ours =
                    realtimeIndirect(gpu, package, camera, kCacheTestSize,
                                     {.indirectResolution = renderer::IndirectResolution::Full,
                                      .cacheTerminationAlpha = rule.alpha,
                                      .cacheGlossyVerticesFree = rule.glossyFree},
                                     64, 256);
                const auto [blockMean, blockWorst] = blockDifferences(ours, reference, kCacheTestSize);
                MESSAGE(std::format("{}, {}: image mean {:+.2f}%, blocks {:.2f}% on average, {:.2f}% at worst", scene,
                                    rule.name, 100.0 * relativeDifference(ours, reference), 100.0 * blockMean,
                                    100.0 * blockWorst));
            }
        }
    });
}

// The thin wall (GPU test 4): the floor strip just in front of the partition, whose cells a leak would fill with the
// light of the far side's floor (lit by the strip 2 cm away), within the bias the cache shows elsewhere in the room,
// with the cache off (the unbiased mode) and on. The control is a strip of the same floor further back.
TEST_CASE("the radiance cache doesn't leak through the thin wall") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("thin_wall");
        const renderer::Camera camera = packageCamera(package);
        constexpr VkExtent2D kSize{.width = 1280, .height = 720};
        std::vector<size_t> front;
        std::vector<size_t> control;
        for (uint32_t y = 0; y < kSize.height; ++y) {
            for (uint32_t x = 0; x < kSize.width; ++x) {
                const Ray ray = cameraRay(camera.viewToWorld, camera.verticalFov, {kSize.width, kSize.height},
                                          {static_cast<float>(x) + 0.5F, static_cast<float>(y) + 0.5F});
                if (!(ray.direction.y < 0.0F)) {
                    continue;
                }
                const float t = -ray.origin.y / ray.direction.y;
                const float3 hit = ray.origin + (t * ray.direction);
                if (std::abs(hit.x) > 0.6F) {
                    continue;
                }
                if (hit.z >= 0.45F && hit.z < 0.495F) {
                    front.push_back((size_t{y} * kSize.width) + x);
                } else if (hit.z >= 0.25F && hit.z < 0.35F) {
                    control.push_back((size_t{y} * kSize.width) + x);
                }
            }
        }
        REQUIRE(front.size() > 1000);
        REQUIRE(control.size() > 1000);
        const std::vector<float4> reference = referenceIndirect(gpu, package, camera, kSize, 256);
        for (const bool cache : {false, true}) {
            renderer::RealtimeSettings settings{.indirectResolution = renderer::IndirectResolution::Full,
                                                .radianceCache = cache};
            if (!cache) {
                settings.indirectBounces = renderer::kMaxIndirectBounces;
            }
            const std::vector<float4> ours = realtimeIndirect(gpu, package, camera, kSize, settings, 64, 128);
            const double frontDifference = relativeDifference(ours, reference, front);
            const double controlDifference = relativeDifference(ours, reference, control);
            MESSAGE(
                std::format("cache {}: in front of the partition {:+.2f}%, further back {:+.2f}% ({} and {} pixels)",
                            cache, 100.0 * frontDifference, 100.0 * controlDifference, front.size(), control.size()));
            CAPTURE(cache);
            CHECK(std::abs(frontDifference - controlDifference) < kCacheLeakBound);
            CHECK(std::abs(frontDifference) < kCacheBiasMean);
        }
    });
}

// The Backrooms' dark room behind the slit (decision 0161; run by name once cook_backrooms has written the package): a
// room lit only through a narrow slit, seen from inside at the end of the recorded walk. Training paths that left their
// primary hit toward the camera filled the cells it sees with grazing views of the slit's light, and self-training
// compounded that: the walls beside the slit read 1.6 times the reference, 1.17 with full paths. Training from a
// cosine-distributed view, the cache's light there matches the reference, with self-training or without.
TEST_CASE("dark room: the radiance cache trains to the light behind the Backrooms' slit" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        static constexpr float kRadiansPerDegree = std::numbers::pi_v<float> / 180.0F;
        static constexpr VkExtent2D kSize{.width = 1920, .height = 1080};
        const scene::Package package = loadCooked("backrooms");
        renderer::Camera camera = packageCamera(package);
        camera.viewToWorld = mulAffine(makeTranslation({3.36F, 1.13F, 5.05F}),
                                       mulAffine(makeRotation({0.0F, 1.0F, 0.0F}, 359.8F * kRadiansPerDegree),
                                                 makeRotation({1.0F, 0.0F, 0.0F}, -1.8F * kRadiansPerDegree)));
        // Pixel rectangles, x0, y0, x1, y1: the back wall either side of the slit, and the floor beside the light's
        // fan near the wall, both lit only by bounces.
        struct Region {
            const char* name;
            std::array<uint32_t, 4> box;
        };
        const std::array regions{Region{.name = "walls", .box = {840, 450, 935, 660}},
                                 Region{.name = "walls", .box = {985, 450, 1080, 660}},
                                 Region{.name = "floor", .box = {780, 676, 880, 700}},
                                 Region{.name = "floor", .box = {1060, 676, 1160, 700}}};
        const auto pixels = [&](const char* name) {
            std::vector<size_t> list;
            for (const Region& region : regions) {
                if (std::string_view{region.name} != name) {
                    continue;
                }
                for (uint32_t y = region.box[1]; y < region.box[3]; ++y) {
                    for (uint32_t x = region.box[0]; x < region.box[2]; ++x) {
                        list.push_back((size_t{y} * kSize.width) + x);
                    }
                }
            }
            return list;
        };
        const std::vector<size_t> walls = pixels("walls");
        const std::vector<size_t> floor = pixels("floor");
        const std::vector<float4> reference = referenceIndirect(gpu, package, camera, kSize, 1024);
        const auto measure = [&](const char* name, renderer::RealtimeSettings settings) {
            settings.indirectResolution = renderer::IndirectResolution::Full;
            const std::vector<float4> ours = realtimeIndirect(gpu, package, camera, kSize, settings, 64, 128);
            const double wallRatio = 1.0 + relativeDifference(ours, reference, walls);
            const double floorRatio = 1.0 + relativeDifference(ours, reference, floor);
            MESSAGE(std::format("{}: walls {:.3f}, floor {:.3f} of the reference", name, wallRatio, floorRatio));
            return std::pair{wallRatio, floorRatio};
        };
        const auto [walls1, floor1] = measure("default", {});
        const auto [walls0, floor0] = measure("full training paths", {.cacheSelfTraining = 0.0F});
        measure("training toward the camera", {.cacheTrainingRandomView = false});
        CHECK(std::abs(walls1 - 1.0) < 0.1);
        CHECK(std::abs(floor1 - 1.0) < 0.1);
        CHECK(std::abs(walls1 - walls0) < 0.05);
        CHECK(std::abs(floor1 - floor0) < 0.05);
    });
}

namespace {

// The indirect light around a light change (M7 step 7; the design note's GPU test 5): light_groups at the cache tests'
// size, a light (its left group, or a package of lights) switched off at `schedule.off` and back on at `schedule.on`,
// `runs` independent runs (each from an empty cache, history carried from frame to frame), every frame's indirect layer
// averaged over the runs. Each frame is compared with the cache's own steady state for its lighting (the mean of many
// frames with the same settings), so the measure is the lag alone, not the cache's bias (decision 0054 measures that):
// the image mean's relative difference, and the mean |relative difference| of 32 x 32 pixel blocks with light.
struct SettlingSchedule {
    uint32_t off = 64;
    uint32_t on = 128;
    uint32_t frames = 192;
};

struct SettlingCurve {
    std::vector<double> mean;   // per frame; NaN where the steady state is black
    std::vector<double> blocks; // per frame
    // The same differences as fractions of the lit steady state's, for a change that leaves no light at all.
    std::vector<double> meanOfLit;
    std::vector<double> blocksOfLit;
};

// Where a settling measurement runs: light_groups from its own camera, or packages from a given camera.
struct SettlingScene {
    std::vector<const char*> packages = {"light_groups"};
    std::optional<renderer::Camera> camera;
};

// Per 32 x 32 block, the sum of luminance (blocks in row order), and the image's.
struct BlockSums {
    std::vector<double> blocks;
    double image = 0.0;
};

BlockSums blockSums(const std::vector<float4>& image, VkExtent2D size) {
    constexpr uint32_t kSettlingBlock = 32;
    const uint32_t columns = size.width / kSettlingBlock;
    BlockSums sums;
    sums.blocks.assign(size_t{columns} * (size.height / kSettlingBlock), 0.0);
    for (uint32_t y = 0; y < (size.height / kSettlingBlock) * kSettlingBlock; ++y) {
        for (uint32_t x = 0; x < columns * kSettlingBlock; ++x) {
            const float4& v = image[(size_t{y} * size.width) + x];
            const double l = luminance(float3{v.x, v.y, v.z});
            sums.blocks[(size_t{y / kSettlingBlock} * columns) + (x / kSettlingBlock)] += l;
            sums.image += l;
        }
    }
    return sums;
}

// The light change test's runs and bounds (decision 0055: measured with 4 runs at 640 x 360, then a margin).
constexpr uint32_t kSettlingTestRuns = 4;
constexpr double kSettlingFirstFrame = 0.02; // 0.15 before 8c declined stale entries (decision 0055)
constexpr double kSettlingAfterFour = 0.02;
constexpr double kSettlingAfterEight = 0.015;

// How a settling measurement switches the light, before every frame: on or off (a no-op when it already is).
using LightSwitch = std::function<void(scene::GpuScene&, bool)>;

void setLeftGroup(scene::GpuScene& scene, bool on) {
    const float value = on ? 1.0F : 0.0F;
    requireOk(scene.setLightGroup("left", float3{value, value, value}));
}

// A package of lights (the streamed lamp in light_groups' room, say), loaded when on, unloaded when off.
LightSwitch streamPackage(const char* name) {
    auto lamp = std::make_shared<scene::Package>(loadCooked(name));
    auto id = std::make_shared<std::optional<scene::PackageId>>();
    return [lamp, id, name](scene::GpuScene& scene, bool on) {
        if (on && !id->has_value()) {
            *id = requireOk(scene.addPackage(*lamp, {.name = name}));
        } else if (!on && id->has_value()) {
            CHECK(scene.removePackage(**id));
            id->reset();
        }
    };
}

SettlingCurve measureSettling(GpuContext& gpu, const renderer::RealtimeSettings& settings, uint32_t runs,
                              SettlingSchedule schedule, const LightSwitch& setLight, const SettlingScene& where = {}) {
    const scene::Package package = loadCooked(where.packages.front());
    const renderer::Camera camera = where.camera ? *where.camera : packageCamera(package);
    const VkExtent2D size = kCacheTestSize;
    RestirRunner runner(gpu, package, size);
    for (size_t p = 1; p < where.packages.size(); ++p) {
        requireOk(runner.scene().addPackage(loadCooked(where.packages[p])));
    }
    // The steady states: on (0) and off (1), each the mean of 256 frames after 64 that fill the cache.
    std::array<BlockSums, 2> steady;
    for (const bool on : {true, false}) {
        setLight(runner.scene(), on);
        std::mt19937 random(83);
        LightImages last;
        renderer::RealtimeSettings steadySettings = settings;
        steadySettings.seed = 5000;
        runner.render(camera, steadySettings, 64, random, last);
        runner.render(camera, steadySettings, 256, random, last, true, true);
        steady[on ? 0 : 1] = blockSums(last.indirectMean, size);
    }
    std::vector<BlockSums> frames(schedule.frames);
    for (uint32_t run = 0; run < runs; ++run) {
        renderer::RealtimeSettings runSettings = settings;
        runSettings.seed = run;
        std::mt19937 random(run);
        LightImages last;
        for (uint32_t frame = 0; frame < schedule.frames; ++frame) {
            setLight(runner.scene(), frame < schedule.off || frame >= schedule.on);
            runner.render(camera, runSettings, 1, random, last, true, frame > 0);
            const BlockSums sums = blockSums(last.indirectMean, size);
            BlockSums& total = frames[frame];
            total.blocks.resize(sums.blocks.size(), 0.0);
            for (size_t b = 0; b < sums.blocks.size(); ++b) {
                total.blocks[b] += sums.blocks[b];
            }
            total.image += sums.image;
        }
    }
    CHECK(runner.finiteReports().empty());
    SettlingCurve curve;
    const BlockSums& litState = steady[0];
    const double litBlockMean = litState.image / static_cast<double>(litState.blocks.size());
    for (uint32_t frame = 0; frame < schedule.frames; ++frame) {
        const BlockSums& reference = steady[frame < schedule.off || frame >= schedule.on ? 0 : 1];
        const BlockSums& ours = frames[frame];
        curve.mean.push_back(reference.image > 0.0 ? (ours.image / runs / reference.image) - 1.0 : std::nan(""));
        curve.meanOfLit.push_back(((ours.image / runs) - reference.image) / litState.image);
        const double blockMean = reference.image / static_cast<double>(reference.blocks.size());
        double sum = 0.0;
        double sumOfLit = 0.0;
        size_t lit = 0;
        size_t litBlocks = 0;
        for (size_t b = 0; b < reference.blocks.size(); ++b) {
            if (litState.blocks[b] >= 0.1 * litBlockMean) {
                sumOfLit += std::abs((ours.blocks[b] / runs) - reference.blocks[b]) / litState.blocks[b];
                ++litBlocks;
            }
            if (!(reference.blocks[b] >= 0.1 * blockMean) || reference.blocks[b] <= 0.0) {
                continue; // too dark to judge a ratio
            }
            sum += std::abs((ours.blocks[b] / runs / reference.blocks[b]) - 1.0);
            ++lit;
        }
        curve.blocks.push_back(lit > 0 ? sum / static_cast<double>(lit) : 0.0);
        curve.blocksOfLit.push_back(litBlocks > 0 ? sumOfLit / static_cast<double>(litBlocks) : 0.0);
    }
    return curve;
}

// Frames after `event` until the block error comes within 1.5 times the level it settles to (the mean of the
// segment's last 8 frames), and the curve at a few frames after it.
std::string describeSettling(const SettlingCurve& curve, uint32_t event, uint32_t end) {
    double settled = 0.0;
    for (uint32_t f = end - 8; f < end; ++f) {
        settled += curve.blocks[f] / 8.0;
    }
    uint32_t settling = 0;
    while (event + settling < end && curve.blocks[event + settling] > 1.5 * settled) {
        ++settling;
    }
    std::string text = std::format("settles in {} frames (blocks {:.2f}% at the end);", settling, 100.0 * settled);
    for (const uint32_t after : {0U, 1U, 2U, 4U, 8U, 16U, 32U}) {
        if (event + after < end) {
            text += std::format(" +{}: mean {:+.1f}%, blocks {:.1f}%;", after, 100.0 * curve.mean[event + after],
                                100.0 * curve.blocks[event + after]);
        }
    }
    return text;
}

// The light change tests' bounds at the switch off and the switch on.
void checkSettling(const SettlingCurve& curve, SettlingSchedule schedule) {
    for (const uint32_t event : {schedule.off, schedule.on}) {
        CAPTURE(event);
        MESSAGE(std::format("{}: {}", event == schedule.off ? "off" : "on",
                            describeSettling(curve, event, event == schedule.off ? schedule.on : schedule.frames)));
        CHECK(std::abs(curve.mean[event]) < kSettlingFirstFrame);
        CHECK(std::abs(curve.mean[event + 4]) < kSettlingAfterFour);
        CHECK(curve.blocks[event + 8] < kSettlingAfterEight);
    }
}

} // namespace

// The settling of the indirect light after a light group switches off and on, with the light change cut and without it
// (M7 step 7).
TEST_CASE("the indirect light's settling after a light change (measurement)" * doctest::skip()) {
    struct Configuration {
        const char* name;
        renderer::RealtimeSettings settings;
    };
    // The light change cut off: a cap no history reaches.
    constexpr uint32_t kNoCut = 1U << 20;
    const auto configure = [](uint32_t lightChange) {
        return renderer::RealtimeSettings{.indirectResolution = renderer::IndirectResolution::Full,
                                          .cacheLightChangeHistory = lightChange};
    };
    const std::vector<Configuration> configurations = {
        {.name = "no light change cut", .settings = configure(kNoCut)},
        {.name = "light change cut (0, the default)", .settings = configure(0)},
        {.name = "light change cut (1)", .settings = configure(1)},
    };
    runGpuTest([&](GpuContext& gpu) {
        for (const Configuration& configuration : configurations) {
            const auto start = std::chrono::steady_clock::now();
            const SettlingSchedule schedule;
            const SettlingCurve curve = measureSettling(gpu, configuration.settings, 16, schedule, setLeftGroup);
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            MESSAGE(std::format("{} ({:.0f} s): before the change, blocks {:.2f}%", configuration.name, seconds,
                                100.0 * curve.blocks[schedule.off - 1]));
            MESSAGE(std::format("  off at {}: {}", schedule.off, describeSettling(curve, schedule.off, schedule.on)));
            MESSAGE(std::format("  on at {}: {}", schedule.on, describeSettling(curve, schedule.on, schedule.frames)));
        }
    });
}

// The indirect light when lit Sponza's lights stream out and back in (not instant in the app after the package
// records): sponza_lights unloaded at 64 and loaded at 128 in the courtyard, at the cache tests' size (cells get
// 1440p's training per cell), 8 runs. Unloading leaves no light, so the differences are fractions of the lit steady
// state's: the image mean's, and blocks'.
TEST_CASE("the indirect light's settling after lit Sponza's lights stream (measurement)" * doctest::skip()) {
    static constexpr float kRadiansPerDegree = std::numbers::pi_v<float> / 180.0F;
    const SettlingScene courtyard{
        .packages = {"sponza"},
        .camera = renderer::Camera{.viewToWorld =
                                       mulAffine(makeTranslation({-9.0F, 1.5F, 0.4F}),
                                                 mulAffine(makeRotation({0.0F, 1.0F, 0.0F}, -90.0F * kRadiansPerDegree),
                                                           makeRotation({1.0F, 0.0F, 0.0F}, 8.0F * kRadiansPerDegree))),
                                   .verticalFov = 60.0F * kRadiansPerDegree}};
    const NamedSettings configurations = {
        {"defaults", {.indirectResolution = renderer::IndirectResolution::Full}},
        {"no light change cut",
         {.indirectResolution = renderer::IndirectResolution::Full, .cacheLightChangeCut = false}},
        {"no cache", {.indirectResolution = renderer::IndirectResolution::Full, .radianceCache = false}},
    };
    runGpuTest([&](GpuContext& gpu) {
        const SettlingSchedule schedule{.off = 64, .on = 128, .frames = 160};
        for (const auto& [name, settings] : configurations) {
            const auto start = std::chrono::steady_clock::now();
            const SettlingCurve curve =
                measureSettling(gpu, settings, 8, schedule, streamPackage("sponza_lights"), courtyard);
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            for (const uint32_t event : {schedule.off, schedule.on}) {
                std::string text =
                    std::format("{} ({:.0f} s), {}:", name, seconds, event == schedule.off ? "off" : "on");
                for (const uint32_t after : {0U, 1U, 2U, 4U, 8U, 16U, 31U}) {
                    text +=
                        std::format(" +{}: mean {:+.2f}%, blocks {:.2f}%;", after,
                                    100.0 * curve.meanOfLit[event + after], 100.0 * curve.blocksOfLit[event + after]);
                }
                MESSAGE(text);
            }
            MESSAGE(std::format("  before: blocks {:.2f}%", 100.0 * curve.blocksOfLit[schedule.off - 1]));
        }
    });
}

// The cache follows a light group switched off and on (M7 step 7; the design note's GPU test 5): entries trained near
// the change drop their history, as do those whose first sample since comes later, so the indirect light comes within
// the noise of its new steady state in a few frames, where the 32-frame window alone took about 70 (decision 0055).
// A shorter schedule and 4 runs; bounds from the measured values with a margin.
TEST_CASE("the radiance cache follows a light group switched off and on") {
    runGpuTest([](GpuContext& gpu) {
        const SettlingSchedule schedule{.off = 32, .on = 64, .frames = 80};
        const SettlingCurve curve = measureSettling(gpu, {.indirectResolution = renderer::IndirectResolution::Full},
                                                    kSettlingTestRuns, schedule, setLeftGroup);
        checkSettling(curve, schedule);
    });
}

// The same for a package of lights streaming out and back in (M7): the streamed lamp leaves light_groups' room at 32
// and comes back at 64. The package set's change lists its emitters as group changes, at their power while present,
// so the cache cuts as for a light group, and the bounds are that test's.
TEST_CASE("the radiance cache follows a package of lights unloaded and loaded again") {
    runGpuTest([](GpuContext& gpu) {
        const SettlingSchedule schedule{.off = 32, .on = 64, .frames = 80};
        const SettlingCurve curve = measureSettling(gpu, {.indirectResolution = renderer::IndirectResolution::Full},
                                                    kSettlingTestRuns, schedule, streamPackage("streamed_lamp"));
        checkSettling(curve, schedule);
    });
}

// The cache near moving emitters (M7 step 7): moving_lights' clip played at 60 frames a second from 0.1 s (an emissive
// cube on an animated node and a skinned emissive bar, whose influence is anywhere), at the cache tests' size, against
// the cache's steady state with the clip held at the checked frames' times (no cut, so it converges), by the runs'
// mean (lag: the image mean and 32 x 32 blocks) and by one frame's relative MSE averaged over the runs (lag and
// noise), for the moving-light history cap from none to 0, and without the cache.
TEST_CASE("the indirect light near moving emitters (measurement)" * doctest::skip()) {
    constexpr uint32_t kNoCut = 1U << 20;
    constexpr uint32_t kMovingRuns = 8;
    constexpr uint32_t kMovingFrames = 48;
    constexpr std::array<uint32_t, 3> kMovingChecked = {16, 32, 47};
    const auto timeOf = [](uint32_t frame) {
        return 0.1F + (static_cast<float>(frame) / 60.0F);
    };
    struct Configuration {
        const char* name;
        renderer::RealtimeSettings settings;
    };
    const auto withCap = [](uint32_t cap) {
        return renderer::RealtimeSettings{.indirectResolution = renderer::IndirectResolution::Full,
                                          .cacheMovingLightHistory = cap};
    };
    const std::vector<Configuration> configurations = {
        {.name = "no cut", .settings = withCap(kNoCut)},
        {.name = "cap 4", .settings = withCap(4)},
        {.name = "cap 1 (default)", .settings = withCap(1)},
        {.name = "cap 0", .settings = withCap(0)},
        {.name = "no cache",
         .settings = {.indirectResolution = renderer::IndirectResolution::Full, .radianceCache = false}},
    };
    runGpuTest([&](GpuContext& gpu) {
        const scene::Package package = loadCooked("moving_lights");
        const renderer::Camera camera = packageCamera(package);
        const VkExtent2D size = kCacheTestSize;
        const size_t pixels = size_t{size.width} * size.height;
        RestirRunner runner(gpu, package, size);
        const scene::PackageId id = runner.scene().packages().front();
        std::vector<std::vector<float4>> converged;
        for (const uint32_t frame : kMovingChecked) {
            runner.scene().setAnimation(id, {.clip = 0, .time = timeOf(frame)});
            std::mt19937 random(91);
            LightImages last;
            const renderer::RealtimeSettings settings = withCap(kNoCut);
            runner.render(camera, settings, 64, random, last);
            runner.render(camera, settings, 256, random, last, true, true);
            converged.push_back(last.indirectMean);
        }
        for (const Configuration& configuration : configurations) {
            std::vector<std::vector<double>> sums(kMovingChecked.size(), std::vector<double>(pixels, 0.0));
            std::vector<double> squaredErrors(kMovingChecked.size(), 0.0);
            for (uint32_t run = 0; run < kMovingRuns; ++run) {
                renderer::RealtimeSettings settings = configuration.settings;
                settings.seed = run;
                std::mt19937 random(run);
                LightImages last;
                for (uint32_t frame = 0; frame < kMovingFrames; ++frame) {
                    runner.scene().setAnimation(id, {.clip = 0, .time = timeOf(frame)});
                    runner.render(camera, settings, 1, random, last, true, frame > 0);
                    const auto checked = std::ranges::find(kMovingChecked, frame);
                    if (checked == kMovingChecked.end()) {
                        continue;
                    }
                    const auto c = static_cast<size_t>(checked - kMovingChecked.begin());
                    for (size_t i = 0; i < pixels; ++i) {
                        const float4& v = last.indirectMean[i];
                        const float4& r = converged[c][i];
                        const double l = luminance(float3{v.x, v.y, v.z});
                        const double reference = luminance(float3{r.x, r.y, r.z});
                        sums[c][i] += l;
                        squaredErrors[c] += (l - reference) * (l - reference);
                    }
                }
            }
            CHECK(runner.finiteReports().empty());
            std::string text = configuration.name;
            for (size_t c = 0; c < kMovingChecked.size(); ++c) {
                std::vector<float4> mean(pixels);
                double referenceSquares = 0.0;
                for (size_t i = 0; i < pixels; ++i) {
                    const auto l = static_cast<float>(sums[c][i] / kMovingRuns);
                    mean[i] = float4{l, l, l, 0.0F};
                    const float4& r = converged[c][i];
                    const double reference = luminance(float3{r.x, r.y, r.z});
                    referenceSquares += reference * reference;
                }
                std::vector<float4> reference(pixels);
                for (size_t i = 0; i < pixels; ++i) {
                    const float4& r = converged[c][i];
                    const float l = luminance(float3{r.x, r.y, r.z});
                    reference[i] = float4{l, l, l, 0.0F};
                }
                const auto [blockMean, blockWorst] = blockDifferences(mean, reference, size);
                text += std::format("; frame {}: mean {:+.1f}%, blocks {:.1f}% (worst {:.1f}%), a frame's relative MSE "
                                    "{:.3f}",
                                    kMovingChecked[c], 100.0 * relativeDifference(mean, reference), 100.0 * blockMean,
                                    100.0 * blockWorst, squaredErrors[c] / kMovingRuns / referenceSquares);
            }
            MESSAGE(text);
        }
    });
}
