// ReSTIR DI (the design notes, steps 4 to 6): the real-time mode's direct light must converge to the
// reference's direct layer, with the initial candidates alone and with temporal and spatial reuse, compared block by
// block as RestirRunner.h describes.

#include "GpuContext.h"
#include "GpuKernels.h"
#include "ReferenceRunner.h"
#include "RestirRunner.h"
#include "common/Statistics.h"
#include "core/Math.h"
#include "core/Reservoir.h"
#include "graph/RenderGraph.h"
#include "renderer/BlueNoise.h"
#include "renderer/BsdfTables.h"
#include "renderer/FiniteCheck.h"
#include "renderer/RealtimeFrame.h"
#include "renderer/Reference.h"
#include "renderer/SceneViews.h"
#include "rhi/CommandList.h"
#include "rhi/FrameScheduler.h"
#include "rhi/ResourceManager.h"
#include "scene/GpuScene.h"
#include "scene/Package.h"
#include "shared/TestStructs.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <functional>
#include <map>
#include <memory>
#include <numbers>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace vcpt;
using vcpt::test::GpuContext;
using vcpt::test::loadCooked;
using vcpt::test::packageCamera;
using vcpt::test::requireOk;
using vcpt::test::runGpuTest;
using namespace vcpt::test; // RestirRunner.h's runner, constants and comparisons

// The initial candidates alone (8 light candidates from the light grid plus the BSDF candidate, no reuse). With the
// grazing strip's light in 31 x 31 pieces a triangle too (the design notes): the BSDF
// candidate then stores its hit within the piece it found, and the reference keeps the light whole. The strip is 3 m
// long and close to the floor, so a point stored in the wrong place shows; on the Cornell box's small light it
// didn't.
TEST_CASE("ReSTIR's initial candidates converge to the reference's direct light") {
    runGpuTest([](GpuContext& gpu) {
        std::vector<Configuration> configurations =
            directLightScenes({.temporalReuse = false, .spatialReuse = false}, "");
        configurations.push_back({.scene = "grazing_emitter",
                                  .name = "grazing_emitter",
                                  .settings = {.temporalReuse = false, .spatialReuse = false}});
        configurations.push_back({.scene = "grazing_emitter",
                                  .name = "grazing_emitter, the light in pieces",
                                  .settings = {.temporalReuse = false, .spatialReuse = false},
                                  .emitterPieceSize = 0.1F});
        for (const Configuration& configuration : configurations) {
            compareWithReference(gpu, configuration);
        }
    });
}

// Temporal reuse with ray-traced bias correction, unbiased in a still scene (the design notes, step 6):
// each run's frames reuse the last frame's reservoirs, M capped at 20 times the candidates', and the result still
// converges to the reference on every scene.
TEST_CASE("ReSTIR with temporal reuse converges to the reference's direct light") {
    runGpuTest([](GpuContext& gpu) {
        for (const Configuration& configuration : directLightScenes(
                 {.biasCorrection = renderer::BiasCorrection::RayTraced, .spatialReuse = false}, ", temporal")) {
            compareWithReference(gpu, configuration);
        }
    });
}

// Spatial reuse after temporal reuse, both with ray-traced bias correction (the unbiased mode,
// the design notes, step 7): pairwise MIS over three neighbors with visibility from each, so every scene
// still converges to the reference; and on the Cornell box spatial reuse of the candidates alone, five neighbors, and
// adaptive counts (step 10). The camera is still, so with adaptive counts a pixel settles after a few frames and takes
// no neighbors: the other configurations fix the count for every pixel, so spatial reuse runs throughout.
TEST_CASE("ReSTIR with spatial reuse converges to the reference's direct light") {
    runGpuTest([](GpuContext& gpu) {
        std::vector<Configuration> configurations =
            directLightScenes({.biasCorrection = renderer::BiasCorrection::RayTraced,
                               .spatialNeighbors = 3,
                               .spatialNeighborsLongHistory = 3,
                               .spatialNeighborsSettled = 3,
                               .spatialBiasCorrection = renderer::BiasCorrection::RayTraced},
                              ", temporal and spatial");
        configurations.push_back({.scene = "cornell_box",
                                  .name = "cornell_box, spatial reuse of the candidates",
                                  .settings = {.temporalReuse = false}});
        configurations.push_back(
            {.scene = "cornell_box",
             .name = "cornell_box, temporal and spatial, five neighbors",
             .settings = {.spatialNeighbors = 5, .spatialNeighborsLongHistory = 5, .spatialNeighborsSettled = 5}});
        // FAST blue noise (M6 step 11) in 7a's and 7c's decisions must leave the estimate unbiased.
        for (const char* scene : {"cornell_box", "tiny_emitter", "many_lights"}) {
            configurations.push_back({.scene = scene,
                                      .name = std::string(scene) + ", temporal and spatial, FAST product",
                                      .settings = {.sampling = renderer::Sampling::FastProduct}});
        }
        configurations.push_back({.scene = "cornell_box",
                                  .name = "cornell_box, temporal and spatial, FAST separate",
                                  .settings = {.sampling = renderer::Sampling::FastSeparate}});
        configurations.push_back({.scene = "grazing_emitter",
                                  .name = "grazing_emitter, temporal and spatial, the light in pieces",
                                  .emitterPieceSize = 0.1F});
        configurations.push_back({.scene = "cornell_box",
                                  .name = "cornell_box, temporal and spatial, adaptive counts",
                                  .settings = {.spatialNeighbors = 5,
                                               .spatialNeighborsLongHistory = 3,
                                               .spatialNeighborsSettled = 0,
                                               .spatialLongHistory = 4}});
        for (const Configuration& configuration : configurations) {
            compareWithReference(gpu, configuration);
        }
    });
}

// Checkerboard ReSTIR (step 10; decision 0043) always on: 7a to 7d on half the pixels, the resolve filling the rest
// from their neighbors' demodulated light. The resolve is a spatial filter, so it isn't unbiased per block: it blurs
// light across an edge within a plane (a spotlight's rim, a tiny emitter's falloff). Its measured bias bounds it
// instead (decision 0043): the image's mean within kCheckerboardMeanTolerance of the reference's and no block past
// kCheckerboardWorstBlock standard errors (measured: means within 0.12%, worst blocks 4.2 to 13.8; the runs are seeded,
// so they repeat exactly). Deliberate breakages: a resolve that leaves the inactive field black fails every scene by
// about 50%; one that averages across surfaces (no plane test) fails the Cornell box (worst block 19.2) and
// tiny_emitter (mean -0.40%). The bounds were measured with the quality preset's neighbor counts, so the test keeps
// them (decision 0144): spotlight's mean reads +0.243% with them (1.2 standard errors) and +0.260% with balanced's
// (1.5), within noise of each other, the second past the bound. The checkerboard is set after the preset, which turns
// it off (decision 0148).
TEST_CASE("ReSTIR's checkerboard stays within its measured spatial bias") {
    static constexpr double kCheckerboardMeanTolerance = 0.0025;
    static constexpr double kCheckerboardWorstBlock = 16.0;
    runGpuTest([](GpuContext& gpu) {
        for (const char* scene : {"cornell_box", "spotlight", "tiny_emitter", "light_groups"}) {
            BlockComparison comparison;
            renderer::RealtimeSettings settings;
            renderer::applyPreset(settings, renderer::Preset::Quality);
            settings.checkerboard = renderer::Checkerboard::Always;
            compareWithReference(gpu,
                                 {.scene = scene, .name = std::string(scene) + ", checkerboard", .settings = settings},
                                 false, kRuns, &comparison);
            CAPTURE(scene);
            CHECK(std::abs(comparison.meanDifference) <= kCheckerboardMeanTolerance);
            CHECK(comparison.worst <= kCheckerboardWorstBlock);
        }
    });
}

// A measurement, not a check (run it by name): the bias of spatial reuse's cheaper corrections, unshadowed pairwise MIS
// and 1/M, as each scene's image mean against the reference's, with 64 runs a side (decision 0035), with visibility
// reuse and without it (step 10: Bitterli et al. 2020, §4.4, trace the cheaper corrections' darkening to dropping
// samples occluded at one pixel while the unshadowed targets still credit that pixel with them).
TEST_CASE("ReSTIR's spatial bias corrections (measurement)" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        for (const renderer::BiasCorrection correction :
             {renderer::BiasCorrection::Unshadowed, renderer::BiasCorrection::None,
              renderer::BiasCorrection::RayTraced}) {
            const std::string name = renderer::kBiasCorrectionNames[static_cast<size_t>(correction)];
            for (const bool visibilityReuse : {true, false}) {
                for (const Configuration& configuration :
                     directLightScenes({.visibilityReuse = visibilityReuse, .spatialBiasCorrection = correction},
                                       ", spatial " + name + (visibilityReuse ? "" : ", no visibility reuse"))) {
                    compareWithReference(gpu, configuration, false, 64);
                }
            }
        }
    });
}

// A measurement, not a check (run it by name; it needs the cooked Sponza): one frame's error in lit Sponza's courtyard
// and gallery with each stage of reuse, what the denoiser will see (decision 0035). The converged image is the mean of
// 2048 frames of the candidates alone (unbiased, and independent from frame to frame); each configuration then runs 32
// frames of history and is measured over the next 32, each frame's relative MSE against it, pixel centers throughout
// so only the lighting varies. Frame-to-frame variance would mislead here: reuse correlates frames, and a pixel whose
// history holds on to one sample barely changes while its error stays.
TEST_CASE("ReSTIR's reuse error in lit Sponza (measurement)" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kSize{.width = 640, .height = 360};
        constexpr uint32_t kConverged = 2048;
        constexpr uint32_t kWarmup = 32;
        constexpr uint32_t kFrames = 32;
        static constexpr float kRadiansPerDegree = std::numbers::pi_v<float> / 180.0F;
        const auto view = [&](float3 position, float yaw, float pitch) {
            return renderer::Camera{
                .viewToWorld = mulAffine(makeTranslation(position),
                                         mulAffine(makeRotation({0.0F, 1.0F, 0.0F}, yaw * kRadiansPerDegree),
                                                   makeRotation({1.0F, 0.0F, 0.0F}, pitch * kRadiansPerDegree))),
                .verticalFov = 60.0F * kRadiansPerDegree};
        };
        const std::array views = {std::pair{"courtyard", view({-9.0F, 1.5F, 0.4F}, -90.0F, 8.0F)},
                                  std::pair{"gallery", view({-1.42F, 4.98F, 2.86F}, 90.0F, 3.0F)}};
        RestirRunner runner(gpu, loadCooked("sponza"), kSize);
        requireOk(runner.scene().addPackage(loadCooked("sponza_lights")));
        using renderer::BiasCorrection;
        const renderer::RealtimeSettings candidates{.temporalReuse = false, .spatialReuse = false};
        const std::vector<std::pair<std::string, renderer::RealtimeSettings>> configurations = {
            {"candidates", candidates},
            {"temporal", {.spatialReuse = false}},
            {"spatial, no temporal", {.temporalReuse = false}},
            {"temporal, spatial (defaults)", {}},
            {"temporal, spatial, adaptive 5 / 3 / 0 below 4 frames",
             {.spatialNeighbors = 5,
              .spatialNeighborsLongHistory = 3,
              .spatialNeighborsSettled = 0,
              .spatialLongHistory = 4}},
            {"temporal, spatial unshadowed", {.spatialBiasCorrection = BiasCorrection::Unshadowed}},
            {"temporal, spatial 1/M", {.spatialBiasCorrection = BiasCorrection::None}},
            {"temporal unshadowed, spatial unshadowed",
             {.biasCorrection = BiasCorrection::Unshadowed, .spatialBiasCorrection = BiasCorrection::Unshadowed}},
            {"temporal, spatial, no visibility reuse", {.visibilityReuse = false}},
            {"temporal, spatial unshadowed, no visibility reuse",
             {.visibilityReuse = false, .spatialBiasCorrection = BiasCorrection::Unshadowed}},
            {"temporal unshadowed, spatial unshadowed, no visibility reuse",
             {.biasCorrection = BiasCorrection::Unshadowed,
              .visibilityReuse = false,
              .spatialBiasCorrection = BiasCorrection::Unshadowed}},
            {"temporal, spatial 1/M, no visibility reuse",
             {.visibilityReuse = false, .spatialBiasCorrection = BiasCorrection::None}},
            {"temporal, spatial, 1 neighbor",
             {.spatialNeighbors = 1, .spatialNeighborsLongHistory = 1, .spatialNeighborsSettled = 1}},
            {"temporal, spatial, 2 neighbors",
             {.spatialNeighbors = 2, .spatialNeighborsLongHistory = 2, .spatialNeighborsSettled = 2}},
            {"temporal, spatial, 5 neighbors",
             {.spatialNeighbors = 5, .spatialNeighborsLongHistory = 5, .spatialNeighborsSettled = 5}},
        };
        const auto luminance = [](const float4& pixel) {
            return (0.2126 * pixel.x) + (0.7152 * pixel.y) + (0.0722 * pixel.z);
        };
        for (const auto& [viewName, camera] : views) {
            std::mt19937 random(1);
            LightImages last;
            const std::vector<float4> converged = runner.render(camera, candidates, kConverged, random, last, false);
            double squares = 0.0;
            double total = 0.0;
            for (const float4& pixel : converged) {
                squares += luminance(pixel) * luminance(pixel);
                total += luminance(pixel);
            }
            for (const auto& [name, settings] : configurations) {
                runner.render(camera, settings, kWarmup, random, last, false);
                double error = 0.0;
                double mean = 0.0;
                for (uint32_t frame = 0; frame < kFrames; ++frame) {
                    runner.render(camera, settings, 1, random, last, false, true);
                    for (size_t i = 0; i < converged.size(); ++i) {
                        const double difference = luminance(last.direct[i]) - luminance(converged[i]);
                        error += difference * difference;
                        mean += luminance(last.direct[i]);
                    }
                }
                MESSAGE(std::format("{}, {}: relative MSE of one frame {:.4f}, mean {:+.2f}%", viewName, name,
                                    error / (squares * kFrames), 100.0 * ((mean / kFrames) - total) / total));
            }
        }
    });
}

// A measurement, not a check (run it by name; it needs the cooked Sponza): how blotchy and how flickery one frame's
// direct light is in lit Sponza with full reuse, still and with the camera moving (2 cm and 0.25 degrees a frame).
// Per-pixel error can't see structure: the light grid shares a cell's light samples among all its pixels, so their
// errors move together, as cell-sized blotches that change every frame, while each pixel's own error stays the same.
// Means over 16 x 16 pixel tiles let independent pixel noise average out and keep correlated noise: the tiles' relative
// MSE against the converged image (blotches), and the tiles' relative mean squared change from one frame to the next
// (flicker; moving, it includes the image's own change, the same for every configuration). For independent pixel
// noise the tile MSE is about 1/256 of the per-pixel one; the "correlation" column gives tile MSE x 256 / pixel MSE, 1
// for independent noise and up to 256 for noise shared by a whole tile. The converged images are the light BVH's
// candidates alone, without the grid: 1024 frames still, 256 per pose moving.
TEST_CASE("ReSTIR's blotches in lit Sponza (measurement)" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kSize{.width = 640, .height = 360};
        constexpr uint32_t kTile = 16;
        constexpr uint32_t kTilesX = kSize.width / kTile;
        constexpr uint32_t kTilesY = kSize.height / kTile;
        constexpr uint32_t kWarmup = 32;
        static constexpr float kRadiansPerDegree = std::numbers::pi_v<float> / 180.0F;
        struct Path {
            const char* name = "";
            float3 start;
            float yaw = 0.0F;
            float pitch = 0.0F;
            float3 step;
        };
        const std::array paths = {Path{.name = "courtyard",
                                       .start = {-9.0F, 1.5F, 0.4F},
                                       .yaw = -90.0F,
                                       .pitch = 8.0F,
                                       .step = {0.0F, 0.0F, 0.02F}},
                                  Path{.name = "gallery",
                                       .start = {-1.42F, 4.98F, 2.86F},
                                       .yaw = 90.0F,
                                       .pitch = 3.0F,
                                       .step = {0.0F, 0.0F, -0.02F}}};
        const auto pose = [&](const Path& path, uint32_t frame, bool moving) {
            const float t = moving ? static_cast<float>(frame) : 0.0F;
            return renderer::Camera{
                .viewToWorld =
                    mulAffine(makeTranslation(path.start + (path.step * t)),
                              mulAffine(makeRotation({0.0F, 1.0F, 0.0F}, (path.yaw + (0.25F * t)) * kRadiansPerDegree),
                                        makeRotation({1.0F, 0.0F, 0.0F}, path.pitch * kRadiansPerDegree))),
                .verticalFov = 60.0F * kRadiansPerDegree};
        };
        RestirRunner runner(gpu, loadCooked("sponza"), kSize);
        requireOk(runner.scene().addPackage(loadCooked("sponza_lights")));
        const renderer::RealtimeSettings converging{.lightGrid = false, .temporalReuse = false, .spatialReuse = false};
        const std::vector<std::pair<std::string, renderer::RealtimeSettings>> configurations = {
            {"candidates, grid", {.temporalReuse = false, .spatialReuse = false}},
            {"candidates, grid unjittered", {.lightGridJitter = 0.0F, .temporalReuse = false, .spatialReuse = false}},
            {"candidates, no grid", converging},
            {"reuse, grid", {}},
            {"reuse, grid unjittered, 32 slots", {.lightGridSlots = 32, .lightGridJitter = 0.0F}},
            {"reuse, grid jittered 1, 128 slots", {.lightGridSlots = 128, .lightGridJitter = 1.0F}},
            {"reuse, grid jittered 2, 128 slots", {.lightGridSlots = 128, .lightGridJitter = 2.0F}},
            {"reuse, grid jittered 1, 256 slots", {.lightGridSlots = 256, .lightGridJitter = 1.0F}},
            {"reuse, grid jittered 2, 256 slots", {.lightGridSlots = 256, .lightGridJitter = 2.0F}},
            {"reuse, no grid", {.lightGrid = false}},
            {"reuse, FAST product", {.sampling = renderer::Sampling::FastProduct}},
            {"reuse, FAST separate", {.sampling = renderer::Sampling::FastSeparate}},
        };
        const auto luminance = [](const float4& pixel) {
            return (0.2126 * pixel.x) + (0.7152 * pixel.y) + (0.0722 * pixel.z);
        };
        const auto tileMeans = [&](const std::vector<float4>& image) {
            std::vector<double> tiles(size_t{kTilesX} * kTilesY, 0.0);
            for (uint32_t y = 0; y < kTilesY * kTile; ++y) {
                for (uint32_t x = 0; x < kTilesX * kTile; ++x) {
                    tiles[((y / kTile) * kTilesX) + (x / kTile)] +=
                        luminance(image[(size_t{y} * kSize.width) + x]) / (kTile * kTile);
                }
            }
            return tiles;
        };
        for (const bool moving : {false, true}) {
            const uint32_t frames = moving ? 16 : 32;
            const uint32_t convergedFrames = moving ? 256 : 1024;
            for (const Path& path : paths) {
                std::mt19937 random(1);
                LightImages last;
                // One converged image per measured pose (one for all, still).
                std::vector<std::vector<float4>> converged;
                std::vector<std::vector<double>> convergedTiles;
                double squares = 0.0;
                double tileSquares = 0.0;
                for (uint32_t frame = 0; frame < frames; ++frame) {
                    if (frame == 0 || moving) {
                        converged.push_back(runner.render(pose(path, kWarmup + frame, moving), converging,
                                                          convergedFrames, random, last, false));
                        convergedTiles.push_back(tileMeans(converged.back()));
                    }
                    for (const float4& pixel : converged.back()) {
                        squares += luminance(pixel) * luminance(pixel);
                    }
                    for (const double tile : convergedTiles.back()) {
                        tileSquares += tile * tile;
                    }
                }
                for (const auto& [name, settings] : configurations) {
                    runner.render(pose(path, 0, moving), settings, 1, random, last, false);
                    for (uint32_t frame = 1; frame < kWarmup; ++frame) {
                        runner.render(pose(path, frame, moving), settings, 1, random, last, false, true);
                    }
                    std::vector<double> previous = tileMeans(last.direct);
                    double error = 0.0;
                    double tileError = 0.0;
                    double flicker = 0.0;
                    for (uint32_t frame = 0; frame < frames; ++frame) {
                        runner.render(pose(path, kWarmup + frame, moving), settings, 1, random, last, false, true);
                        const size_t index = moving ? frame : 0;
                        for (size_t i = 0; i < last.direct.size(); ++i) {
                            const double difference = luminance(last.direct[i]) - luminance(converged[index][i]);
                            error += difference * difference;
                        }
                        const std::vector<double> tiles = tileMeans(last.direct);
                        for (size_t t = 0; t < tiles.size(); ++t) {
                            const double difference = tiles[t] - convergedTiles[index][t];
                            tileError += difference * difference;
                            flicker += (tiles[t] - previous[t]) * (tiles[t] - previous[t]);
                        }
                        previous = tiles;
                    }
                    const double pixelMse = error / squares;
                    const double tileMse = tileError / tileSquares;
                    MESSAGE(std::format("{} {}, {}: pixel MSE {:.4f}, tile MSE {:.5f} (correlation {:.1f}), tile "
                                        "flicker {:.5f}",
                                        moving ? "moving" : "still", path.name, name, pixelMse, tileMse,
                                        tileMse * kTile * kTile / pixelMse, flicker / tileSquares));
                }
            }
        }
    });
}

// A measurement, not a check (run it by name; it needs the cooked Sponza): the same error with the camera moving
// through the courtyard and the gallery (2 cm and 0.25 degrees a frame), where history is lost to disocclusion and has
// to follow the motion. Each measured frame's converged image is the mean of 512 frames of the candidates alone at its
// pose.
TEST_CASE("ReSTIR's reuse error in moving lit Sponza (measurement)" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kSize{.width = 640, .height = 360};
        constexpr uint32_t kConverged = 256;
        constexpr uint32_t kWarmup = 32;
        constexpr uint32_t kFrames = 16;
        static constexpr float kRadiansPerDegree = std::numbers::pi_v<float> / 180.0F;
        const auto view = [&](float3 position, float yaw, float pitch) {
            return renderer::Camera{
                .viewToWorld = mulAffine(makeTranslation(position),
                                         mulAffine(makeRotation({0.0F, 1.0F, 0.0F}, yaw * kRadiansPerDegree),
                                                   makeRotation({1.0F, 0.0F, 0.0F}, pitch * kRadiansPerDegree))),
                .verticalFov = 60.0F * kRadiansPerDegree};
        };
        struct Path {
            const char* name = "";
            float3 start;
            float yaw = 0.0F;
            float pitch = 0.0F;
            float3 step;
        };
        const std::array paths = {Path{.name = "courtyard",
                                       .start = {-9.0F, 1.5F, 0.4F},
                                       .yaw = -90.0F,
                                       .pitch = 8.0F,
                                       .step = {0.0F, 0.0F, 0.02F}},
                                  Path{.name = "gallery",
                                       .start = {-1.42F, 4.98F, 2.86F},
                                       .yaw = 90.0F,
                                       .pitch = 3.0F,
                                       .step = {0.0F, 0.0F, -0.02F}}};
        const auto pose = [&](const Path& path, uint32_t frame) {
            const auto t = static_cast<float>(frame);
            return view(path.start + (path.step * t), path.yaw + (0.25F * t), path.pitch);
        };
        RestirRunner runner(gpu, loadCooked("sponza"), kSize);
        requireOk(runner.scene().addPackage(loadCooked("sponza_lights")));
        using renderer::BiasCorrection;
        const renderer::RealtimeSettings candidates{.temporalReuse = false, .spatialReuse = false};
        const std::vector<std::pair<std::string, renderer::RealtimeSettings>> configurations = {
            {"candidates", candidates},
            {"temporal", {.spatialReuse = false}},
            {"spatial, no temporal", {.temporalReuse = false}},
            {"temporal, spatial (defaults)", {}},
            {"temporal, spatial, adaptive 5 / 3 / 0 below 4 frames",
             {.spatialNeighbors = 5,
              .spatialNeighborsLongHistory = 3,
              .spatialNeighborsSettled = 0,
              .spatialLongHistory = 4}},
            {"temporal, spatial unshadowed", {.spatialBiasCorrection = BiasCorrection::Unshadowed}},
            {"temporal, spatial, 1 neighbor",
             {.spatialNeighbors = 1, .spatialNeighborsLongHistory = 1, .spatialNeighborsSettled = 1}},
            {"temporal, spatial, 2 neighbors",
             {.spatialNeighbors = 2, .spatialNeighborsLongHistory = 2, .spatialNeighborsSettled = 2}},
            {"temporal, spatial, 5 neighbors",
             {.spatialNeighbors = 5, .spatialNeighborsLongHistory = 5, .spatialNeighborsSettled = 5}},
        };
        const auto luminance = [](const float4& pixel) {
            return (0.2126 * pixel.x) + (0.7152 * pixel.y) + (0.0722 * pixel.z);
        };
        for (const Path& path : paths) {
            std::mt19937 random(1);
            LightImages last;
            std::vector<std::vector<float4>> converged;
            double squares = 0.0;
            for (uint32_t frame = 0; frame < kFrames; ++frame) {
                converged.push_back(
                    runner.render(pose(path, kWarmup + frame), candidates, kConverged, random, last, false));
                for (const float4& pixel : converged.back()) {
                    squares += luminance(pixel) * luminance(pixel);
                }
            }
            for (const auto& [name, settings] : configurations) {
                runner.render(pose(path, 0), settings, 1, random, last, false);
                for (uint32_t frame = 1; frame < kWarmup; ++frame) {
                    runner.render(pose(path, frame), settings, 1, random, last, false, true);
                }
                double error = 0.0;
                double mean = 0.0;
                double total = 0.0;
                for (uint32_t frame = 0; frame < kFrames; ++frame) {
                    runner.render(pose(path, kWarmup + frame), settings, 1, random, last, false, true);
                    for (size_t i = 0; i < last.direct.size(); ++i) {
                        const double difference = luminance(last.direct[i]) - luminance(converged[frame][i]);
                        error += difference * difference;
                        mean += luminance(last.direct[i]);
                        total += luminance(converged[frame][i]);
                    }
                }
                MESSAGE(std::format("moving {}, {}: relative MSE of one frame {:.4f}, mean {:+.2f}%", path.name, name,
                                    error / squares, 100.0 * (mean - total) / total));
            }
        }
    });
}

namespace {

// A camera path for the as-seen measurements: a start, and a step and a turn per frame (none: a still view).
struct SeenPath {
    std::string name;
    float3 position;
    float yaw = 0.0F;
    float pitch = 0.0F;
    float3 step;
    float turn = 0.0F;
};

// One frame's error as the image is seen, for each configuration, along each path (decision 0042): displayed RMSE (the
// lit view's display before the post pass: exposure 1 and sRGB, clamped to [0, 1]; kept, so the figures in decisions
// 0042 to 0057 still compare, decision 0059); the same after a 3 x 3 binomial blur of both images (a stand-in for
// a spatial filter); the RMSE of 16 x 16 tiles' displayed means (noise neighboring pixels share, which reads as
// blotches, decision 0044); the share of lit pixels shown black; linear relative MSE; and the share of lit pixels whose
// final sample (emitter and barycentrics) is the one its right or lower neighbor holds: independent sampling all but
// never repeats a sample exactly, so this counts copied reservoirs; and of those copies along a row (a column), the
// share continued by the pixel below (to the right): copies lined up, which pixels reading one history along the edges
// of whole-pixel reprojection offsets leave (step 12: the grid seen moving forward), against about the copy rate for
// copies scattered at random. Converged images of the candidates alone (2048 frames still, 256 per pose moving), three
// seeds, 32 frames of warm-up and 16 measured.
void measureAsSeen(GpuContext& gpu, std::span<const SeenPath> paths,
                   std::span<const std::pair<std::string, renderer::RealtimeSettings>> configurations) {
    constexpr VkExtent2D kSize{.width = 640, .height = 360};
    constexpr uint32_t kWarmup = 32;
    constexpr uint32_t kFrames = 16;
    constexpr double kLitDisplay = 0.02;
    constexpr size_t kTile = 16;
    static constexpr float kRadiansPerDegree = std::numbers::pi_v<float> / 180.0F;
    const auto view = [&](float3 position, float yaw, float pitch) {
        return renderer::Camera{.viewToWorld =
                                    mulAffine(makeTranslation(position),
                                              mulAffine(makeRotation({0.0F, 1.0F, 0.0F}, yaw * kRadiansPerDegree),
                                                        makeRotation({1.0F, 0.0F, 0.0F}, pitch * kRadiansPerDegree))),
                                .verticalFov = 60.0F * kRadiansPerDegree};
    };
    RestirRunner runner(gpu, loadCooked("sponza"), kSize);
    requireOk(runner.scene().addPackage(loadCooked("sponza_lights")));
    const double exposure = renderer::exposureFromEv100(renderer::kNeutralEv100);
    // The lit view's encoding before the post pass (linearToSrgb(saturate(x * exposure))), averaged over the channels.
    const auto display = [&](const float4& pixel) {
        double sum = 0.0;
        for (const float channel : {pixel.x, pixel.y, pixel.z}) {
            const double x = std::clamp(static_cast<double>(channel) * exposure, 0.0, 1.0);
            sum += x <= 0.0031308 ? 12.92 * x : (1.055 * std::pow(x, 1.0 / 2.4)) - 0.055;
        }
        return sum / 3.0;
    };
    const auto luminance = [](const float4& pixel) {
        return (0.2126 * pixel.x) + (0.7152 * pixel.y) + (0.0722 * pixel.z);
    };
    const auto sameSample = [](const Reservoir& a, const Reservoir& b) {
        return a.valid && b.valid && a.emitter == b.emitter && a.barycentrics.x == b.barycentrics.x &&
               a.barycentrics.y == b.barycentrics.y;
    };
    const renderer::RealtimeSettings candidates{.temporalReuse = false, .spatialReuse = false};
    for (const SeenPath& path : paths) {
        const bool moving = path.step != float3{0.0F, 0.0F, 0.0F} || path.turn != 0.0F;
        const auto pose = [&](uint32_t frame) {
            const auto t = static_cast<float>(frame);
            return view(path.position + (path.step * t), path.yaw + (path.turn * t), path.pitch);
        };
        std::mt19937 random(1);
        LightImages last;
        std::vector<std::vector<float4>> converged;
        double squares = 0.0;
        for (uint32_t frame = 0; frame < kFrames; ++frame) {
            if (moving || frame == 0) {
                converged.push_back(
                    runner.render(pose(kWarmup + frame), candidates, moving ? 256 : 2048, random, last, false));
            } else {
                converged.push_back(converged.front());
            }
            for (const float4& pixel : converged.back()) {
                squares += luminance(pixel) * luminance(pixel);
            }
        }
        for (const auto& [configuration, base] : configurations) {
            double linear = 0.0;
            double displayed = 0.0;
            double black = 0.0;
            double lit = 0.0;
            double copied = 0.0;
            double copies = 0.0; // copies of the right neighbor's sample (a row) or the lower one's (a column)
            double lined = 0.0;  // and of those, the ones the next row (column) continues
            double tiles = 0.0;  // the squared error of 16 x 16 tiles' displayed means, summed over tiles
            double tileCount = 0.0;
            double filtered = 0.0; // the squared error after a 3 x 3 binomial blur of both, summed over pixels
            double filteredCount = 0.0;
            for (const uint32_t seed : {1U, 2U, 3U}) {
                renderer::RealtimeSettings settings = base;
                settings.seed = seed;
                runner.render(pose(0), settings, 1, random, last, false);
                for (uint32_t frame = 1; frame < kWarmup; ++frame) {
                    runner.render(pose(frame), settings, 1, random, last, false, true);
                }
                for (uint32_t frame = 0; frame < kFrames; ++frame) {
                    runner.render(pose(kWarmup + frame), settings, 1, random, last, false, true);
                    std::vector<double> tileError((kSize.width / kTile) * (kSize.height / kTile), 0.0);
                    std::vector<uint8_t> copiesRight(last.direct.size(), 0);
                    std::vector<uint8_t> copiesBelow(last.direct.size(), 0);
                    std::vector<double> shownImage(last.direct.size());
                    std::vector<double> truthImage(last.direct.size());
                    for (size_t i = 0; i < last.direct.size(); ++i) {
                        const size_t x = i % kSize.width;
                        const size_t y = i / kSize.width;
                        const double shown = display(last.direct[i]);
                        const double truth = display(converged[frame][i]);
                        shownImage[i] = shown;
                        truthImage[i] = truth;
                        if (x / kTile < kSize.width / kTile && y / kTile < kSize.height / kTile) {
                            tileError[((y / kTile) * (kSize.width / kTile)) + (x / kTile)] += shown - truth;
                        }
                        const double difference = luminance(last.direct[i]) - luminance(converged[frame][i]);
                        linear += difference * difference;
                        displayed += (shown - truth) * (shown - truth);
                        if (truth > kLitDisplay) {
                            lit += 1.0;
                            black += shown <= 0.0 ? 1.0 : 0.0;
                            const bool right =
                                x + 1 < kSize.width && sameSample(last.reservoirs[i], last.reservoirs[i + 1]);
                            const bool below = y + 1 < kSize.height &&
                                               sameSample(last.reservoirs[i], last.reservoirs[i + kSize.width]);
                            copied += right || below ? 1.0 : 0.0;
                            copiesRight[i] = right ? 1 : 0;
                            copiesBelow[i] = below ? 1 : 0;
                        }
                    }
                    for (size_t i = 0; i < last.direct.size(); ++i) {
                        const size_t x = i % kSize.width;
                        const size_t y = i / kSize.width;
                        if (copiesRight[i] != 0 && y + 1 < kSize.height) {
                            copies += 1.0;
                            lined += copiesRight[i + kSize.width] != 0 ? 1.0 : 0.0;
                        }
                        if (copiesBelow[i] != 0 && x + 1 < kSize.width) {
                            copies += 1.0;
                            lined += copiesBelow[i + 1] != 0 ? 1.0 : 0.0;
                        }
                    }
                    for (uint32_t y = 1; y + 1 < kSize.height; ++y) {
                        for (uint32_t x = 1; x + 1 < kSize.width; ++x) {
                            double difference = 0.0;
                            for (int dy = -1; dy <= 1; ++dy) {
                                for (int dx = -1; dx <= 1; ++dx) {
                                    const double weight = (dx == 0 ? 2.0 : 1.0) * (dy == 0 ? 2.0 : 1.0) / 16.0;
                                    const size_t j = (size_t(int(y) + dy) * kSize.width) + size_t(int(x) + dx);
                                    difference += weight * (shownImage[j] - truthImage[j]);
                                }
                            }
                            filtered += difference * difference;
                            filteredCount += 1.0;
                        }
                    }
                    for (const double sum : tileError) {
                        const double mean = sum / (kTile * kTile);
                        tiles += mean * mean;
                        tileCount += 1.0;
                    }
                }
            }
            const double samples = 3.0 * kFrames * static_cast<double>(last.direct.size());
            MESSAGE(std::format("{}, {}: displayed RMSE {:.4f}, after a 3 x 3 blur {:.4f}, 16 x 16 tiles {:.4f}, "
                                "black where lit {:.2f}%, a neighbor's sample {:.2f}% ({:.0f}% lined up), linear "
                                "relative MSE {:.4f}",
                                path.name, configuration, std::sqrt(displayed / samples),
                                std::sqrt(filtered / filteredCount), std::sqrt(tiles / tileCount), 100.0 * black / lit,
                                100.0 * copied / lit, copies > 0.0 ? 100.0 * lined / copies : 0.0,
                                linear / (3.0 * squares)));
        }
    }
}

} // namespace

// A measurement, not a check (run it by name; it needs the cooked Sponza): spatial reuse's adaptive neighbor counts
// (step 10) and the other step 10 and 11 settings, scored as the image is seen (measureAsSeen). One frame's linear
// relative MSE weighs bright areas and barely notices a black pixel in a dim one, which on screen is the most visible
// defect (temporal reuse alone measured 3.4 times lower than spatial reuse yet looked far noisier, with many black
// pixels). Lit Sponza's courtyard and gallery, still and moving (2 cm and 0.25 degrees a frame). Counts are short /
// long / settled history.
TEST_CASE("ReSTIR's adaptive neighbor counts as seen (measurement)" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        const auto counts = [](uint32_t shortHistory, uint32_t longHistory, uint32_t settled, uint32_t frames) {
            return renderer::RealtimeSettings{.spatialNeighbors = shortHistory,
                                              .spatialNeighborsLongHistory = longHistory,
                                              .spatialNeighborsSettled = settled,
                                              .spatialLongHistory = frames};
        };
        const std::vector<std::pair<std::string, renderer::RealtimeSettings>> configurations = {
            {"temporal only", {.spatialReuse = false}},
            {"3 / 3 / 3", counts(3, 3, 3, 20)},
            {"5 / 5 / 5", counts(5, 5, 5, 20)},
            {"5 / 3 / 0 at 4", counts(5, 3, 0, 4)},
            {"5 / 3 / 0 at 20", counts(5, 3, 0, 20)},
            {"5 / 3 / 1 at 4", counts(5, 3, 1, 4)},
            {"5 / 3 / 1 at 20", counts(5, 3, 1, 20)},
            {"5 / 3 / 2 at 20", counts(5, 3, 2, 20)},
            {"defaults, checkerboard always", {.checkerboard = renderer::Checkerboard::Always}},
            {"defaults, 4 light candidates", {.lightCandidates = 4}},
            {"defaults, 16 light candidates", {.lightCandidates = 16}},
            {"defaults, FAST product", {.sampling = renderer::Sampling::FastProduct}},
            {"defaults, FAST separate", {.sampling = renderer::Sampling::FastSeparate}},
        };
        const std::array paths = {
            SeenPath{.name = "courtyard still", .position = {-9.0F, 1.5F, 0.4F}, .yaw = -90.0F, .pitch = 8.0F},
            SeenPath{.name = "courtyard moving",
                     .position = {-9.0F, 1.5F, 0.4F},
                     .yaw = -90.0F,
                     .pitch = 8.0F,
                     .step = {0.0F, 0.0F, 0.02F},
                     .turn = 0.25F},
            SeenPath{.name = "gallery still", .position = {-1.42F, 4.98F, 2.86F}, .yaw = 90.0F, .pitch = 3.0F},
            SeenPath{.name = "gallery moving",
                     .position = {-1.42F, 4.98F, 2.86F},
                     .yaw = 90.0F,
                     .pitch = 3.0F,
                     .step = {0.0F, 0.0F, -0.02F},
                     .turn = 0.25F},
        };
        measureAsSeen(gpu, paths, configurations);
    });
}

// The near-mirror rules over whole frames (decision 0049; run it by name, it needs the cooked Sponza): the as-seen
// error (measureAsSeen) with one and three BSDF candidates on near-mirrors, and with near-mirrors out of temporal
// reuse, on the usual paths and the recorded plant view, so each rule is weighed everywhere, not only at the leaves'
// highlights: leaving near-mirrors out of temporal reuse helped the brightest highlights and hurt the rest of the
// leaves.
TEST_CASE("ReSTIR's near-mirror rules as seen (measurement)" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        const std::vector<std::pair<std::string, renderer::RealtimeSettings>> configurations = {
            {"1 BSDF candidate on near-mirrors", {.nearMirrorBsdfCandidates = 1}},
            {"3 BSDF candidates on near-mirrors (defaults)", {.nearMirrorBsdfCandidates = 3}},
            {"3 BSDF candidates, near-mirrors out of temporal reuse",
             {.nearMirrorBsdfCandidates = 3, .nearMirrorTemporalReuse = false}},
        };
        const std::array paths = {
            SeenPath{.name = "courtyard still", .position = {-9.0F, 1.5F, 0.4F}, .yaw = -90.0F, .pitch = 8.0F},
            SeenPath{.name = "courtyard moving",
                     .position = {-9.0F, 1.5F, 0.4F},
                     .yaw = -90.0F,
                     .pitch = 8.0F,
                     .step = {0.0F, 0.0F, 0.02F},
                     .turn = 0.25F},
            SeenPath{.name = "gallery still", .position = {-1.42F, 4.98F, 2.86F}, .yaw = 90.0F, .pitch = 3.0F},
            SeenPath{.name = "gallery moving",
                     .position = {-1.42F, 4.98F, 2.86F},
                     .yaw = 90.0F,
                     .pitch = 3.0F,
                     .step = {0.0F, 0.0F, -0.02F},
                     .turn = 0.25F},
            SeenPath{.name = "plants still", .position = {-5.14F, 0.21F, 0.99F}, .yaw = -107.8F, .pitch = -41.0F},
        };
        measureAsSeen(gpu, paths, configurations);
    });
}

// A measurement, not a check (run it by name; it needs the cooked Sponza): temporal reuse while the camera moves
// forward (in bright areas, moving forward with temporal reuse looked as if the lighting were coarse and reapplied in
// triangular chunks without perspective; temporal reuse off, it went away). Moving forward magnifies surfaces, so
// several pixels reproject to one of last frame's and inherit one reservoir; the measurement counts copied samples
// beside the error as seen (measureAsSeen).
TEST_CASE("ReSTIR's temporal reuse moving forward (measurement)" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        const std::vector<std::pair<std::string, renderer::RealtimeSettings>> configurations = {
            {"temporal off", {.temporalReuse = false}},
            {"temporal only", {.spatialReuse = false}},
            {"temporal only, nearest history",
             {.spatialReuse = false, .historySelection = renderer::HistorySelection::Nearest}},
            {"defaults", {}},
            {"defaults, nearest history", {.historySelection = renderer::HistorySelection::Nearest}},
        };
        const std::array paths = {
            SeenPath{.name = "courtyard still", .position = {-9.0F, 1.5F, 0.4F}, .yaw = -90.0F, .pitch = 8.0F},
            SeenPath{.name = "courtyard forward",
                     .position = {-9.0F, 1.5F, 0.4F},
                     .yaw = -90.0F,
                     .pitch = 8.0F,
                     .step = {0.02F, 0.0F, 0.0F}},
            SeenPath{.name = "gallery forward",
                     .position = {-1.42F, 4.98F, 2.86F},
                     .yaw = 90.0F,
                     .pitch = 3.0F,
                     .step = {-0.02F, 0.0F, 0.0F}},
            // A recording: the upper gallery at walking speed, 4.64 m/s at 60 frames a second.
            SeenPath{.name = "gallery walk",
                     .position = {-8.69F, 4.40F, -3.70F},
                     .yaw = -90.6F,
                     .pitch = -0.6F,
                     .step = {0.077F, 0.0F, 0.0F}},
        };
        measureAsSeen(gpu, paths, configurations);
    });
}

// Each strategy alone, and the light strategy by area with one candidate, converge to the same image: the MIS weights
// count each strategy's candidates (N_L p_L + N_B p_B), and the measure conversion holds in both point samplers. So do
// light candidates from the light BVH at each surface (the grid off) and from a coarse grid.
// Glossy highlights after a cut (the bright highlights on the shiny plants in lit Sponza's courtyard fill in over many
// frames in the real-time mode, where the reference shows them at once, and keep flickering, white pixels among black
// ones; temporal reuse off, they're there from the first frame, noisily). Per frame after a cut, over independent runs,
// the highlight pixels (those a converged image shows clipped at white, the pixels chosen from a second, independent
// converged image: chosen from the one they're compared with, its noise selects itself and every fresh estimate reads
// dark), against the converged image:
//   - linear: their mean, as the estimator sees it (below 1 in early frames would be lag, a bias that fades);
//   - shown: their mean exposed and clipped at white, as displayed;
//   - white and black: the shares of them displayed at white, and below 0.2 (black among the white);
//   - flips: the share that went from white to black or back since the frame before (flicker);
//   - RMSE: their per-pixel displayed error.
// Region means alone hide the last three: the first version of this measurement reported only them, at pixel centers,
// while the app jitters each frame's primary ray within its pixel, which on a near-mirror, normal-mapped leaf can move
// the reflection off the lamp a pixel's history sample sits on.
// Subcase "denoised" (M8 step 7, decision 0049's re-measurement after the specular denoiser): the denoiser's output
// instead of ReSTIR's direct light, with the firefly clamp's near-mirror rule and without the clamp.
TEST_CASE("ReSTIR's glossy highlights after a cut (measurement)" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kSize{.width = 320, .height = 180};
        static constexpr uint32_t kConverged = 1024;
        constexpr uint32_t kHighlightRuns = 16;
        constexpr uint32_t kFrames = 64;
        constexpr uint32_t kSteadyFrom = 32; // the steady state's frames, for its averages
        constexpr double kBlack = 0.2;
        static constexpr float kRadiansPerDegree = std::numbers::pi_v<float> / 180.0F;
        // The recorded view: --camera "-5.14,0.21,0.99,-107.8,-41.0".
        const renderer::Camera camera{
            .viewToWorld = mulAffine(makeTranslation({-5.14F, 0.21F, 0.99F}),
                                     mulAffine(makeRotation({0.0F, 1.0F, 0.0F}, -107.8F * kRadiansPerDegree),
                                               makeRotation({1.0F, 0.0F, 0.0F}, -41.0F * kRadiansPerDegree))),
            .verticalFov = 60.0F * kRadiansPerDegree};
        RestirRunner runner(gpu, loadCooked("sponza"), kSize);
        requireOk(runner.scene().addPackage(loadCooked("sponza_lights")));
        const double exposure = renderer::exposureFromEv100(renderer::kNeutralEv100);
        const auto luminance = [](const float4& pixel) {
            return (0.2126 * pixel.x) + (0.7152 * pixel.y) + (0.0722 * pixel.z);
        };
        const auto displayed = [&](const float4& pixel) {
            return (0.2126 * std::min(pixel.x * exposure, 1.0)) + (0.7152 * std::min(pixel.y * exposure, 1.0)) +
                   (0.0722 * std::min(pixel.z * exposure, 1.0));
        };
        // Converged images jittered as the app's frames are (the box filter), without reuse.
        std::mt19937 random(5);
        LightImages last;
        const auto convergedImage = [&](uint32_t seed) {
            return runner.render(
                camera,
                {.seed = seed, .lightGrid = false, .temporalReuse = false, .spatialReuse = false, .indirectBounces = 0},
                kConverged, random, last, true);
        };
        const std::vector<float4> chooser = convergedImage(1);
        const std::vector<float4> converged = convergedImage(2);
        std::vector<size_t> highlights;
        for (size_t i = 0; i < chooser.size(); ++i) {
            if (luminance(chooser[i]) * exposure >= 1.0) {
                highlights.push_back(i);
            }
        }
        REQUIRE(!highlights.empty());
        MESSAGE(std::format("{} highlight pixels of {}", highlights.size(), converged.size()));
        const auto regionMean = [&](const auto& value) {
            double sum = 0.0;
            for (const size_t i : highlights) {
                sum += value(i);
            }
            return sum / static_cast<double>(highlights.size());
        };
        const double convergedLinear = regionMean([&](size_t i) { return luminance(converged[i]); });
        const double convergedShown = regionMean([&](size_t i) { return displayed(converged[i]); });

        static constexpr size_t kLinear = 0;
        static constexpr size_t kShown = 1;
        static constexpr size_t kWhite = 2;
        static constexpr size_t kBlackShare = 3;
        static constexpr size_t kFlips = 4;
        static constexpr size_t kRmse = 5;
        static constexpr size_t kMetrics = 6;
        const auto measure = [&](const char* name, renderer::RealtimeSettings settings, bool jitter,
                                 bool denoised = false) {
            // [frame][metric] sums over runs.
            std::vector<std::array<double, kMetrics>> sums(kFrames, std::array<double, kMetrics>{});
            for (uint32_t run = 0; run < kHighlightRuns; ++run) {
                settings.seed = 100 + run;
                std::vector<float4> previous;
                for (uint32_t frame = 0; frame < kFrames; ++frame) {
                    runner.render(camera, settings, 1, random, last, jitter, frame > 0);
                    const std::vector<float4>& image = denoised ? last.radiance : last.direct;
                    std::array<double, kMetrics>& sum = sums[frame];
                    sum[kLinear] += regionMean([&](size_t i) { return luminance(image[i]); }) / convergedLinear;
                    sum[kShown] += regionMean([&](size_t i) { return displayed(image[i]); }) / convergedShown;
                    sum[kWhite] += regionMean([&](size_t i) { return displayed(image[i]) >= 0.999 ? 1.0 : 0.0; });
                    sum[kBlackShare] += regionMean([&](size_t i) { return displayed(image[i]) < kBlack ? 1.0 : 0.0; });
                    if (!previous.empty()) {
                        sum[kFlips] += regionMean([&](size_t i) {
                            const bool whiteNow = displayed(image[i]) >= 0.999;
                            const bool blackNow = displayed(image[i]) < kBlack;
                            const bool whiteBefore = displayed(previous[i]) >= 0.999;
                            const bool blackBefore = displayed(previous[i]) < kBlack;
                            return (whiteNow && blackBefore) || (blackNow && whiteBefore) ? 1.0 : 0.0;
                        });
                    }
                    sum[kRmse] += std::sqrt(regionMean([&](size_t i) {
                        const double difference = displayed(image[i]) - displayed(converged[i]);
                        return difference * difference;
                    }));
                    previous = image;
                }
            }
            const auto row = [&](const std::string& label, uint32_t first, uint32_t count) {
                std::array<double, kMetrics> mean{};
                for (uint32_t frame = first; frame < first + count; ++frame) {
                    for (size_t m = 0; m < kMetrics; ++m) {
                        mean[m] += sums[frame][m] / (kHighlightRuns * static_cast<double>(count));
                    }
                }
                return std::format("\n  {:>9}: linear {:.3f}, shown {:.3f}, white {:.3f}, black {:.3f}, flips {:.3f}, "
                                   "RMSE {:.3f}",
                                   label, mean[kLinear], mean[kShown], mean[kWhite], mean[kBlackShare], mean[kFlips],
                                   mean[kRmse]);
            };
            std::string table =
                std::format("{}{}{}:", denoised ? "denoised, " : "", name, jitter ? "" : " (pixel centers)");
            for (const uint32_t frame : {0U, 1U, 4U, 9U, 19U}) {
                table += row(std::format("frame {}", frame + 1), frame, 1);
            }
            table += row(std::format("{} to {}", kSteadyFrom + 1, kFrames), kSteadyFrom, kFrames - kSteadyFrom);
            MESSAGE(table);
        };
        SUBCASE("denoised") {
            measure("defaults", {.indirectBounces = 0}, true, true);
            renderer::RealtimeSettings uncut{.indirectBounces = 0};
            uncut.fireflyClampNearMirrors = false;
            measure("near-mirrors uncut by the firefly clamp", uncut, true, true);
            renderer::RealtimeSettings noClamp{.indirectBounces = 0};
            noClamp.fireflyClamp = false;
            measure("no firefly clamp", noClamp, true, true);
        }
        SUBCASE("ReSTIR") {
            measure("defaults", {.indirectBounces = 0}, true);
            measure("defaults", {.indirectBounces = 0}, false);
            measure("temporal reuse off", {.temporalReuse = false, .indirectBounces = 0}, true);
            for (uint32_t count = 1; count <= renderer::kMaxBsdfCandidates; ++count) {
                measure(std::format("{} BSDF candidates on near-mirrors", count).c_str(),
                        {.nearMirrorBsdfCandidates = count, .indirectBounces = 0}, true);
                measure(std::format("{} BSDF candidates on near-mirrors, near-mirrors out of temporal reuse", count)
                            .c_str(),
                        {.nearMirrorBsdfCandidates = count, .nearMirrorTemporalReuse = false, .indirectBounces = 0},
                        true);
            }
        }
    });
}

TEST_CASE("ReSTIR's candidate strategies each converge to the reference's direct light") {
    runGpuTest([](GpuContext& gpu) {
        const std::vector<Configuration> configurations = {
            {.scene = "cornell_box",
             .name = "light candidates only",
             .settings = {.bsdfCandidate = false, .temporalReuse = false, .spatialReuse = false}},
            {.scene = "cornell_box",
             .name = "the BSDF candidate only",
             .settings = {.lightCandidates = 0, .temporalReuse = false, .spatialReuse = false}},
            {.scene = "cornell_box",
             .name = "one light candidate by area, plus the BSDF candidate",
             .settings = {.lightCandidates = 1,
                          .triangleSampling = renderer::TriangleSampling::Area,
                          .temporalReuse = false,
                          .spatialReuse = false}},
            // The light BVH at each surface, as without the grid and outside it.
            {.scene = "many_lights",
             .name = "many_lights without the light grid",
             .settings = {.lightGrid = false, .temporalReuse = false, .spatialReuse = false}},
            // Points by solid angle, the reference's way, instead of the default by area.
            {.scene = "many_lights",
             .name = "many_lights with light candidates by solid angle",
             .settings = {.triangleSampling = renderer::TriangleSampling::SolidAngle,
                          .temporalReuse = false,
                          .spatialReuse = false}},
            // Coarse cells, where an emitter's cone can miss a cell's center and still reach its corners: the cell's
            // receiver radius must keep such emitters in its pool (narrow spotlights).
            {.scene = "spotlight",
             .name = "spotlight with 1 m light grid cells",
             .settings = {.lightGridCellSize = 1.0F, .temporalReuse = false, .spatialReuse = false}},
            // Lookups jittered far (4 cells of 1 m), where a pixel draws from a cell well away from its own (decision
            // 0036). Every cell's probabilities are exact, so this converges however far the jitter goes; it covers the
            // jittered path, while a BSDF candidate weighed with the unjittered cell's probability passes too: the
            // grown receiver radius makes neighboring cells' probabilities nearly equal.
            {.scene = "moving_lights",
             .name = "moving_lights with 1 m cells jittered 4 cells",
             .settings =
                 {.lightGridCellSize = 1.0F, .lightGridJitter = 4.0F, .temporalReuse = false, .spatialReuse = false},
             .prepare = poseMovingLights()},
            {.scene = "many_lights",
             .name = "many_lights with 1 m cells jittered 4 cells",
             .settings =
                 {.lightGridCellSize = 1.0F, .lightGridJitter = 4.0F, .temporalReuse = false, .spatialReuse = false}},
            // The most BSDF candidates on near-mirrors (decision 0049): the mirror's pixels weigh both strategies with
            // their own count, alone and through temporal and spatial reuse, where the counts differ between pixels.
            {.scene = "mirror_corridor",
             .name = "mirror_corridor with the most BSDF candidates on near-mirrors",
             .settings = {.nearMirrorBsdfCandidates = renderer::kMaxBsdfCandidates,
                          .temporalReuse = false,
                          .spatialReuse = false}},
            {.scene = "mirror_corridor",
             .name = "mirror_corridor with the most BSDF candidates on near-mirrors, temporal and spatial reuse",
             .settings = {.nearMirrorBsdfCandidates = renderer::kMaxBsdfCandidates}},
            {.scene = "mirror_corridor",
             .name = "mirror_corridor with near-mirrors out of temporal reuse",
             .settings = {.nearMirrorTemporalReuse = false}},
            // Light-only emitters at glossy primary hits (the design notes): the quad over
            // conductor walls of α 0.04 and 0.16, by light candidates alone at weight 1, then with the BSDF candidates
            // finding it too, at the smooth wall alone and at both, and through temporal and spatial reuse. The same
            // integral each way.
            {.scene = "light_only_glossy",
             .name = "light_only_glossy by light candidates alone",
             .settings = {.temporalReuse = false, .spatialReuse = false, .lightOnlyCandidateAlpha = 0.0F}},
            {.scene = "light_only_glossy",
             .name = "light_only_glossy with light-only BSDF candidates below alpha 0.1",
             .settings = {.temporalReuse = false, .spatialReuse = false, .lightOnlyCandidateAlpha = 0.1F}},
            {.scene = "light_only_glossy",
             .name = "light_only_glossy with light-only BSDF candidates below alpha 0.3",
             .settings = {.temporalReuse = false, .spatialReuse = false, .lightOnlyCandidateAlpha = 0.3F}},
            {.scene = "light_only_glossy",
             .name = "light_only_glossy with light-only BSDF candidates below alpha 0.3, temporal and spatial reuse",
             .settings = {.lightOnlyCandidateAlpha = 0.3F}},
        };
        for (const Configuration& configuration : configurations) {
            compareWithReference(gpu, configuration);
        }
    });
}

// MCMC mutations of the final sample (the design notes): two Metropolis-Hastings steps a pixel
// and frame, each finding its light point by a traced ray, the contribution weight corrected by the targets' ratio.
// Unbiased, so every direct-light scene still converges to the reference, through temporal and spatial reuse (which
// then reuse mutated samples), with the candidates alone, on the grazing strip in pieces (mutations cross them) and in
// the slot scene (128 runs a side: the reference finds the slot's light rarely). Deliberate breakages: the weight left
// uncorrected, and the acceptance compared in area measure instead of solid angle.
TEST_CASE("ReSTIR's MCMC mutations leave the direct light converging to the reference") {
    runGpuTest([](GpuContext& gpu) {
        std::vector<Configuration> configurations = directLightScenes({.restirMutations = 2}, ", two mutations");
        configurations.push_back({.scene = "cornell_box",
                                  .name = "cornell_box, two mutations, the candidates alone",
                                  .settings = {.restirMutations = 2, .temporalReuse = false, .spatialReuse = false}});
        configurations.push_back({.scene = "grazing_emitter",
                                  .name = "grazing_emitter in pieces, two mutations",
                                  .settings = {.restirMutations = 2},
                                  .emitterPieceSize = 0.1F});
        // Wide steps, which jump between distances and angles, so the acceptance's measure matters: compared in area
        // measure instead of solid angle, small steps leave every scene within its bounds.
        configurations.push_back(
            {.scene = "grazing_emitter",
             .name = "grazing_emitter in pieces, four mutations of up to 0.5 radians",
             .settings = {.restirMutations = 4, .restirMutationAngleMin = 0.05F, .restirMutationAngleMax = 0.5F},
             .emitterPieceSize = 0.1F});
        configurations.push_back(
            {.scene = "cornell_box",
             .name = "cornell_box, four mutations of up to 0.5 radians",
             .settings = {.restirMutations = 4, .restirMutationAngleMin = 0.05F, .restirMutationAngleMax = 0.5F}});
        configurations.push_back({.scene = "light_through_slot",
                                  .name = "light_through_slot in 0.5 m pieces, two mutations",
                                  .settings = {.restirMutations = 2},
                                  .emitterPieceSize = 0.5F});
        for (const Configuration& configuration : configurations) {
            compareWithReference(gpu, configuration, true, configuration.scene == "light_through_slot" ? 128U : kRuns);
        }
    });
}

// A light group switched off (decision 0039), with the light change history limit off (lightChangeHistoryLimit 20, the
// whole history; decision 0040 shortens it near the change by default): temporal reuse leaves the history alone, so
// every pixel keeps its M, and a pixel whose history held a sample of the dark group selects another sample, since a
// dark light's target is 0. Resetting those pixels' history, as the plan first had it, biased the image (the lag
// tests): any change to the history that depends on which sample it holds breaks the MIS weights' sum.
TEST_CASE("ReSTIR's temporal reuse keeps its history through a light group's change") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("light_groups");
        const renderer::Camera camera = packageCamera(package);
        RestirRunner runner(gpu, package);
        const uint32_t left = runner.scene().findLightGroup("left").value_or(0);
        REQUIRE(left != 0);
        std::mt19937 random(3);
        LightImages before;
        const renderer::RealtimeSettings settings{.lightChangeHistoryLimit = 20, .spatialReuse = false};
        runner.render(camera, settings, 8, random, before, false);
        requireOk(runner.scene().setLightGroup("left", float3{0.0F, 0.0F, 0.0F}));
        LightImages after;
        runner.render(camera, settings, 1, random, after, false, true);

        const std::span<const uint32_t> groups = runner.scene().emitterLightGroups();
        size_t reset = 0;
        size_t kept = 0;
        for (size_t i = 0; i < after.reservoirs.size(); ++i) {
            CAPTURE(i);
            const Reservoir& previous = before.reservoirs[i];
            const Reservoir& candidates = after.candidates[i];
            const Reservoir& reservoir = after.reservoirs[i];
            if (reservoir.valid) {
                CHECK(groups[reservoir.emitter] != left); // a dark light is never selected
            }
            if (candidates.count == 0) {
                continue;
            }
            if (previous.count == 0) {
                continue;
            }
            CHECK(reservoir.count > candidates.count); // the history's M survived
            if (previous.valid && groups[previous.emitter] == left) {
                CHECK(reservoir.age == 0); // its dark sample wasn't selected
                ++reset;
            } else {
                ++kept;
            }
        }
        MESSAGE(reset, " pixels held a dark sample and selected another, ", kept, " kept theirs");
        CHECK(reset > 200);
        CHECK(kept > 200);
    });
}

// Packages streaming (decision 0033): the thin wall's package, far away, joins first and the Cornell box after it, so
// the box's emitters come after the wall's. When the wall leaves, the box's emitters move down the list, and the
// history follows them: a pixel whose reservoir reused its last frame's sample holds the same light under its new
// index, and the same point on it. When the wall comes back after the box, the box's indices stay. Without the
// remap, the history's emitter indices would point past the list (or at another light) and no sample would survive.
// Without MCMC mutations (decision 0067), which move a sample on purpose: the check is that it comes back unchanged.
TEST_CASE("ReSTIR's temporal reuse follows lights across a package unload and reload") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package cornell = loadCooked("cornell_box");
        const renderer::Camera camera = packageCamera(cornell);
        RestirRunner runner(gpu, loadCooked("thin_wall"));
        scene::GpuScene& scene = runner.scene();
        scene::PackageId wall = scene.packages().front();
        // Far from the box, so its light doesn't reach it; the scene is the box's.
        scene.removePackage(wall);
        wall = requireOk(scene.addPackage(loadCooked("thin_wall"),
                                          {.name = "wall", .placement = makeTranslation({100.0F, 0.0F, 0.0F})}));
        requireOk(scene.addPackage(cornell, {.name = "box"}));
        const auto wallEmitters = static_cast<uint32_t>(scene.stats().emitters - 2);
        REQUIRE(wallEmitters > 0);

        std::mt19937 random(5);
        LightImages before;
        runner.render(camera, {.restirMutations = 0, .spatialReuse = false}, 8, random, before, false);
        const auto checkFollowed = [&](const LightImages& previous, const LightImages& now, uint32_t shift) {
            size_t followed = 0;
            for (size_t i = 0; i < now.reservoirs.size(); ++i) {
                CAPTURE(i);
                const Reservoir& reservoir = now.reservoirs[i];
                if (now.candidates[i].count == 0 || !previous.reservoirs[i].valid) {
                    continue;
                }
                CHECK(reservoir.count > now.candidates[i].count); // the history's M survived
                if (reservoir.valid && reservoir.age > 0) {       // its sample was the one selected
                    CHECK(reservoir.emitter + shift == previous.reservoirs[i].emitter);
                    CHECK(reservoir.barycentrics.x == previous.reservoirs[i].barycentrics.x);
                    CHECK(reservoir.barycentrics.y == previous.reservoirs[i].barycentrics.y);
                    ++followed;
                }
            }
            return followed;
        };

        CHECK(scene.removePackage(wall));
        LightImages withoutWall;
        runner.render(camera, {.restirMutations = 0, .spatialReuse = false}, 1, random, withoutWall, false, true);
        const size_t afterRemoval = checkFollowed(before, withoutWall, wallEmitters);
        requireOk(scene.addPackage(loadCooked("thin_wall"),
                                   {.name = "wall again", .placement = makeTranslation({100.0F, 0.0F, 0.0F})}));
        LightImages again;
        runner.render(camera, {.restirMutations = 0, .spatialReuse = false}, 1, random, again, false, true);
        const size_t afterReload = checkFollowed(withoutWall, again, 0);
        MESSAGE(afterRemoval, " and ", afterReload, " pixels reused their light after the unload and the reload");
        CHECK(afterRemoval > 200);
        CHECK(afterReload > 200);
    });
}

// The history limit near a light that changed (decision 0040): when light_groups' left group switches off, every
// pixel of its room is within the lamps' influence (about 12 m at this exposure), so its history goes and its
// reservoir holds only its candidates' M; with the same scene placed 1 km from the Cornell box, switching it off
// leaves every pixel of the box its history.
TEST_CASE("ReSTIR's temporal reuse shortens its history only near a light that changed") {
    runGpuTest([](GpuContext& gpu) {
        const renderer::RealtimeSettings settings{.spatialReuse = false};
        const auto historyKept = [&](RestirRunner& runner, const renderer::Camera& camera) {
            std::mt19937 random(9);
            LightImages before;
            runner.render(camera, settings, 8, random, before, false);
            requireOk(runner.scene().setLightGroup("left", float3{0.0F, 0.0F, 0.0F}));
            LightImages after;
            runner.render(camera, settings, 1, random, after, false, true);
            requireOk(runner.scene().setLightGroup("left", float3{1.0F, 1.0F, 1.0F}));
            size_t kept = 0;
            size_t cut = 0;
            for (size_t i = 0; i < after.reservoirs.size(); ++i) {
                if (after.candidates[i].count == 0 || before.reservoirs[i].count == 0) {
                    continue;
                }
                (after.reservoirs[i].count > after.candidates[i].count ? kept : cut) += 1;
            }
            return std::pair{kept, cut};
        };
        {
            const scene::Package package = loadCooked("light_groups");
            RestirRunner runner(gpu, package);
            const auto [kept, cut] = historyKept(runner, packageCamera(package));
            MESSAGE("near the lamps: ", kept, " pixels kept their history, ", cut, " lost it");
            CHECK(kept == 0);
            CHECK(cut > 1000);
        }
        {
            const scene::Package cornell = loadCooked("cornell_box");
            RestirRunner runner(gpu, cornell);
            requireOk(runner.scene().addPackage(loadCooked("light_groups"),
                                                {.name = "far", .placement = makeTranslation({1000.0F, 0.0F, 0.0F})}));
            const auto [kept, cut] = historyKept(runner, packageCamera(cornell));
            MESSAGE("1 km away: ", kept, " pixels kept their history, ", cut, " lost it");
            CHECK(cut == 0);
            CHECK(kept > 1000);
        }
    });
}

// Cell-sized blotches (decision 0036; they flickered in lit Sponza's arcades): the light grid shares a cell's light
// samples among all its pixels, so their errors move together. Means over 8 x 8 pixel tiles average independent pixel
// noise away and keep correlated noise: a configuration's correlation, its tiles' relative MSE x 64 over its pixels'
// relative MSE, is 1 for independent noise and up to 64 for noise shared by whole tiles, whatever the noise's level.
// With the candidates alone (no reuse to hide blotches), in lit Sponza's gallery, the grid's correlation must stay
// within kMaxCorrelationRatio of the light BVH's at each surface, which shares nothing between pixels. Named for
// gpu_sponza (label assets), which runs it once the package is cooked.
TEST_CASE("Sponza's light grid doesn't show its cells" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kSize{.width = 320, .height = 180};
        constexpr uint32_t kTile = 8;
        constexpr uint32_t kTilesX = kSize.width / kTile;
        constexpr uint32_t kTilesY = kSize.height / kTile;
        constexpr uint32_t kConverged = 512;
        constexpr uint32_t kFrames = 32;
        // Decision 0036: over seven seeds the defaults measure 0.90 to 1.15, the grid before it (32 slots,
        // unjittered) 2.24 to 3.17.
        constexpr double kMaxCorrelationRatio = 1.6;
        static constexpr float kRadiansPerDegree = std::numbers::pi_v<float> / 180.0F;
        const renderer::Camera camera{
            .viewToWorld = mulAffine(makeTranslation({-1.42F, 4.98F, 2.86F}),
                                     mulAffine(makeRotation({0.0F, 1.0F, 0.0F}, 90.0F * kRadiansPerDegree),
                                               makeRotation({1.0F, 0.0F, 0.0F}, 3.0F * kRadiansPerDegree))),
            .verticalFov = 60.0F * kRadiansPerDegree};
        RestirRunner runner(gpu, loadCooked("sponza"), kSize);
        requireOk(runner.scene().addPackage(loadCooked("sponza_lights")));
        const auto luminance = [](const float4& pixel) {
            return (0.2126 * pixel.x) + (0.7152 * pixel.y) + (0.0722 * pixel.z);
        };
        const auto tileMeans = [&](const std::vector<float4>& image) {
            std::vector<double> tiles(size_t{kTilesX} * kTilesY, 0.0);
            for (uint32_t y = 0; y < kTilesY * kTile; ++y) {
                for (uint32_t x = 0; x < kTilesX * kTile; ++x) {
                    tiles[((y / kTile) * kTilesX) + (x / kTile)] +=
                        luminance(image[(size_t{y} * kSize.width) + x]) / (kTile * kTile);
                }
            }
            return tiles;
        };
        const renderer::RealtimeSettings bvh{.lightGrid = false, .temporalReuse = false, .spatialReuse = false};
        std::mt19937 random(11);
        LightImages last;
        const std::vector<float4> converged = runner.render(camera, bvh, kConverged, random, last, false);
        const std::vector<double> convergedTiles = tileMeans(converged);
        double squares = 0.0;
        for (const float4& pixel : converged) {
            squares += luminance(pixel) * luminance(pixel);
        }
        double tileSquares = 0.0;
        for (const double tile : convergedTiles) {
            tileSquares += tile * tile;
        }
        REQUIRE(tileSquares > 0.0);
        // Tile MSE x 64 / pixel MSE, both relative to the converged image.
        const auto correlation = [&](const renderer::RealtimeSettings& settings) {
            double error = 0.0;
            double tileError = 0.0;
            for (uint32_t frame = 0; frame < kFrames; ++frame) {
                runner.render(camera, settings, 1, random, last, false);
                for (size_t i = 0; i < converged.size(); ++i) {
                    const double difference = luminance(last.direct[i]) - luminance(converged[i]);
                    error += difference * difference;
                }
                const std::vector<double> tiles = tileMeans(last.direct);
                for (size_t t = 0; t < tiles.size(); ++t) {
                    tileError += (tiles[t] - convergedTiles[t]) * (tiles[t] - convergedTiles[t]);
                }
            }
            return (tileError / tileSquares) * (kTile * kTile) / (error / squares);
        };
        const double reference = correlation(bvh);
        const double grid = correlation({.temporalReuse = false, .spatialReuse = false});
        MESSAGE(
            std::format("correlation: the default grid {:.2f}, the light BVH {:.2f}, a ratio of {:.2f} (at most {})",
                        grid, reference, grid / reference, kMaxCorrelationRatio));
        CHECK(grid / reference <= kMaxCorrelationRatio);
    });
}

// The grid seen moving forward (decision 0046): reading last frame's pixel the reprojected point lands in, the offset
// to it steps by one along lines in x and y, and along them two pixels reuse one history, so samples copied between
// neighbors line up into a perspective-warped grid. Of the pixels holding their right (lower) neighbor's exact sample,
// the share whose lower (right) neighbor does the same is near the copy rate itself when copies are scattered;
// kMaxLineRatio bounds it relative to that rate, moving forward 2 cm a frame through lit Sponza's gallery. That
// compares history selections, so it runs without MCMC mutations, which remove nearly every exact copy whatever the
// selection (decision 0067): with them the ratio's denominator collapses, so the defaults are held instead to a tenth
// of the lined-up copies stochastic selection leaves without them (measured 1/22 to 1/33). Nearest selection must fail
// the ratio, so the test still sees the grid. Named for gpu_sponza (label assets), which runs it once the package is
// cooked.
TEST_CASE("Sponza's temporal reuse shows no grid moving forward" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kSize{.width = 640, .height = 360};
        constexpr uint32_t kWarmup = 32;
        constexpr uint32_t kFrames = 16;
        // Decision 0046: over three seeds stochastic selection measures 1.61 to 1.63 (spatial reuse shares samples
        // between nearby pixels, so some clustering remains), nearest 8.95 to 9.45.
        constexpr double kMaxLineRatio = 3.0;
        // Decision 0067: the defaults' lined-up copies against stochastic selection's without mutations.
        constexpr double kMaxMutatedLinedUp = 0.1;
        static constexpr float kRadiansPerDegree = std::numbers::pi_v<float> / 180.0F;
        const auto pose = [&](uint32_t frame) {
            const float3 position{-1.42F - (0.02F * static_cast<float>(frame)), 4.98F, 2.86F};
            return renderer::Camera{
                .viewToWorld = mulAffine(makeTranslation(position),
                                         mulAffine(makeRotation({0.0F, 1.0F, 0.0F}, 90.0F * kRadiansPerDegree),
                                                   makeRotation({1.0F, 0.0F, 0.0F}, 3.0F * kRadiansPerDegree))),
                .verticalFov = 60.0F * kRadiansPerDegree};
        };
        RestirRunner runner(gpu, loadCooked("sponza"), kSize);
        requireOk(runner.scene().addPackage(loadCooked("sponza_lights")));
        const auto sameSample = [](const Reservoir& a, const Reservoir& b) {
            return a.valid && b.valid && a.emitter == b.emitter && a.barycentrics.x == b.barycentrics.x &&
                   a.barycentrics.y == b.barycentrics.y;
        };
        // How much more often a copy continues along its line than copies occur at all, and the lined-up copies per
        // chance.
        struct Lines {
            double ratio = 0.0;
            double linedUp = 0.0;
        };
        const auto lines = [&](renderer::RealtimeSettings settings, uint32_t seed) {
            settings.seed = seed;
            // Every pixel's own reservoir: the checkerboard (decision 0148's default in motion) fills half of them from
            // their neighbors, which are copies by construction.
            settings.checkerboard = renderer::Checkerboard::Off;
            std::mt19937 random(seed);
            LightImages last;
            double holding = 0.0; // pixels with a sample
            double copies = 0.0;
            double continued = 0.0;
            runner.render(pose(0), settings, 1, random, last, false);
            for (uint32_t frame = 1; frame < kWarmup + kFrames; ++frame) {
                runner.render(pose(frame), settings, 1, random, last, false, true);
                if (frame < kWarmup) {
                    continue;
                }
                const auto copiesRight = [&](size_t x, size_t y) {
                    const size_t i = (y * kSize.width) + x;
                    return sameSample(last.reservoirs[i], last.reservoirs[i + 1]);
                };
                const auto copiesBelow = [&](size_t x, size_t y) {
                    const size_t i = (y * kSize.width) + x;
                    return sameSample(last.reservoirs[i], last.reservoirs[i + kSize.width]);
                };
                for (size_t y = 0; y + 2 < kSize.height; ++y) {
                    for (size_t x = 0; x + 2 < kSize.width; ++x) {
                        if (!last.reservoirs[(y * kSize.width) + x].valid) {
                            continue;
                        }
                        holding += 2.0; // a chance to copy along the row, and one along the column
                        if (copiesRight(x, y)) {
                            copies += 1.0;
                            continued += copiesRight(x, y + 1) ? 1.0 : 0.0;
                        }
                        if (copiesBelow(x, y)) {
                            copies += 1.0;
                            continued += copiesBelow(x + 1, y) ? 1.0 : 0.0;
                        }
                    }
                }
            }
            REQUIRE(copies > 0.0);
            return Lines{.ratio = (continued / copies) / (copies / holding), .linedUp = continued / holding};
        };
        for (const uint32_t seed : {1U, 2U, 3U}) {
            const Lines stochastic = lines({.restirMutations = 0}, seed);
            const Lines nearest =
                lines({.restirMutations = 0, .historySelection = renderer::HistorySelection::Nearest}, seed);
            const Lines defaults = lines({}, seed);
            MESSAGE(std::format("seed {}: copies lined up, relative to the copy rate, without mutations: stochastic "
                                "{:.2f}, nearest {:.2f} (at most {}); lined-up copies per chance, stochastic {:.5f}, "
                                "the defaults {:.5f} (at most {} times)",
                                seed, stochastic.ratio, nearest.ratio, kMaxLineRatio, stochastic.linedUp,
                                defaults.linedUp, kMaxMutatedLinedUp));
            CHECK(stochastic.ratio <= kMaxLineRatio);
            CHECK(nearest.ratio > kMaxLineRatio);
            CHECK(defaults.linedUp <= kMaxMutatedLinedUp * stochastic.linedUp);
        }
    });
}

namespace {

// terminator_sphere, as tools/scenes/make_test_scenes.py builds it: a white Lambertian sphere of albedo 0.8 at the
// origin, lit by a 0.2 m square panel of radiance 200 (stored units) centered 4 m away on +x and facing it.
constexpr float kTerminatorAlbedo = 0.8F;
constexpr float kTerminatorRadiance = 200.0F;
constexpr float kTerminatorLightArea = 0.2F * 0.2F;
constexpr float3 kTerminatorLight{4.0F, 0.0F, 0.0F};

// The nearest hit of a ray on a mesh's triangles, or nullopt.
// Source: Möller and Trumbore, "Fast, Minimum Storage Ray-Triangle Intersection", Journal of Graphics Tools 2(1), 1997.
std::optional<float3> intersectMesh(const scene::Package& package, const scene::Primitive& primitive, const Ray& ray) {
    std::optional<float3> nearest;
    float nearestDistance = INFINITY;
    for (uint32_t k = 0; k < primitive.indexCount; k += 3) {
        const auto corner = [&](uint32_t c) {
            return package.positions[primitive.firstVertex + package.indices[primitive.firstIndex + k + c]];
        };
        const float3 p0 = corner(0);
        const float3 edge1 = corner(1) - p0;
        const float3 edge2 = corner(2) - p0;
        const float3 p = cross(ray.direction, edge2);
        const float determinant = dot(edge1, p);
        if (std::abs(determinant) < 1e-12F) {
            continue;
        }
        const float3 s = ray.origin - p0;
        const float u = dot(s, p) / determinant;
        const float3 q = cross(s, edge1);
        const float v = dot(ray.direction, q) / determinant;
        const float t = dot(edge2, q) / determinant;
        if (u >= 0.0F && v >= 0.0F && u + v <= 1.0F && t > 0.0F && t < nearestDistance) {
            nearestDistance = t;
            nearest = ray.origin + (t * ray.direction);
        }
    }
    return nearest;
}

// The terminator band, as the cosine between the interpolated normal and the direction to the panel's center: where
// the facets straddling the terminator shadow each other without the offset (measured: none of the pixels above 0.2
// render dark). Below 0.05 the panel's own size (an angular radius of about 0.025) makes its center a poor stand-in.
constexpr float2 kTerminatorBand{0.05F, 0.2F};

// How a terminator_sphere image compares with the smooth sphere's light: of the pixels in the terminator band, the
// share rendered below half their expected light, and the mean ratio of rendered to expected light over the band and
// over the lit side beyond it.
struct TerminatorProfile {
    double darkShare = 0.0;
    double bandRatio = 0.0;
    double litRatio = 0.0;
    size_t bandPixels = 0;
};

TerminatorProfile terminatorProfile(const scene::Package& package, const renderer::Camera& camera,
                                    const std::vector<float4>& direct) {
    const auto mesh = std::ranges::find(package.meshes, std::string("terminator sphere"), &scene::Mesh::name);
    REQUIRE(mesh != package.meshes.end());
    TerminatorProfile profile;
    size_t dark = 0;
    double bandSum = 0.0;
    double litSum = 0.0;
    size_t litPixels = 0;
    for (uint32_t y = 0; y < kExtent.height; ++y) {
        for (uint32_t x = 0; x < kExtent.width; ++x) {
            const Ray ray = cameraRay(camera.viewToWorld, camera.verticalFov, {kExtent.width, kExtent.height},
                                      {static_cast<float>(x) + 0.5F, static_cast<float>(y) + 0.5F});
            const std::optional<float3> hit = intersectMesh(package, mesh->primitives.front(), ray);
            if (!hit) {
                continue;
            }
            // The vertex normals are the true sphere's, so the interpolated normal at P is P / |P|. Away from the
            // silhouette, where the shading normal adaptation (decision 0020) leaves it as it is.
            const float3 normal = normalize(*hit);
            if (dot(normal, -1.0F * ray.direction) < 0.3F) {
                continue;
            }
            const float3 toLight = kTerminatorLight - *hit;
            const float distanceSquared = dot(toLight, toLight);
            const float3 wi = normalize(toLight);
            const float cosine = dot(normal, wi);
            // The panel is small and far: its center stands for it to well under 1%.
            const double expected = kTerminatorAlbedo / std::numbers::pi * kTerminatorRadiance * kTerminatorLightArea *
                                    cosine * wi.x / distanceSquared;
            const float4& value = direct[(size_t{y} * kExtent.width) + x];
            const double rendered = luminance(std::array<double, 3>{value.x, value.y, value.z});
            if (cosine >= kTerminatorBand.x && cosine <= kTerminatorBand.y) {
                ++profile.bandPixels;
                dark += rendered < 0.5 * expected ? 1 : 0;
                bandSum += rendered / expected;
            } else if (cosine > kTerminatorBand.y) {
                ++litPixels;
                litSum += rendered / expected;
            }
        }
    }
    REQUIRE(profile.bandPixels > 0);
    REQUIRE(litPixels > 0);
    profile.darkShare = static_cast<double>(dark) / static_cast<double>(profile.bandPixels);
    profile.bandRatio = bandSum / static_cast<double>(profile.bandPixels);
    profile.litRatio = litSum / static_cast<double>(litPixels);
    return profile;
}

} // namespace

// The shadow terminator (plan: Shadow terminator; decision 0028; the design notes, step 8): on a coarse
// sphere shaded with smooth vertex normals, the light in the terminator band follows the vertex normals' cosine with
// the offset, with no triangle-shaped shadows; without it, the facets straddling the terminator shadow each other (and
// reject light below their own plane), so many of the band's pixels render far darker than the smooth surface would.
TEST_CASE("ReSTIR's terminator offset removes triangle-shaped shadows on a coarse sphere") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("terminator_sphere");
        const renderer::Camera camera = packageCamera(package);
        RestirRunner runner(gpu, package);
        LightImages last;
        constexpr uint32_t kFrames = 64; // pixel centers, so only the lighting's noise averages out
        std::mt19937 random(11);
        const std::vector<float4> imageOn =
            runner.render(camera, {.terminatorOffset = true}, kFrames, random, last, false);
        const std::vector<float4> imageOff =
            runner.render(camera, {.terminatorOffset = false}, kFrames, random, last, false);
        const TerminatorProfile on = terminatorProfile(package, camera, imageOn);
        const TerminatorProfile off = terminatorProfile(package, camera, imageOff);
        MESSAGE(std::format("{} band pixels; with the offset {:.1f}% dark, band ratio {:.3f}, lit ratio {:.3f}; "
                            "without {:.1f}% dark, band ratio {:.3f}, lit ratio {:.3f}",
                            on.bandPixels, 100.0 * on.darkShare, on.bandRatio, on.litRatio, 100.0 * off.darkShare,
                            off.bandRatio, off.litRatio));
        // Measured at 80 x 60: 132 band pixels, with the offset none dark and both ratios within 0.2% of 1; without
        // it 18% dark and a band ratio of 0.81.
        CHECK(on.darkShare == 0.0);
        CHECK(on.bandRatio == doctest::Approx(1.0).epsilon(0.02));
        CHECK(on.litRatio == doctest::Approx(1.0).epsilon(0.02));
        CHECK(off.darkShare >= 0.09);
        CHECK(runner.finiteReports().empty());
    });
}

// The terminator offset's blend (decision 0037, after Blender Cycles' shadow_ray_offset): core.Scene's
// terminatorOffsetAmount against Cycles' formula in double precision, over shading normals tilted up to 40 degrees
// from the geometric normal, directions from 20 degrees below its horizon to straight up, and three cutoffs; and the
// properties the renderer relies on: all of the offset at and below the horizon, none for directions above the cutoff
// (nor with cutoff 0).
TEST_CASE("the terminator offset takes effect only near the triangle's horizon") {
    runGpuTest([](GpuContext& gpu) {
        const auto cycles = [](double nl, double ngl, double cutoff) {
            if (!(cutoff > 0.0)) {
                return 0.0;
            }
            nl = std::abs(nl);
            return nl < cutoff ? std::clamp(2.0 - ((ngl + nl) / cutoff), 0.0, 1.0)
                               : std::clamp(1.0 - (ngl / cutoff), 0.0, 1.0);
        };
        const float3 geometric{0.0F, 0.0F, 1.0F};
        std::vector<float4> inputs;
        std::vector<std::array<double, 3>> cases; // nl, ngl, cutoff
        for (const float cutoff : {0.0F, 0.1F, 0.3F}) {
            for (int tilt = 0; tilt <= 40; tilt += 5) {
                const double t = tilt * std::numbers::pi / 180.0;
                const float3 shading{static_cast<float>(std::sin(t)), 0.0F, static_cast<float>(std::cos(t))};
                for (int elevation = -20; elevation <= 90; elevation += 1) {
                    for (const int azimuth : {0, 45, 90, 135, 180}) {
                        const double e = elevation * std::numbers::pi / 180.0;
                        const double a = azimuth * std::numbers::pi / 180.0;
                        const float3 direction{static_cast<float>(std::cos(e) * std::cos(a)),
                                               static_cast<float>(std::cos(e) * std::sin(a)),
                                               static_cast<float>(std::sin(e))};
                        inputs.push_back(float4{shading.x, shading.y, shading.z, cutoff});
                        inputs.push_back(float4{geometric.x, geometric.y, geometric.z, 0.0F});
                        inputs.push_back(float4{direction.x, direction.y, direction.z, 0.0F});
                        cases.push_back({static_cast<double>(dot(shading, direction)),
                                         static_cast<double>(dot(geometric, direction)), cutoff});
                    }
                }
            }
        }
        const auto count = static_cast<uint32_t>(cases.size());
        const rhi::BufferHandle input = test::uploadBuffer(gpu, std::span<const float4>(inputs), "terminator cases");
        const rhi::BufferHandle output = test::readbackBuffer(gpu, count * sizeof(float), "terminator amounts");
        const rhi::PipelineHandle kernel = test::createKernel(gpu, "tests.TerminatorOffset");
        const shared::TerminatorOffsetTestParams params{
            .inputs = gpu.resources->buffer(input).address,
            .amounts = gpu.resources->buffer(output).address,
            .count = count,
            .pad0 = 0,
        };
        test::runKernel(gpu, kernel, params, count, {input}, {output});
        const std::vector<float> amounts = test::readBuffer<float>(gpu, output, count);
        size_t partial = 0;
        for (uint32_t i = 0; i < count; ++i) {
            const auto [nl, ngl, cutoff] = cases[i];
            CAPTURE(nl);
            CAPTURE(ngl);
            CAPTURE(cutoff);
            // Float rounding of the cosines moves the blend by about 1e-7 / cutoff.
            CHECK(std::abs(static_cast<double>(amounts[i]) - cycles(nl, ngl, cutoff)) <= 1e-5);
            if (cutoff == 0.0) {
                CHECK(amounts[i] == 0.0F);
            } else if (ngl <= 0.0) {
                CHECK(amounts[i] == 1.0F);
            } else if (ngl >= cutoff + 1e-6 && std::abs(nl) >= cutoff + 1e-6) {
                CHECK(amounts[i] == 0.0F);
            }
            partial += amounts[i] > 0.0F && amounts[i] < 1.0F ? 1 : 0;
        }
        MESSAGE(count, " cases, ", partial, " in the blend");
        CHECK(partial > 0);
        gpu.resources->destroy(input);
        gpu.resources->destroy(output);
    });
}

// Near-mirrors take no terminator offset, so their BSDF candidates keep the directions near a facet's horizon
// (decision 0050; found on lit Sponza's leaves, seen at a grazing angle): grazing_mirror, as
// tools/scenes/make_test_scenes.py builds it, shows a large panel only in the reflections near a coarse near-mirror
// sphere's rim, within the offset's cutoff of the facets' horizon. Light sampling spreads its points over the whole
// panel and almost never lands in the narrow lobe, so where the BSDF strategy gave those directions up, single frames
// of the candidates alone left most of the ring black. Of the ring's pixels (the sphere's, where the converged light is
// at least a quarter of the panel's), the share of single frames below half their converged light.
TEST_CASE("ReSTIR's BSDF candidates find a near-mirror's grazing reflections") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("grazing_mirror");
        const renderer::Camera camera = packageCamera(package);
        const auto mesh = std::ranges::find(package.meshes, std::string("grazing mirror sphere"), &scene::Mesh::name);
        REQUIRE(mesh != package.meshes.end());
        RestirRunner runner(gpu, package);
        std::mt19937 random(13);
        LightImages last;
        constexpr float kPanelRadiance = 1.0F; // GRAZING_MIRROR_RADIANCE
        constexpr uint32_t kConverged = 256;
        constexpr uint32_t kSingleFrames = 16;
        renderer::RealtimeSettings settings{.temporalReuse = false, .spatialReuse = false, .indirectBounces = 0};
        // The sphere unreplaced (decision 0136 replaces near-mirrors by default): ReSTIR's BSDF candidates still shade
        // the metals the replacement doesn't take, up to the roughness ramp.
        settings.replaceMaxAlpha = renderer::kReplacementMaxAlpha;
        settings.materialMirrors = false;
        renderer::RealtimeSettings convergedSettings = settings;
        convergedSettings.seed = 1;
        const std::vector<float4> converged = runner.render(camera, convergedSettings, kConverged, random, last, false);
        std::vector<size_t> ring;
        for (uint32_t y = 0; y < kExtent.height; ++y) {
            for (uint32_t x = 0; x < kExtent.width; ++x) {
                const size_t i = (size_t{y} * kExtent.width) + x;
                const Ray ray = cameraRay(camera.viewToWorld, camera.verticalFov, {kExtent.width, kExtent.height},
                                          {static_cast<float>(x) + 0.5F, static_cast<float>(y) + 0.5F});
                if (intersectMesh(package, mesh->primitives.front(), ray) &&
                    luminance(std::array<double, 3>{converged[i].x, converged[i].y, converged[i].z}) >=
                        0.25 * kPanelRadiance) {
                    ring.push_back(i);
                }
            }
        }
        REQUIRE(ring.size() >= 50);
        size_t dark = 0;
        for (uint32_t frame = 0; frame < kSingleFrames; ++frame) {
            renderer::RealtimeSettings single = settings;
            single.seed = 100 + frame;
            runner.render(camera, single, 1, random, last, false);
            for (const size_t i : ring) {
                const double value =
                    luminance(std::array<double, 3>{last.direct[i].x, last.direct[i].y, last.direct[i].z});
                const double expected =
                    luminance(std::array<double, 3>{converged[i].x, converged[i].y, converged[i].z});
                dark += value < 0.5 * expected ? 1 : 0;
            }
        }
        const double darkShare = static_cast<double>(dark) / static_cast<double>(ring.size() * kSingleFrames);
        MESSAGE(std::format("{} ring pixels; {:.1f}% of single frames below half their converged light", ring.size(),
                            100.0 * darkShare));
        // Measured at 80 x 60: 276 ring pixels, 5.5% (partly the panel's edge in the lobe); without decision 0050,
        // 77.7%.
        CHECK(darkShare <= 0.15);
        CHECK(runner.finiteReports().empty());
    });
}

namespace {

// Reservoir lag and settling (the design notes, step 9): scripted direct-light scenarios, a light group
// switched off and on, a flickering group, and moving lights. Each runs kLagRuns independent times (their own seeds),
// with history carried from frame to frame, at pixel centers. Each frame's state gets a converged image: the mean of
// many frames of the candidates alone, which share nothing between frames and converge to the reference (the
// convergence tests). Two measures per frame: the block test of the runs' frame against the converged image (lag is
// bias: right after an event, a history that still holds the old lighting shows as a difference no noise explains),
// and one frame's relative MSE, averaged over the runs (settling: how fast the noise returns to its steady level once
// an event has emptied or invalidated the history).
constexpr uint32_t kLagRuns = 16;

// A scenario: the scene state at each frame (set before the frame renders) and which frames share a state, so they
// share a converged image.
struct LagScenario {
    std::string name;
    std::string scene;
    uint32_t frames = 0;
    std::function<void(scene::GpuScene&, uint32_t)> setup;
    std::function<uint32_t(uint32_t)> state;
    std::vector<uint32_t> events;  // the frames whose state differs from the frame before
    std::vector<uint32_t> checked; // the frames the block test compares with their converged image
};

// A converged image of one state: kLagRuns independent means of `frames` frames of the candidates alone, as block means
// (the block test's reference side) and as their mean's luminance per pixel (the relative MSE's).
struct Converged {
    BlockMeans blocks;
    std::vector<double> luminance;
    double squares = 0.0;
};

Converged converge(RestirRunner& runner, const renderer::Camera& camera, uint32_t frames) {
    Converged result;
    result.luminance.assign(runner.pixels(), 0.0);
    for (uint32_t run = 0; run < kLagRuns; ++run) {
        std::mt19937 random(run);
        LightImages last;
        const std::vector<float4> mean = runner.render(
            camera, {.seed = 1000 + run, .temporalReuse = false, .spatialReuse = false}, frames, random, last, false);
        addBlockMeans(result.blocks, mean);
        for (size_t i = 0; i < mean.size(); ++i) {
            result.luminance[i] += luminance(std::array<double, 3>{mean[i].x, mean[i].y, mean[i].z}) / kLagRuns;
        }
    }
    for (const double value : result.luminance) {
        result.squares += value * value;
    }
    return result;
}

// What a scenario measured: per frame, one frame's relative MSE (mean over the runs), and per checked frame the block
// test's result.
struct LagResult {
    std::vector<double> error; // every frame's when every frame has a converged image, else the checked frames' only
    bool everyFrame = false;
    std::vector<std::pair<uint32_t, BlockComparison>> checks;
};

// Runs the scenario with `settings`. Converged images come from a second runner on the same package, `convergedFrames`
// frames a run, for every state (or, with `everyFrame` false, only for the checked frames' states).
LagResult runLagScenario(GpuContext& gpu, const LagScenario& scenario, const renderer::RealtimeSettings& settings,
                         uint32_t convergedFrames, bool everyFrame, bool check) {
    const scene::Package package = loadCooked(scenario.scene);
    const renderer::Camera camera = packageCamera(package);
    std::map<uint32_t, Converged> converged;
    {
        RestirRunner runner(gpu, package);
        for (uint32_t frame = 0; frame < scenario.frames; ++frame) {
            const uint32_t state = scenario.state(frame);
            const bool needed = everyFrame || std::ranges::find(scenario.checked, frame) != scenario.checked.end();
            if (needed && !converged.contains(state)) {
                scenario.setup(runner.scene(), frame);
                converged.emplace(state, converge(runner, camera, convergedFrames));
            }
        }
    }

    LagResult result;
    result.error.assign(scenario.frames, 0.0);
    result.everyFrame = everyFrame;
    std::map<uint32_t, BlockMeans> checkedBlocks;
    RestirRunner runner(gpu, package);
    for (uint32_t run = 0; run < kLagRuns; ++run) {
        renderer::RealtimeSettings runSettings = settings;
        runSettings.seed = run;
        std::mt19937 random(run);
        LightImages last;
        for (uint32_t frame = 0; frame < scenario.frames; ++frame) {
            scenario.setup(runner.scene(), frame);
            const std::vector<float4> image = runner.render(camera, runSettings, 1, random, last, false, frame > 0);
            const auto found = converged.find(scenario.state(frame));
            if (found != converged.end()) {
                double squaredError = 0.0;
                for (size_t i = 0; i < image.size(); ++i) {
                    const double difference = luminance(std::array<double, 3>{image[i].x, image[i].y, image[i].z}) -
                                              found->second.luminance[i];
                    squaredError += difference * difference;
                }
                result.error[frame] += squaredError / found->second.squares / kLagRuns;
            }
            if (std::ranges::find(scenario.checked, frame) != scenario.checked.end()) {
                addBlockMeans(checkedBlocks[frame], image);
            }
        }
    }
    CHECK(runner.finiteReports().empty());
    for (const uint32_t frame : scenario.checked) {
        CAPTURE(scenario.name);
        CAPTURE(frame);
        result.checks.emplace_back(
            frame, compareBlocks(checkedBlocks[frame], converged.at(scenario.state(frame)).blocks, check));
    }
    return result;
}

// light_groups with its left group switched off at frame 24 and back on at frame 48.
LagScenario switchedGroup() {
    const auto multiplier = [](uint32_t frame) {
        return frame >= 24 && frame < 48 ? 0.0F : 1.0F;
    };
    return {.name = "light group off at 24, on at 48",
            .scene = "light_groups",
            .frames = 72,
            .setup =
                [multiplier](scene::GpuScene& scene, uint32_t frame) {
                    const float value = multiplier(frame);
                    requireOk(scene.setLightGroup("left", float3{value, value, value}));
                },
            .state = [](uint32_t frame) { return frame >= 24 && frame < 48 ? 1U : 0U; },
            .events = {24, 48},
            .checked = {23, 24, 25, 48, 49, 71}};
}

// light_groups with its left group flickering from frame 24: full and a quarter on alternate frames.
LagScenario flickeringGroup() {
    const auto dimmed = [](uint32_t frame) {
        return frame >= 24 && frame % 2 == 1;
    };
    return {.name = "light group flickering from 24",
            .scene = "light_groups",
            .frames = 72,
            .setup =
                [dimmed](scene::GpuScene& scene, uint32_t frame) {
                    const float value = dimmed(frame) ? 0.25F : 1.0F;
                    requireOk(scene.setLightGroup("left", float3{value, value, value}));
                },
            .state = [dimmed](uint32_t frame) { return dimmed(frame) ? 1U : 0U; },
            .events = {24},
            .checked = {23, 24, 25, 26, 71}};
}

// moving_lights' clip played at 60 frames a second from 0.1 s: an emissive cube on an animated node and a skinned
// emissive bar move every frame.
LagScenario movingLights() {
    return {.name = "moving lights",
            .scene = "moving_lights",
            .frames = 48,
            .setup =
                [](scene::GpuScene& scene, uint32_t frame) {
                    scene.setAnimation(scene.packages().front(),
                                       {.clip = 0, .time = 0.1F + (static_cast<float>(frame) / 60.0F)});
                },
            .state = [](uint32_t frame) { return frame; },
            .events = {},
            .checked = {8, 24, 47}};
}

// The error curve around each event, and how many frames after it the error takes to come within 1.2 times the level
// it settles to (the mean of the segment's last 4 frames).
std::string describeLag(const LagScenario& scenario, const LagResult& result) {
    std::string text = scenario.name;
    std::vector<uint32_t> bounds = scenario.events;
    bounds.push_back(scenario.frames);
    uint32_t begin = 0;
    for (const uint32_t end : result.everyFrame ? bounds : std::vector<uint32_t>{}) {
        double settled = 0.0;
        for (uint32_t f = end - 4; f < end; ++f) {
            settled += result.error[f] / 4.0;
        }
        uint32_t settling = 0;
        while (begin + settling < end && result.error[begin + settling] > 1.2 * settled) {
            ++settling;
        }
        text +=
            std::format("\n  frames {} to {}: one frame's relative MSE settles at {:.4f} after {} frames; first frames",
                        begin, end - 1, settled, settling);
        for (uint32_t f = begin; f < std::min(begin + 10, end); ++f) {
            text += std::format(" {:.4f}", result.error[f]);
        }
        begin = end;
    }
    for (const auto& [frame, comparison] : result.checks) {
        text += std::format("\n  frame {}: {}", frame, comparison.summary);
    }
    return text;
}

} // namespace

namespace {

// The mean of one frame's relative MSE over frames [begin, end).
double meanError(const LagResult& result, uint32_t begin, uint32_t end) {
    double sum = 0.0;
    for (uint32_t frame = begin; frame < end; ++frame) {
        sum += result.error[frame];
    }
    return sum / static_cast<double>(end - begin);
}

} // namespace

// Lag and settling after a light group's change (decisions 0039 and 0040). Lag: right after the left group switches
// off and after it switches back on, the runs' frame agrees with the converged image of that frame by the block test,
// in the default settings and with temporal reuse alone, and with the whole history kept through the change.
// Resetting the reservoirs whose sample came from the changed group, the first design, left the first frame after
// switching off 49% too bright, and 2.4% still 23 frames after switching back on. Settling, in the default settings:
// the first frame after each change has at most kSettledRatio times the error its state settles to (the mean of the
// segment's last 8 frames). With the whole history through the change it had 800 times after switching off and 13
// times after switching on; with the history cut near the change, 1.8 and 1.6 (measured).
TEST_CASE("ReSTIR doesn't lag behind a light group switched off and on") {
    static constexpr double kSettledRatio = 3.0;
    runGpuTest([](GpuContext& gpu) {
        for (const renderer::RealtimeSettings& settings :
             {renderer::RealtimeSettings{}, renderer::RealtimeSettings{.spatialReuse = false},
              renderer::RealtimeSettings{.lightChangeHistoryLimit = 20}}) {
            CAPTURE(settings.spatialReuse);
            CAPTURE(settings.lightChangeHistoryLimit);
            const LagResult result = runLagScenario(gpu, switchedGroup(), settings, 64, true, true);
            MESSAGE(describeLag(switchedGroup(), result));
            if (settings.spatialReuse && settings.lightChangeHistoryLimit == 0) {
                CHECK(result.error[24] <= kSettledRatio * meanError(result, 40, 48));
                CHECK(result.error[48] <= kSettledRatio * meanError(result, 64, 72));
            }
        }
    });
}

// Lag and noise under a flickering light group (decisions 0039 and 0040): every frame from 24 on changes the left
// group's multiplier (full, then a quarter), and each checked frame agrees with its converged image, in the default
// settings and with the whole history kept through each change. Dropping the samples of the changed group, the second
// design, left the dimmed frames 25 to 48% too dark. The default settings keep no history near the change, so only the
// whole history can show a bias in how the history is combined. While it flickers, in the default settings, one
// frame's error stays within kFlickerRatio of its steady level before (the mean of frames 16 to 23): with the whole
// history kept through each change it was 12 times; with the history cut near the change, 1.1 (measured).
TEST_CASE("ReSTIR doesn't lag behind a flickering light group") {
    static constexpr double kFlickerRatio = 1.5;
    runGpuTest([](GpuContext& gpu) {
        for (const renderer::RealtimeSettings& settings :
             {renderer::RealtimeSettings{}, renderer::RealtimeSettings{.lightChangeHistoryLimit = 20}}) {
            CAPTURE(settings.lightChangeHistoryLimit);
            const LagResult result = runLagScenario(gpu, flickeringGroup(), settings, 64, true, true);
            MESSAGE(describeLag(flickeringGroup(), result));
            if (settings.lightChangeHistoryLimit == 0) {
                CHECK(meanError(result, 32, 72) <= kFlickerRatio * meanError(result, 16, 24));
            }
        }
    });
}

// Lag behind moving lights (decisions 0039 and 0040): moving_lights' clip playing, each checked frame against its
// pose's converged image, in the default settings and with temporal reuse alone keeping its whole history (where a
// bias builds up most). Temporal reuse traces visibility at last frame's surfaces against last frame's TLAS, for both
// of its samples; the skinned bar's BLAS is refit in place, so last frame's TLAS sees its current shape, and the
// remaining bias is a slight darkening, measured at up to 1.1% of the image's mean (worst block 7 standard errors)
// with the whole history, 0.1% (worst 3.3) in the default settings, where the history is short near moving emitters.
// Hence a tolerance rather than the block test: the image's mean within kMovingMeanTolerance and no block past
// kMovingWorstBlock standard errors. With the whole history, against this frame's TLAS with the history's sample
// assumed visible, the image grew 290% too bright in 48 frames; against last frame's TLAS, 69%.
TEST_CASE("ReSTIR doesn't lag behind moving lights") {
    static constexpr double kMovingMeanTolerance = 0.025;
    static constexpr double kMovingWorstBlock = 12.0;
    runGpuTest([](GpuContext& gpu) {
        for (const renderer::RealtimeSettings& settings :
             {renderer::RealtimeSettings{},
              renderer::RealtimeSettings{.movingLightHistoryLimit = 20, .spatialReuse = false}}) {
            CAPTURE(settings.spatialReuse);
            const LagResult result = runLagScenario(gpu, movingLights(), settings, 64, false, false);
            MESSAGE(describeLag(movingLights(), result));
            for (const auto& [frame, comparison] : result.checks) {
                CAPTURE(frame);
                CHECK(std::abs(comparison.meanDifference) <= kMovingMeanTolerance);
                CHECK(comparison.worst <= kMovingWorstBlock);
            }
        }
    });
}

// A measurement, not a check (run it by name): every lag scenario's error curve and block tests, in the default
// settings and with temporal reuse alone, converged images for every frame.
TEST_CASE("ReSTIR's lag and settling (measurement)" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        const std::vector<std::pair<std::string, renderer::RealtimeSettings>> configurations = {
            {"temporal and spatial reuse", {}},
            {"temporal reuse alone", {.spatialReuse = false}},
        };
        for (const LagScenario& scenario : {switchedGroup(), flickeringGroup(), movingLights()}) {
            for (const auto& [name, settings] : configurations) {
                const LagResult result = runLagScenario(gpu, scenario, settings, 256, true, false);
                MESSAGE(name, ", ", describeLag(scenario, result));
            }
        }
    });
}

// Demodulation on the Cornell box, whose materials are all Lambertian (no specular layer): the specular output is 0,
// and the diffuse output times the pixel's base color is the direct light, so direct / diffuse is one of the
// materials' base colors wherever light arrives: to half-float precision (2^-11 relative) where the demodulated light
// is a normal half float with room to spare (above 2^-13; the box's direct light is around 1e-3 in stored units).
TEST_CASE("ReSTIR's shading demodulates Lambertian light by the base color") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("cornell_box");
        const renderer::Camera camera = packageCamera(package);
        RestirRunner runner(gpu, package);
        std::mt19937 random(7);
        LightImages last;
        runner.render(camera, {.temporalReuse = false, .spatialReuse = false}, 2, random, last);
        std::vector<float3> colors;
        colors.reserve(package.materials.size());
        for (const scene::Material& material : package.materials) {
            colors.push_back(
                float3{material.baseColorFactor.x, material.baseColorFactor.y, material.baseColorFactor.z});
        }
        size_t lit = 0;
        for (size_t i = 0; i < last.direct.size(); ++i) {
            CAPTURE(i);
            CHECK(last.specular[i].x == 0.0F);
            CHECK(last.specular[i].y == 0.0F);
            CHECK(last.specular[i].z == 0.0F);
            const float4& direct = last.direct[i];
            const float4& diffuse = last.diffuse[i];
            constexpr float kNormal = 1.0F / 8192.0F;
            if (!(diffuse.x > kNormal && diffuse.y > kNormal && diffuse.z > kNormal)) {
                continue;
            }
            ++lit;
            const float3 ratio{direct.x / diffuse.x, direct.y / diffuse.y, direct.z / diffuse.z};
            const bool matches = std::ranges::any_of(colors, [&](const float3& color) {
                for (size_t k = 0; k < 3; ++k) {
                    if (std::abs(ratio[k] - color[k]) > 2e-3F * color[k]) {
                        return false;
                    }
                }
                return true;
            });
            INFO(std::format("direct / diffuse ({:.5f}, {:.5f}, {:.5f})", ratio.x, ratio.y, ratio.z));
            CHECK(matches);
        }
        MESSAGE(lit, " of ", runner.pixels(), " pixels lit and checked");
        CHECK(lit > runner.pixels() / 4);
    });
}

// A measurement, not a check (run it by name; it needs the cooked Sponza): the noise of ReSTIR's initial candidates in
// lit Sponza's courtyard and gallery, per configuration, as the relative variance of one frame's direct light, the sum
// over pixels of each pixel's luminance variance over its sum of squared means (pixel centers, so only the lighting
// varies). With the release timings of each configuration, it gives their efficiency: 1 / (variance x time).
TEST_CASE("ReSTIR's candidate noise in lit Sponza (measurement)" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kSize{.width = 640, .height = 360};
        constexpr uint32_t kFrames = 128;
        static constexpr float kRadiansPerDegree = std::numbers::pi_v<float> / 180.0F;
        // The views the timings use, as --camera x,y,z,yaw,pitch.
        const auto view = [&](float3 position, float yaw, float pitch) {
            return renderer::Camera{
                .viewToWorld = mulAffine(makeTranslation(position),
                                         mulAffine(makeRotation({0.0F, 1.0F, 0.0F}, yaw * kRadiansPerDegree),
                                                   makeRotation({1.0F, 0.0F, 0.0F}, pitch * kRadiansPerDegree))),
                .verticalFov = 60.0F * kRadiansPerDegree};
        };
        const std::array views = {std::pair{"courtyard", view({-9.0F, 1.5F, 0.4F}, -90.0F, 8.0F)},
                                  std::pair{"gallery", view({-1.42F, 4.98F, 2.86F}, 90.0F, 3.0F)}};
        RestirRunner runner(gpu, loadCooked("sponza"), kSize);
        requireOk(runner.scene().addPackage(loadCooked("sponza_lights")));
        using renderer::TriangleSampling;
        const std::vector<std::pair<std::string, renderer::RealtimeSettings>> configurations = {
            {"BVH, 8 + BSDF", {.lightGrid = false}},
            {"grid 32, 8 + BSDF", {}},
            {"grid 16, 8 + BSDF", {.lightGridSlots = 16}},
            {"grid 64, 8 + BSDF", {.lightGridSlots = 64}},
            {"grid 128, 8 + BSDF", {.lightGridSlots = 128}},
            {"grid 32, 8 + BSDF, solid angle", {.triangleSampling = TriangleSampling::SolidAngle}},
            {"grid 32 from 1 m, 8 + BSDF", {.lightGridCellSize = 1.0F}},
            {"grid 32 from 0.5 m, 8 + BSDF", {.lightGridCellSize = 0.5F}},
            {"grid 32 from 0.125 m, 8 + BSDF", {.lightGridCellSize = 0.125F}},
            {"grid 32, 4 + BSDF", {.lightCandidates = 4}},
            {"grid 32, 16 + BSDF", {.lightCandidates = 16}},
            {"grid 32, 8, no BSDF", {.bsdfCandidate = false}},
        };
        for (const auto& [viewName, camera] : views) {
            for (auto [name, settings] : configurations) {
                settings.temporalReuse = false; // the candidates' own noise: one frame's, independent of the last
                settings.spatialReuse = false;
                std::mt19937 random(1);
                LightImages last;
                const std::vector<float4> mean = runner.render(camera, settings, kFrames, random, last, false);
                double variance = 0.0;
                double squares = 0.0;
                for (const float4& pixel : mean) {
                    const double luminance = (0.2126 * pixel.x) + (0.7152 * pixel.y) + (0.0722 * pixel.z);
                    variance += std::max(0.0, static_cast<double>(pixel.w) - (luminance * luminance)) *
                                (static_cast<double>(kFrames) / (kFrames - 1));
                    squares += luminance * luminance;
                }
                MESSAGE(std::format("{}, {}: relative variance {:.4f}; {} grid cells", viewName, name,
                                    variance / squares, last.gridCells));
            }
        }
    });
}
