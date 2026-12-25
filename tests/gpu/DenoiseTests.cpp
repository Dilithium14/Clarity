// The denoiser's first passes (M8 step 4; the design notes, "Testing", GPU 2, 3 and 5):
// temporal accumulation with an uncapped history is exactly the mean of the frames it saw; 10a's input with no history
// reproduces the lit view without the denoiser; and the defaults' bias against the reference, at both indirect
// resolutions, with the firefly clamp on and off.

#include "GhostingSuite.h"
#include "GpuContext.h"
#include "ReferenceRunner.h"
#include "RestirRunner.h"
#include "core/Math.h"
#include "renderer/RealtimeFrame.h"
#include "scene/Package.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <numbers>
#include <optional>
#include <random>
#include <string>
#include <vector>

using namespace vcpt;
using vcpt::test::GpuContext;
using vcpt::test::LightImages;
using vcpt::test::RestirRunner;
using vcpt::test::runGpuTest;

namespace {

constexpr VkExtent2D kSize{.width = 160, .height = 90};
// The bias test's runs: independent seeds and jitter, each warmed up this many still frames (the radiance cache
// warms, and the frame's expectation with it), then measured over as many more.
constexpr uint32_t kBiasRuns = 6;
constexpr uint32_t kBiasFrames = 48;
constexpr VkExtent2D kBias{.width = 80, .height = 60};
constexpr uint32_t kBlock = 10; // the bias test's blocks, 10 x 10 pixels
// The darkest blocks the bias test and its measurements hold, as a share of the mean block's light (decision 0083).
constexpr double kDarkBlock = 0.05;
// The bias test's bound on the mirror corridor's worst visible block (decision 0083: 74 to 86% measured; decision 0085:
// the glossy wall's top edge, the spatial filter's footprint at this size and the adaptive firefly clamp).
constexpr double kCorridorWorstBlock = 1.0;

double luminance(const float4& c) {
    return 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
}

// Per pixel, the difference in luminance relative to the expected pixel's (floored, so black pixels don't divide by
// zero): its mean and 99th percentile, and the largest.
struct Agreement {
    double mean = 0.0;
    double p99 = 0.0;
    double max = 0.0;
};

Agreement compare(const std::vector<float4>& test, const std::vector<float4>& expected) {
    REQUIRE(test.size() == expected.size());
    double floor = 0.0;
    for (const float4& pixel : expected) {
        floor += luminance(pixel);
    }
    floor = std::max(1e-2 * floor / static_cast<double>(expected.size()), 1e-12); // 1% of the image's mean
    std::vector<double> errors(test.size());
    Agreement result;
    for (size_t i = 0; i < test.size(); ++i) {
        errors[i] = std::abs(luminance(test[i]) - luminance(expected[i])) / std::max(luminance(expected[i]), floor);
        result.mean += errors[i] / static_cast<double>(test.size());
        result.max = std::max(result.max, errors[i]);
    }
    const auto p99 = errors.begin() + static_cast<std::ptrdiff_t>(0.99 * static_cast<double>(errors.size() - 1));
    std::ranges::nth_element(errors, p99);
    result.p99 = *p99;
    return result;
}

// One run of `frames` still frames from the package's camera, pixel centers (identical decisions in every run with
// the same seed), in a runner of its own (the radiance cache starts cold).
LightImages stillRun(GpuContext& gpu, const std::string& scene, const renderer::RealtimeSettings& settings,
                     uint32_t frames, VkExtent2D size = kSize, bool jitter = false, uint32_t randomSeed = 1) {
    const scene::Package package = test::loadCooked(scene);
    RestirRunner runner(gpu, package, size);
    std::mt19937 random(randomSeed);
    LightImages images;
    runner.render(test::packageCamera(package), settings, frames, random, images, jitter);
    return images;
}

// The denoiser with nothing in it that biases: no clamp, no history cap within the run, no spatial filter.
renderer::RealtimeSettings uncapped(uint32_t seed) {
    return {.seed = seed,
            .fireflyClamp = false,
            .diffuseHistory = 1U << 20,
            .specularHistoryMin = 1U << 20,
            .specularHistoryMax = 1U << 20,
            .spatialFilterIterations = 0};
}

} // namespace

TEST_CASE("the denoiser's temporal accumulation with an uncapped history is the plain mean of its inputs") {
    runGpuTest([](GpuContext& gpu) {
        constexpr uint32_t kFrames = 24;
        for (const std::string scene : {"cornell_box", "light_groups", "mirror_corridor"}) {
            CAPTURE(scene);
            // Within one run: each slow history against the mean of the inputs it took (two runs don't see the same
            // frames: the radiance cache and the light grid claim slots by atomics, in an order timing decides).
            const LightImages run = stillRun(gpu, scene, uncapped(3), kFrames);
            for (size_t s = 0; s < 2; ++s) {
                CAPTURE(s);
                const Agreement agreement = compare(run.history[s], run.denoiseInputMean[s]);
                MESSAGE(scene, std::string(s == 0 ? " diffuse" : " specular"), ": after ", kFrames,
                        " frames, per-pixel relative difference from the inputs' mean: mean ", agreement.mean, ", p99 ",
                        agreement.p99, ", max ", agreement.max);
                CHECK(agreement.mean < 1e-3);
                CHECK(agreement.p99 < 5e-3);
            }
            // Every pixel that shows a surface kept all its frames (those that show none never start a history).
            size_t broken = 0;
            for (const float4& pixel : run.history[0]) {
                broken += pixel.w != 0.0F && pixel.w != static_cast<float>(kFrames) ? 1 : 0;
            }
            CHECK(broken == 0);
        }
    });
}

TEST_CASE("the denoiser's input with no history reproduces the lit view without the denoiser") {
    runGpuTest([](GpuContext& gpu) {
        for (const std::string scene : {"cornell_box", "light_groups", "mirror_corridor"}) {
            CAPTURE(scene);
            // The denoiser's input against the lit view, without the final resolve (on by default since M8 step 8c),
            // whose clipping on the first still frames amplifies the two runs' rounding on noisy near-mirrors.
            const LightImages plain = stillRun(gpu, scene, {.seed = 5, .denoise = false, .resolve = false}, 4);
            renderer::RealtimeSettings alone = uncapped(5);
            alone.temporalAccumulation = false;
            alone.resolve = false;
            const LightImages input = stillRun(gpu, scene, alone, 4);
            const Agreement agreement = compare(input.radiance, plain.radiance);
            MESSAGE(scene, ": per-pixel relative difference from the lit view: mean ", agreement.mean, ", p99 ",
                    agreement.p99, ", max ", agreement.max);
            CHECK(agreement.mean < 1e-3);
            CHECK(agreement.p99 < 5e-3);
        }
    });
}

// The denoiser's own bias: for a still camera, the mean of independent runs' last denoised frames (each run its own
// seed and jitter) against the real-time frame's own expectation, the mean of the same runs' frames without the
// denoiser, both after a warm-up (the radiance cache's warming moves the frame's expectation for a few dozen frames).
// That separates it from the real-time frame's bias against the reference, which M7's tests hold at their resolutions;
// at 80 x 60 the radiance cache's footprint-sized cells bias the frame itself by a few percent (the Cornell box -4.1%,
// light_groups +1.9% without the denoiser), which this test would otherwise blame on it. One test case per scene, each
// its own ctest entry, so they run in parallel (together, one entry neared its 600 s guard in debug).
namespace {

void checkDenoiserBias(const std::string& scene) {
    runGpuTest([&scene](GpuContext& gpu) {
        // The image mean's relative difference, the worst visible 10 x 10 block's, and the blocks' light-weighted mean
        // |difference| (decision 0083). Blocks holding under kDarkBlock of the mean block's light are left out: a
        // relative difference there is a few thousandths of a unit of light over 100 pixels, invisible, and before this
        // it was what the worst block and the noise floor measured (the mirror corridor's floor 3233% from one firefly;
        // a half-resolution block 1011% where the truth held 3e-6 of the mean block's light).
        struct Difference {
            double image = 0.0;
            double worstBlock = 0.0;
            double weighted = 0.0;
        };
        const auto difference = [&](const std::vector<float4>& test, const std::vector<float4>& truth) {
            double sumTest = 0.0;
            double sumTruth = 0.0;
            for (size_t i = 0; i < test.size(); ++i) {
                sumTest += luminance(test[i]);
                sumTruth += luminance(truth[i]);
            }
            const double meanBlock = sumTruth * static_cast<double>(kBlock * kBlock) / static_cast<double>(test.size());
            Difference result{.image = sumTest / sumTruth - 1.0};
            double weightedSum = 0.0;
            double weights = 0.0;
            for (uint32_t by = 0; by < kBias.height / kBlock; ++by) {
                for (uint32_t bx = 0; bx < kBias.width / kBlock; ++bx) {
                    double blockTest = 0.0;
                    double blockTruth = 0.0;
                    for (uint32_t y = by * kBlock; y < (by + 1) * kBlock; ++y) {
                        for (uint32_t x = bx * kBlock; x < (bx + 1) * kBlock; ++x) {
                            blockTest += luminance(test[y * kBias.width + x]);
                            blockTruth += luminance(truth[y * kBias.width + x]);
                        }
                    }
                    if (blockTruth > kDarkBlock * meanBlock) {
                        result.worstBlock = std::max(result.worstBlock, std::abs(blockTest / blockTruth - 1.0));
                        weightedSum += std::abs(blockTest - blockTruth);
                        weights += blockTruth;
                    }
                }
            }
            result.weighted = weights > 0.0 ? weightedSum / weights : 0.0;
            return result;
        };
        {
            CAPTURE(scene);
            // The mean over kBiasRuns runs (seeds from `first`) of their last frame or their frames' mean, each run
            // warmed up kBiasFrames frames past the still delay, then measured over as many.
            const auto runs = [&](const renderer::RealtimeSettings& base, bool lastFrame, uint32_t first) {
                std::vector<float4> mean(size_t{kBias.width} * kBias.height, float4{});
                for (uint32_t run = first; run < first + kBiasRuns; ++run) {
                    renderer::RealtimeSettings settings = base;
                    settings.seed = 100 + run;
                    // The denoiser's output, not the final resolve's (on by default since M8 step 8c): the resolve's
                    // weights and clipping change the undenoised expectation's mean far more than the denoised frame's
                    // (the mirror corridor's by about a third), and its own gain has its own test.
                    settings.resolve = false;
                    const scene::Package package = test::loadCooked(scene);
                    RestirRunner runner(gpu, package, kBias);
                    std::mt19937 random(7 + run);
                    LightImages images;
                    const renderer::Camera camera = test::packageCamera(package);
                    runner.readImages(false);
                    // Past the still delay (decision 0104), so the measured frames are still accumulation's.
                    runner.render(camera, settings, settings.stillAccumulationDelay + kBiasFrames, random, images,
                                  true);
                    runner.readImages(true);
                    runner.render(camera, settings, kBiasFrames, random, images, true, true);
                    const std::vector<float4>& source = lastFrame ? images.radiance : images.litMean;
                    for (size_t i = 0; i < mean.size(); ++i) {
                        for (int c = 0; c < 3; ++c) {
                            mean[i][c] += source[i][c] / static_cast<float>(kBiasRuns);
                        }
                    }
                }
                return mean;
            };
            const std::vector<float4> expectation = runs({.denoise = false}, false, 0);
            // The measurement's own noise: the defaults' runs against an independent set of the same.
            const std::vector<float4> defaults = runs({}, true, 0);
            const Difference floor = difference(runs({}, true, 1000), defaults);
            MESSAGE(std::format("{}, noise floor (the defaults against independent runs of themselves): image mean "
                                "{:+.2f}%, worst visible block {:.1f}%, light-weighted blocks {:.2f}%",
                                scene, 100.0 * floor.image, 100.0 * floor.worstBlock, 100.0 * floor.weighted));
            // Half resolution is measured against the full-resolution frame: what its fill stands in for.
            const std::array configurations = {
                std::pair{std::string("defaults, full-resolution indirect"), renderer::RealtimeSettings{}},
                std::pair{std::string("defaults, half-resolution indirect"),
                          renderer::RealtimeSettings{.indirectResolution = renderer::IndirectResolution::HalfRotating}},
                std::pair{std::string("no firefly clamp"), renderer::RealtimeSettings{.fireflyClamp = false}},
                std::pair{std::string("the fixed firefly clamp"),
                          renderer::RealtimeSettings{.adaptiveFireflyScale = 0.0F}},
                // The clamp's limit is exposure-relative: at the tests' exposure of 1 it never engages; at EV100 3
                // (an exposure of about 10, as dim scenes get) it does.
                std::pair{std::string("firefly clamp at EV100 3"), renderer::RealtimeSettings{.ev100 = 3.0F}},
                std::pair{std::string("no firefly clamp at EV100 3"),
                          renderer::RealtimeSettings{.ev100 = 3.0F, .fireflyClamp = false}},
                // The spatial filter's share (M8 step 5): without it, and with SVGF's feedback (off by default).
                std::pair{std::string("no spatial filter"), renderer::RealtimeSettings{.spatialFilterIterations = 0}},
                std::pair{std::string("the spatial filter with feedback (off by default)"),
                          renderer::RealtimeSettings{.spatialFilterFeedback = true}},
            };
            for (const auto& [name, settings] : configurations) {
                CAPTURE(name);
                const std::vector<float4> denoised =
                    name.starts_with("defaults, full") ? defaults : runs(settings, true, 0);
                const Difference bias = difference(denoised, expectation);
                MESSAGE(std::format("{}, {}: image mean {:+.2f}%, worst visible block {:.1f}%, light-weighted blocks "
                                    "{:.2f}% against the real-time frame's own mean",
                                    scene, name, 100.0 * bias.image, 100.0 * bias.worstBlock, 100.0 * bias.weighted));
                if (name.ends_with("(off by default)")) {
                    continue; // reported, not held
                }
                // Bounds from the measurements (decisions 0061 and 0083): the image mean within 3% (the defaults 0.0 to
                // 2.7%); the light-weighted block error within twice the floor's plus 2% (the defaults 2.4 to 3.5%, the
                // floors 1.0 to 6.2%); the worst visible block within twice the floor's plus 10%, except the mirror
                // corridor's, held at kCorridorWorstBlock: a real bias at the glossy wall's top edge against the sky
                // (block (2, 1), 70 to 80% at 6, 16 and 32 runs alike), at this size mostly the spatial filter's
                // footprint, which spans the frame, and at 320 x 240 the adaptive firefly clamp's -25% (decision 0085).
                CHECK(std::abs(bias.image) < 0.03);
                CHECK(bias.weighted < 2.0 * floor.weighted + 0.02);
                CHECK(bias.worstBlock <
                      (scene == "mirror_corridor" ? kCorridorWorstBlock : 2.0 * floor.worstBlock + 0.10));
            }
        }
    });
}

} // namespace

TEST_CASE("the denoiser's temporal accumulation stays within its measured bias of the real-time frame: cornell_box") {
    checkDenoiserBias("cornell_box");
}

TEST_CASE("the denoiser's temporal accumulation stays within its measured bias of the real-time frame: light_groups") {
    checkDenoiserBias("light_groups");
}

TEST_CASE(
    "the denoiser's temporal accumulation stays within its measured bias of the real-time frame: mirror_corridor") {
    checkDenoiserBias("mirror_corridor");
}

// A measurement, not a check (run it by name, in release; it needs the cooked Sponza): still-scene accumulation (M8
// step 6d). Lit Sponza's courtyard at 1440p, held still for 512 frames with it off and on, the lit output against the
// reference's whole light at frames 32, 128 and 512: the displayed RMSE at the exposure metered on the reference (its
// mean at 0.18), the image mean, and the mean |relative difference| of 16 x 16 blocks; then the camera moves 1 cm and
// holds still again, scored against the moved pose's reference 1, 8 and 32 frames after the move.
TEST_CASE("the denoiser's still-scene accumulation (measurement)" * doctest::skip()) {
    static constexpr float kRadiansPerDegree = std::numbers::pi_v<float> / 180.0F;
    static constexpr VkExtent2D kStillSize{.width = 2560, .height = 1440};
    static constexpr uint32_t kReferenceSamples = 2048;
    runGpuTest([](GpuContext& gpu) {
        const auto courtyard = [](float dz) {
            return renderer::Camera{
                .viewToWorld = mulAffine(makeTranslation({-9.0F, 1.5F, 0.4F + dz}),
                                         mulAffine(makeRotation({0.0F, 1.0F, 0.0F}, -90.0F * kRadiansPerDegree),
                                                   makeRotation({1.0F, 0.0F, 0.0F}, 8.0F * kRadiansPerDegree))),
                .verticalFov = 60.0F * kRadiansPerDegree};
        };
        const scene::Package sponza = test::loadCooked("sponza");
        const scene::Package lights = test::loadCooked("sponza_lights");
        const auto truthAt = [&](float dz) {
            test::ReferenceRunner reference(gpu, sponza, kStillSize);
            test::requireOk(reference.scene().addPackage(lights, {.name = "sponza_lights"}));
            const test::Means means = reference.render(courtyard(dz), {}, kReferenceSamples);
            std::vector<double> light(means.direct.size());
            for (size_t i = 0; i < light.size(); ++i) {
                light[i] = luminance(means.emission[i]) + luminance(means.direct[i]) + luminance(means.indirect[i]);
            }
            return light;
        };
        const std::vector<double> still = truthAt(0.0F);
        const std::vector<double> moved = truthAt(0.01F);
        const auto score = [&](const std::vector<float4>& ours, const std::vector<double>& truth) {
            double truthSum = 0.0;
            double oursSum = 0.0;
            for (size_t i = 0; i < truth.size(); ++i) {
                truthSum += truth[i];
                oursSum += luminance(ours[i]);
            }
            const double exposure = 0.18 * static_cast<double>(truth.size()) / truthSum;
            const auto shown = [&](double value) {
                const double x = std::clamp(value * exposure, 0.0, 1.0);
                return x <= 0.0031308 ? 12.92 * x : (1.055 * std::pow(x, 1.0 / 2.4)) - 0.055;
            };
            double squares = 0.0;
            for (size_t i = 0; i < truth.size(); ++i) {
                const double d = shown(luminance(ours[i])) - shown(truth[i]);
                squares += d * d;
            }
            constexpr uint32_t kStillBlock = 16;
            double blockError = 0.0;
            double blocks = 0.0;
            for (uint32_t by = 0; by + kStillBlock <= kStillSize.height; by += kStillBlock) {
                for (uint32_t bx = 0; bx + kStillBlock <= kStillSize.width; bx += kStillBlock) {
                    double a = 0.0;
                    double b = 0.0;
                    for (uint32_t y = by; y < by + kStillBlock; ++y) {
                        for (uint32_t x = bx; x < bx + kStillBlock; ++x) {
                            const size_t i = (size_t{y} * kStillSize.width) + x;
                            a += luminance(ours[i]);
                            b += truth[i];
                        }
                    }
                    if (b > 0.0) {
                        blockError += std::abs(a / b - 1.0);
                        blocks += 1.0;
                    }
                }
            }
            return std::format("displayed RMSE {:.4f}, image mean {:+.2f}%, block error {:.2f}%",
                               std::sqrt(squares / static_cast<double>(truth.size())),
                               100.0 * (oursSum / truthSum - 1.0), 100.0 * blockError / std::max(blocks, 1.0));
        };
        for (const bool accumulate : {false, true}) {
            renderer::RealtimeSettings settings;
            settings.stillAccumulation = accumulate;
            RestirRunner runner(gpu, sponza, kStillSize, {.name = "sponza", .emitterPieceSize = 1.0F});
            test::requireOk(runner.scene().addPackage(lights, {.name = "sponza_lights", .emitterPieceSize = 1.0F}));
            std::mt19937 random(5);
            LightImages last;
            uint32_t frames = 0;
            const auto advance = [&](float dz, uint32_t until, bool read) {
                runner.readImages(false);
                if (until - frames > 1) {
                    runner.render(courtyard(dz), settings, until - frames - 1, random, last, true, frames > 0);
                }
                runner.readImages(read);
                runner.render(courtyard(dz), settings, 1, random, last, true, true);
                frames = until;
            };
            const char* name = accumulate ? "still-scene accumulation" : "without";
            for (const uint32_t checkpoint : {32U, 128U, 512U}) {
                advance(0.0F, checkpoint, true);
                double length = 0.0;
                for (const float4& texel : last.history[0]) {
                    length += texel.w;
                }
                MESSAGE(std::format("{}, frame {}: {}; mean diffuse history {:.1f} frames", name, checkpoint,
                                    score(last.radiance, still),
                                    length / static_cast<double>(std::max<size_t>(last.history[0].size(), 1))));
            }
            for (const uint32_t after : {1U, 8U, 32U}) {
                advance(0.01F, 512 + after, true);
                MESSAGE(std::format("{}, {} frames after a 1 cm move: {}", name, after, score(last.radiance, moved)));
            }
        }
    });
}

// A measurement, not a check (run it by name, in release; it needs the cooked Sponza): the firefly clamps across lit
// Sponza's well-lit views (decision 0082: a fixed limit low enough for the dark roof spoiled the light elsewhere). The
// courtyard and the arcade at 1440p, still, the mean of frames 31 to 60 of the lit output against the reference's whole
// light: the image mean and the mean |relative difference| of 16 x 16 blocks, per clamp.
TEST_CASE("the firefly clamps across lit Sponza (measurement)" * doctest::skip()) {
    static constexpr float kRadiansPerDegree = std::numbers::pi_v<float> / 180.0F;
    static constexpr VkExtent2D kClampSize{.width = 2560, .height = 1440};
    runGpuTest([](GpuContext& gpu) {
        const auto camera = [](float3 position, float yaw, float pitch) {
            return renderer::Camera{
                .viewToWorld = mulAffine(makeTranslation(position),
                                         mulAffine(makeRotation({0.0F, 1.0F, 0.0F}, yaw * kRadiansPerDegree),
                                                   makeRotation({1.0F, 0.0F, 0.0F}, pitch * kRadiansPerDegree))),
                .verticalFov = 60.0F * kRadiansPerDegree};
        };
        const std::array views = {std::pair{"courtyard", camera({-9.0F, 1.5F, 0.4F}, -90.0F, 8.0F)},
                                  std::pair{"arcade", camera({-10.0F, 1.6F, -3.75F}, -90.0F, 5.0F)}};
        const scene::Package sponza = test::loadCooked("sponza");
        const scene::Package lights = test::loadCooked("sponza_lights");
        const auto clamp = [](bool on, float limit, float adaptive) {
            renderer::RealtimeSettings settings;
            settings.fireflyClamp = on;
            settings.fireflyLimit = limit;
            settings.adaptiveFireflyScale = adaptive;
            return settings;
        };
        const std::array variants = {std::pair{clamp(true, 64.0F, 0.0F), "fixed at 64"},
                                     std::pair{clamp(true, 1.0F, 0.0F), "fixed at 1"},
                                     std::pair{clamp(false, 64.0F, 0.0F), "none"},
                                     std::pair{clamp(true, 64.0F, 4.0F), "adaptive at 4"},
                                     std::pair{clamp(true, 64.0F, 8.0F), "adaptive at 8"},
                                     std::pair{clamp(true, 64.0F, 16.0F), "adaptive at 16"},
                                     std::pair{[&] {
                                                   renderer::RealtimeSettings settings = clamp(true, 64.0F, 16.0F);
                                                   settings.fireflyClampNearMirrors = false;
                                                   return settings;
                                               }(),
                                               "adaptive at 16, near-mirrors uncut"}};
        for (const auto& [viewName, view] : views) {
            test::ReferenceRunner reference(gpu, sponza, kClampSize);
            test::requireOk(reference.scene().addPackage(lights, {.name = "sponza_lights"}));
            const test::Means means = reference.render(view, {}, 2048);
            std::vector<double> truth(means.direct.size());
            for (size_t i = 0; i < truth.size(); ++i) {
                truth[i] = luminance(means.emission[i]) + luminance(means.direct[i]) + luminance(means.indirect[i]);
            }
            for (const auto& [settings, name] : variants) {
                RestirRunner runner(gpu, sponza, kClampSize, {.name = "sponza", .emitterPieceSize = 1.0F});
                test::requireOk(runner.scene().addPackage(lights, {.name = "sponza_lights", .emitterPieceSize = 1.0F}));
                std::mt19937 random(3);
                LightImages last;
                runner.readImages(false);
                runner.render(view, settings, 30, random, last);
                runner.readImages(true);
                runner.render(view, settings, 30, random, last, true, true);
                double oursSum = 0.0;
                double truthSum = 0.0;
                for (size_t i = 0; i < truth.size(); ++i) {
                    oursSum += luminance(last.litMean[i]);
                    truthSum += truth[i];
                }
                constexpr uint32_t kClampBlock = 16;
                double blockError = 0.0;
                double blocks = 0.0;
                for (uint32_t by = 0; by + kClampBlock <= kClampSize.height; by += kClampBlock) {
                    for (uint32_t bx = 0; bx + kClampBlock <= kClampSize.width; bx += kClampBlock) {
                        double a = 0.0;
                        double b = 0.0;
                        for (uint32_t y = by; y < by + kClampBlock; ++y) {
                            for (uint32_t x = bx; x < bx + kClampBlock; ++x) {
                                const size_t i = (size_t{y} * kClampSize.width) + x;
                                a += luminance(last.litMean[i]);
                                b += truth[i];
                            }
                        }
                        if (b > 0.0) {
                            blockError += std::abs(a / b - 1.0);
                            blocks += 1.0;
                        }
                    }
                }
                MESSAGE(std::format("{}, {}: image mean {:+.2f}%, block error {:.2f}%", viewName, name,
                                    100.0 * (oursSum / truthSum - 1.0), 100.0 * blockError / std::max(blocks, 1.0)));
            }
        }
    });
}

// A measurement, not a check (run it by name): where half-resolution indirect's worst blocks lie in the mirror corridor
// against the real-time frame's own mean (decision 0082: the adaptive firefly clamp took the corridor's noise floor
// from 3233% to 242%, so a 1010% block at half resolution, hidden by the floor until then, shows). The worst blocks'
// positions, their luminance with and without the denoiser, and each side's diffuse and specular shares.
TEST_CASE("half-resolution indirect's worst blocks in the mirror corridor (measurement)" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = test::loadCooked("mirror_corridor");
        const renderer::Camera camera = test::packageCamera(package);
        const auto mean = [&](const renderer::RealtimeSettings& base, bool lastFrame) {
            std::vector<float4> sum(size_t{kBias.width} * kBias.height, float4{});
            for (uint32_t run = 0; run < kBiasRuns; ++run) {
                renderer::RealtimeSettings settings = base;
                settings.seed = 100 + run;
                RestirRunner runner(gpu, package, kBias);
                std::mt19937 random(7 + run);
                LightImages images;
                runner.readImages(false);
                runner.render(camera, settings, kBiasFrames, random, images, true);
                runner.readImages(true);
                runner.render(camera, settings, kBiasFrames, random, images, true, true);
                const std::vector<float4>& source = lastFrame ? images.radiance : images.litMean;
                for (size_t i = 0; i < sum.size(); ++i) {
                    for (int c = 0; c < 3; ++c) {
                        sum[i][c] += source[i][c] / static_cast<float>(kBiasRuns);
                    }
                }
            }
            return sum;
        };
        const std::vector<float4> truth = mean({.denoise = false}, false);
        const std::vector<float4> half = mean({.indirectResolution = renderer::IndirectResolution::HalfRotating}, true);
        const std::vector<float4> full = mean({}, true);
        struct Block {
            uint32_t x = 0;
            uint32_t y = 0;
            double half = 0.0;
            double full = 0.0;
            double truth = 0.0;
        };
        std::vector<Block> blocks;
        double frameTruth = 0.0;
        for (uint32_t by = 0; by < kBias.height / kBlock; ++by) {
            for (uint32_t bx = 0; bx < kBias.width / kBlock; ++bx) {
                Block block{.x = bx, .y = by};
                for (uint32_t y = by * kBlock; y < (by + 1) * kBlock; ++y) {
                    for (uint32_t x = bx * kBlock; x < (bx + 1) * kBlock; ++x) {
                        const size_t i = (size_t{y} * kBias.width) + x;
                        block.half += luminance(half[i]);
                        block.full += luminance(full[i]);
                        block.truth += luminance(truth[i]);
                    }
                }
                frameTruth += block.truth;
                blocks.push_back(block);
            }
        }
        frameTruth /= static_cast<double>(blocks.size());
        std::ranges::sort(blocks, [](const Block& a, const Block& b) {
            return std::abs(a.half / std::max(a.truth, 1e-12) - 1.0) >
                   std::abs(b.half / std::max(b.truth, 1e-12) - 1.0);
        });
        for (size_t k = 0; k < std::min<size_t>(blocks.size(), 6); ++k) {
            const Block& b = blocks[k];
            MESSAGE(std::format("block ({}, {}): truth {:.4g} ({:.3f} of the mean block), half {:+.0f}%, full {:+.0f}%",
                                b.x, b.y, b.truth, b.truth / frameTruth, 100.0 * (b.half / b.truth - 1.0),
                                100.0 * (b.full / b.truth - 1.0)));
        }
    });
}

// A measurement, not a check (run it by name): which of M8's recent defaults moved the mirror corridor's worst visible
// block against the real-time frame's own mean (decision 0082: 36 to 50% at step 5). The bias test's runs and
// block metric (blocks under kDarkBlock of the mean block left out), with each recent default turned off in turn.
TEST_CASE("the mirror corridor's denoiser bias by recent default (measurement)" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = test::loadCooked("mirror_corridor");
        const renderer::Camera camera = test::packageCamera(package);
        const auto mean = [&](const renderer::RealtimeSettings& base, bool lastFrame) {
            std::vector<float4> sum(size_t{kBias.width} * kBias.height, float4{});
            for (uint32_t run = 0; run < kBiasRuns; ++run) {
                renderer::RealtimeSettings settings = base;
                settings.seed = 100 + run;
                RestirRunner runner(gpu, package, kBias);
                std::mt19937 random(7 + run);
                LightImages images;
                runner.readImages(false);
                runner.render(camera, settings, kBiasFrames, random, images, true);
                runner.readImages(true);
                runner.render(camera, settings, kBiasFrames, random, images, true, true);
                const std::vector<float4>& source = lastFrame ? images.radiance : images.litMean;
                for (size_t i = 0; i < sum.size(); ++i) {
                    for (int c = 0; c < 3; ++c) {
                        sum[i][c] += source[i][c] / static_cast<float>(kBiasRuns);
                    }
                }
            }
            return sum;
        };
        const auto worst = [&](const std::vector<float4>& test, const std::vector<float4>& truth) {
            double total = 0.0;
            for (const float4& t : truth) {
                total += luminance(t);
            }
            const double meanBlock = total * static_cast<double>(kBlock * kBlock) / static_cast<double>(truth.size());
            double worstBlock = 0.0;
            std::string where;
            for (uint32_t by = 0; by < kBias.height / kBlock; ++by) {
                for (uint32_t bx = 0; bx < kBias.width / kBlock; ++bx) {
                    double a = 0.0;
                    double b = 0.0;
                    for (uint32_t y = by * kBlock; y < (by + 1) * kBlock; ++y) {
                        for (uint32_t x = bx * kBlock; x < (bx + 1) * kBlock; ++x) {
                            a += luminance(test[(size_t{y} * kBias.width) + x]);
                            b += luminance(truth[(size_t{y} * kBias.width) + x]);
                        }
                    }
                    if (b > kDarkBlock * meanBlock && std::abs(a / b - 1.0) > worstBlock) {
                        worstBlock = std::abs(a / b - 1.0);
                        where = std::format("({}, {}) at {:.3f} of the mean block", bx, by, b / meanBlock);
                    }
                }
            }
            return std::format("worst block {:+.1f}% {}", 100.0 * worstBlock, where);
        };
        const auto with = [](auto&& change) {
            renderer::RealtimeSettings settings;
            change(settings);
            return settings;
        };
        const std::vector<float4> truth = mean(with([](renderer::RealtimeSettings& s) { s.denoise = false; }), false);
        const std::array variants = {
            std::pair{with([](renderer::RealtimeSettings&) {}), "defaults"},
            std::pair{with([](renderer::RealtimeSettings& s) { s.restirGi = false; }), "no ReSTIR GI"},
            std::pair{with([](renderer::RealtimeSettings& s) { s.historyFixFrames = 0; }), "no history fix"},
            std::pair{with([](renderer::RealtimeSettings& s) { s.stillAccumulation = false; }),
                      "no still-scene accumulation"},
            std::pair{with([](renderer::RealtimeSettings& s) { s.spatialFilterSymmetricStop = false; }),
                      "no symmetric stop"},
            std::pair{with([](renderer::RealtimeSettings& s) { s.spatialFilterHistoryDeviation = false; }),
                      "no history deviation"},
            std::pair{with([](renderer::RealtimeSettings& s) { s.adaptiveFireflyScale = 0.0F; }), "the fixed clamp"},
            std::pair{with([](renderer::RealtimeSettings& s) {
                          s.restirGi = false;
                          s.historyFixFrames = 0;
                          s.stillAccumulation = false;
                          s.spatialFilterSymmetricStop = false;
                          s.spatialFilterHistoryDeviation = false;
                          s.adaptiveFireflyScale = 0.0F;
                      }),
                      "all of them off"},
        };
        for (const auto& [settings, name] : variants) {
            MESSAGE(std::format("{}: {}", name, worst(mean(settings, true), truth)));
        }
    });
}

// A measurement, not a check (run it by name): whether the mirror corridor's large visible blocks in the denoiser's
// bias test are bias or noise (decision 0083). The defaults' last frame against the real-time frame's own mean, at 6,
// 16 and 32 runs a side: a bias holds as runs grow, noise falls with their square root. Blocks holding under 5% of the
// mean block's light left out; the worst block and the light-weighted mean |difference| of blocks.
TEST_CASE("the mirror corridor's denoiser bias by run count (measurement)" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = test::loadCooked("mirror_corridor");
        const renderer::Camera camera = test::packageCamera(package);
        const auto runOne = [&](const renderer::RealtimeSettings& base, bool lastFrame, uint32_t run) {
            renderer::RealtimeSettings settings = base;
            settings.seed = 100 + run;
            RestirRunner runner(gpu, package, kBias);
            std::mt19937 random(7 + run);
            LightImages images;
            runner.readImages(false);
            runner.render(camera, settings, kBiasFrames, random, images, true);
            runner.readImages(true);
            runner.render(camera, settings, kBiasFrames, random, images, true, true);
            return lastFrame ? images.radiance : images.litMean;
        };
        constexpr uint32_t kMostRuns = 32;
        std::vector<std::vector<float4>> truthRuns;
        std::vector<std::vector<float4>> denoisedRuns;
        for (uint32_t run = 0; run < kMostRuns; ++run) {
            truthRuns.push_back(runOne({.denoise = false}, false, run));
            denoisedRuns.push_back(runOne({}, true, 1000 + run));
        }
        for (const uint32_t runs : {6U, 16U, 32U}) {
            std::vector<double> truth(size_t{kBias.width} * kBias.height, 0.0);
            std::vector<double> denoised(truth.size(), 0.0);
            for (uint32_t r = 0; r < runs; ++r) {
                for (size_t i = 0; i < truth.size(); ++i) {
                    truth[i] += luminance(truthRuns[r][i]) / runs;
                    denoised[i] += luminance(denoisedRuns[r][i]) / runs;
                }
            }
            double total = 0.0;
            for (const double t : truth) {
                total += t;
            }
            const double meanBlock = total * static_cast<double>(kBlock * kBlock) / static_cast<double>(truth.size());
            double worst = 0.0;
            std::string where;
            double weighted = 0.0;
            double weights = 0.0;
            for (uint32_t by = 0; by < kBias.height / kBlock; ++by) {
                for (uint32_t bx = 0; bx < kBias.width / kBlock; ++bx) {
                    double a = 0.0;
                    double b = 0.0;
                    for (uint32_t y = by * kBlock; y < (by + 1) * kBlock; ++y) {
                        for (uint32_t x = bx * kBlock; x < (bx + 1) * kBlock; ++x) {
                            a += denoised[(size_t{y} * kBias.width) + x];
                            b += truth[(size_t{y} * kBias.width) + x];
                        }
                    }
                    if (b > 0.05 * meanBlock) {
                        weighted += std::abs(a - b);
                        weights += b;
                        if (std::abs(a / b - 1.0) > worst) {
                            worst = std::abs(a / b - 1.0);
                            where = std::format("({}, {}) at {:.3f} of the mean block", bx, by, b / meanBlock);
                        }
                    }
                }
            }
            MESSAGE(std::format("{} runs: worst block {:.1f}% {}, light-weighted block error {:.2f}%", runs,
                                100.0 * worst, where, 100.0 * weighted / weights));
            // With VCPT_DUMP_DIR set: both means as 8-bit PPMs, exposed so the frame's mean pixel shows at 0.18.
            const std::optional<std::string> dir = test::ghosting::environmentVariable("VCPT_DUMP_DIR");
            if (dir && runs == kMostRuns) {
                const double exposure = 0.18 * static_cast<double>(truth.size()) / total;
                for (const auto& [image, name] : {std::pair{&truth, "truth"}, std::pair{&denoised, "denoised"}}) {
                    std::ofstream file(std::filesystem::path(*dir) / std::format("corridor-{}.ppm", name),
                                       std::ios::binary);
                    file << "P6\n" << kBias.width << " " << kBias.height << "\n255\n";
                    for (const double value : *image) {
                        const double x = std::clamp(value * exposure, 0.0, 1.0);
                        const auto byte = static_cast<char>(std::lround(255.0 * std::pow(x, 1.0 / 2.2)));
                        file << byte << byte << byte;
                    }
                }
            }
        }
    });
}

// A measurement, not a check (run it by name): what the mirror corridor's block (2, 1) (decision 0083) comes from: the
// glossy wall's top edge against the open sky (the camera looks along +z, so +x is on the image's left), its specular
// the end light's reflection, partly by way of the mirror. The denoised last frame against the real-time frame's own
// mean, 16 runs a side, jittered as the bias test is, with the denoiser's stages taken out one by one, at the bias
// test's 80 x 60 and at four times that, where the spatial filter's footprint (65 pixels at its widest stride) covers
// a quarter as much of the frame (decision 0085).
TEST_CASE("the mirror corridor's glossy block by denoiser stage (measurement)" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = test::loadCooked("mirror_corridor");
        const renderer::Camera camera = test::packageCamera(package);
        static constexpr uint32_t kJitterRuns = 16;
        for (const uint32_t scale : {1U, 4U}) {
            const VkExtent2D extent{.width = kBias.width * scale, .height = kBias.height * scale};
            const uint32_t side = kBlock * scale;
            const auto mean = [&](const renderer::RealtimeSettings& base, bool lastFrame, bool jitter) {
                std::vector<double> sum(size_t{extent.width} * extent.height, 0.0);
                for (uint32_t run = 0; run < kJitterRuns; ++run) {
                    renderer::RealtimeSettings settings = base;
                    settings.seed = 100 + run;
                    RestirRunner runner(gpu, package, extent);
                    std::mt19937 random(7 + run);
                    LightImages images;
                    runner.readImages(false);
                    runner.render(camera, settings, kBiasFrames, random, images, jitter);
                    runner.readImages(true);
                    runner.render(camera, settings, kBiasFrames, random, images, jitter, true);
                    const std::vector<float4>& source = lastFrame ? images.radiance : images.litMean;
                    for (size_t i = 0; i < sum.size(); ++i) {
                        sum[i] += luminance(source[i]) / kJitterRuns;
                    }
                }
                return sum;
            };
            const auto block = [&](const std::vector<double>& image, uint32_t bx, uint32_t by) {
                double s = 0.0;
                for (uint32_t y = by * side; y < (by + 1) * side; ++y) {
                    for (uint32_t x = bx * side; x < (bx + 1) * side; ++x) {
                        s += image[(size_t{y} * extent.width) + x];
                    }
                }
                return s;
            };
            const std::vector<double> truth = mean({.denoise = false}, false, true);
            const auto with = [](auto change) {
                renderer::RealtimeSettings settings;
                change(settings);
                return settings;
            };
            const std::array variants = {
                std::pair{with([](renderer::RealtimeSettings&) {}), "denoised"},
                std::pair{with([](renderer::RealtimeSettings& s) { s.spatialFilterIterations = 0; }),
                          "without the spatial filter"},
                std::pair{with([](renderer::RealtimeSettings& s) {
                              s.spatialFilterIterations = 0;
                              s.fireflyClamp = false;
                          }),
                          "neither it nor the firefly clamp"},
                std::pair{with([](renderer::RealtimeSettings& s) {
                              s.spatialFilterIterations = 0;
                              s.temporalAccumulation = false;
                          }),
                          "neither it nor temporal accumulation"},
                std::pair{with([](renderer::RealtimeSettings& s) {
                              s.spatialFilterIterations = 0;
                              s.temporalAccumulation = false;
                              s.fireflyClamp = false;
                          }),
                          "none of the three"},
            };
            for (const auto& [settings, name] : variants) {
                MESSAGE(std::format("{} x {}, jittered, {}: block (2, 1) {:+.1f}%", extent.width, extent.height, name,
                                    100.0 * (block(mean(settings, true, true), 2, 1) / block(truth, 2, 1) - 1.0)));
            }
        }
    });
}
