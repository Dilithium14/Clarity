// The final resolve (M8 step 8b; the design notes, "Step 8 in detail", GPU 7): with a still
// camera and the Halton jitter, the resolved frame converges to the box filter of the jittered frames, the mean of the
// remodulated frames it took in.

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
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <numbers>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace vcpt;
using vcpt::test::GpuContext;
using vcpt::test::LightImages;
using vcpt::test::RestirRunner;
using vcpt::test::runGpuTest;

namespace {

constexpr VkExtent2D kSize{.width = 160, .height = 90};
constexpr uint32_t kBlockSide = 10;
// Frames before the measured ones (the denoiser's histories and the radiance cache warm, and still accumulation starts,
// at frame 96 by decision 0104), then the measured frames: two cycles of the jitter.
constexpr uint32_t kWarmup = 128;
constexpr uint32_t kMeasured = 32;

double luminance(const float4& c) {
    return (0.2126 * c.x) + (0.7152 * c.y) + (0.0722 * c.z);
}

// A frame against the mean of the frames: the image mean's relative difference, the worst 10 x 10 block's (blocks
// under 5% of the mean block left out), and the 99th percentile of the pixels' relative difference (floored at 1% of
// the image's mean).
struct Agreement {
    double image = 0.0;
    double block = 0.0;
    double p99 = 0.0;
};

Agreement compare(const std::vector<float4>& frame, const std::vector<float4>& mean) {
    REQUIRE(frame.size() == mean.size());
    REQUIRE(frame.size() == size_t{kSize.width} * kSize.height);
    double frameSum = 0.0;
    double meanSum = 0.0;
    for (size_t i = 0; i < frame.size(); ++i) {
        frameSum += luminance(frame[i]);
        meanSum += luminance(mean[i]);
    }
    Agreement result{.image = std::abs(frameSum / meanSum - 1.0)};
    const double floor = 1e-2 * meanSum / static_cast<double>(mean.size());
    std::vector<double> errors(frame.size());
    for (size_t i = 0; i < frame.size(); ++i) {
        errors[i] = std::abs(luminance(frame[i]) - luminance(mean[i])) / std::max(luminance(mean[i]), floor);
    }
    const auto p99 = errors.begin() + static_cast<std::ptrdiff_t>(0.99 * static_cast<double>(errors.size() - 1));
    std::ranges::nth_element(errors, p99);
    result.p99 = *p99;
    const uint32_t blocksX = kSize.width / kBlockSide;
    const uint32_t blocksY = kSize.height / kBlockSide;
    const double meanBlock = meanSum / (blocksX * blocksY);
    for (uint32_t by = 0; by < blocksY; ++by) {
        for (uint32_t bx = 0; bx < blocksX; ++bx) {
            double a = 0.0;
            double b = 0.0;
            for (uint32_t y = by * kBlockSide; y < (by + 1) * kBlockSide; ++y) {
                for (uint32_t x = bx * kBlockSide; x < (bx + 1) * kBlockSide; ++x) {
                    a += luminance(frame[(size_t{y} * kSize.width) + x]);
                    b += luminance(mean[(size_t{y} * kSize.width) + x]);
                }
            }
            if (b > 0.05 * meanBlock) {
                result.block = std::max(result.block, std::abs(a / b - 1.0));
            }
        }
    }
    return result;
}

// Still frames from the package's camera: kWarmup unread, then kMeasured whose means (the lit radiance's and, with the
// resolve, its input's) and last frame are read back.
LightImages stillRun(GpuContext& gpu, const std::string& scene, const renderer::RealtimeSettings& settings) {
    const scene::Package package = test::loadCooked(scene);
    RestirRunner runner(gpu, package, kSize);
    runner.appJitter(true);
    std::mt19937 random(1);
    LightImages images;
    const renderer::Camera camera = test::packageCamera(package);
    runner.readImages(false);
    runner.render(camera, settings, kWarmup, random, images);
    runner.readImages(true);
    runner.render(camera, settings, kMeasured, random, images, true, true);
    return images;
}

} // namespace

// With nothing in it that biases (no clipping, no Karis weights) and an uncapped history, the resolve of a still view
// is the plain mean of the frames it took in, at the pixel centers and under the Halton jitter, and every pixel keeps
// all its frames: with the jitter, silhouette pixels flip between surfaces, and the neighborhood's validity keeps them.
TEST_CASE("the final resolve without clipping or weights and an uncapped history is the plain mean of its input") {
    runGpuTest([](GpuContext& gpu) {
        for (const std::string scene : {"cornell_box", "mirror_corridor"}) {
            for (const bool jitter : {false, true}) {
                CAPTURE(scene);
                CAPTURE(jitter);
                renderer::RealtimeSettings settings{.seed = 7};
                settings.jitter = jitter;
                settings.resolve = true;
                settings.resolveClip = false;
                settings.resolveKarisWeights = false;
                settings.resolveHistoryCap = 1U << 20;
                const scene::Package package = test::loadCooked(scene);
                RestirRunner runner(gpu, package, kSize);
                runner.appJitter(true);
                std::mt19937 random(1);
                LightImages run;
                runner.render(test::packageCamera(package), settings, kMeasured, random, run, false);
                const Agreement agreement = compare(run.radiance, run.remodulatedMean);
                MESSAGE(std::format("{}, {}: the resolved frame against its input's mean over {} frames: image "
                                    "{:.2e}, worst block {:.2e}, p99 pixel {:.2e}",
                                    scene, jitter ? "jittered" : "pixel centers", kMeasured, agreement.image,
                                    agreement.block, agreement.p99));
                CHECK(agreement.image < 1e-4);
                CHECK(agreement.p99 < 1e-3);
                size_t restarted = 0;
                for (const float4& pixel : run.radiance) {
                    restarted += pixel.w != static_cast<float>(kMeasured) ? 1 : 0;
                }
                CHECK(restarted == 0);
            }
        }
    });
}

// The final resolve at the defaults (on since M8 step 8c) keeps its input's light on still views: the resolved frame
// against the mean of the frames it took in, at the tests' exposure and at EV100 3, where Karis weights, exposure-
// relative, would weigh bright samples down ten times more. Bounds from decision 0094: with the Karis weights on still
// frames the image read 0.8 to 14.4% dark (light_groups' worst block 59%); without them, within 0.12% (worst blocks
// 1.9 to 23.8%, the input mean's own noise over 32 frames against a history of 64).
TEST_CASE("the final resolve at the defaults keeps its input's light on still views") {
    runGpuTest([](GpuContext& gpu) {
        for (const std::string scene : {"cornell_box", "light_groups", "mirror_corridor"}) {
            for (const float ev100 : {renderer::kNeutralEv100, 3.0F}) {
                CAPTURE(scene);
                CAPTURE(ev100);
                const LightImages run = stillRun(gpu, scene, {.ev100 = ev100, .seed = 7});
                double resolved = 0.0;
                double input = 0.0;
                for (size_t i = 0; i < run.radiance.size(); ++i) {
                    resolved += luminance(run.radiance[i]);
                    input += luminance(run.remodulatedMean[i]);
                }
                const Agreement agreement = compare(run.radiance, run.remodulatedMean);
                MESSAGE(std::format("{}, EV100 {}: resolved against its input's mean: image {:+.2f}%, worst block "
                                    "{:.1f}%, p99 pixel {:.1f}%",
                                    scene, ev100, 100.0 * (resolved / input - 1.0), 100.0 * agreement.block,
                                    100.0 * agreement.p99));
                CHECK(agreement.image < 0.005);
                CHECK(agreement.block < 0.35);
            }
        }
    });
}

// A measurement, not a check (run it by name): the resolve's parts against the mean of the frames it took in, still,
// on three scenes, beside the remodulated last frame's own distance from that mean (what the resolve removes).
TEST_CASE("the final resolve on a still camera, by part (measurement)" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        const auto variant = [](bool clip, bool karis, bool closest, bool catmullRom, bool neighborhood = true) {
            renderer::RealtimeSettings settings{.seed = 7};
            settings.jitter = true;
            settings.resolve = true;
            settings.resolveClip = clip;
            settings.resolveKarisWeights = karis;
            settings.resolveClosestDepth = closest;
            settings.resolveCatmullRom = catmullRom;
            settings.resolveNeighborhoodValidity = neighborhood;
            return settings;
        };
        const std::vector<std::pair<renderer::RealtimeSettings, std::string>> variants = {
            {variant(true, true, true, true), "every part"},
            {variant(false, true, true, true), "no clipping"},
            {variant(true, false, true, true), "no Karis weights"},
            {variant(true, true, false, true), "the pixel's own motion"},
            {variant(true, true, true, false), "bilinear history"},
            {variant(true, true, true, true, false), "the chosen pixel's validity alone"},
            {variant(false, false, true, true), "no clipping, no Karis weights"}};
        for (const std::string scene : {"cornell_box", "light_groups", "mirror_corridor"}) {
            for (const auto& [settings, name] : variants) {
                const LightImages run = stillRun(gpu, scene, settings);
                const Agreement resolved = compare(run.radiance, run.remodulatedMean);
                MESSAGE(std::format("{}, {}: resolved against the input mean: image {:.4f}, worst block {:.4f}, p99 "
                                    "pixel {:.4f}",
                                    scene, name, resolved.image, resolved.block, resolved.p99));
            }
            renderer::RealtimeSettings off{.seed = 7};
            off.jitter = true;
            off.resolve = false;
            const LightImages plain = stillRun(gpu, scene, off);
            const Agreement frame = compare(plain.radiance, plain.litMean);
            MESSAGE(std::format("{}, no resolve: last frame against the frames' mean: image {:.4f}, worst block "
                                "{:.4f}, p99 pixel {:.4f}",
                                scene, frame.image, frame.block, frame.p99));
        }
    });
}

// A measurement, not a check (run it by name, in release): whether the final resolve keeps its input's light in lit
// Sponza's dim views (2026-10-23: under the roof the baseline settings read 10 to 14% below the reference, without the
// resolve 4 to 6%). Per view and variant, 32 still frames unread, then the mean of 64: the resolved image's mean
// against the mean of the frames it took in (the resolve's own gain, no reference noise in it), and its 1st percentile
// pixel's relative difference (the most darkened). With still-scene accumulation off, so every frame resolves as a
// moving one does.
TEST_CASE("the final resolve's gain in lit Sponza's dim views (measurement)" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kViewSize{.width = 2560, .height = 1440};
        struct View {
            const char* name = "";
            std::array<float, 5> pose{};
            float ev100 = 0.0F;
        };
        const std::array views = {
            View{.name = "under the roof, first pose", .pose = {2.32F, 8.66F, -2.44F, -417.3F, 5.6F}, .ev100 = 1.02F},
            View{.name = "under the roof, second pose", .pose = {0.69F, 8.72F, -2.33F, -415.8F, 5.6F}, .ev100 = 1.73F},
            View{.name = "the upper gallery", .pose = {-10.89F, 4.99F, -2.47F, -86.7F, -1.0F}, .ev100 = 4.15F},
            View{.name = "the courtyard", .pose = {-9.0F, 1.5F, 0.4F, -90.0F, 8.0F}, .ev100 = 4.77F}};
        const auto variant = [](bool clip, bool karis) {
            renderer::RealtimeSettings settings{.seed = 7};
            settings.jitter = true;
            settings.resolve = true;
            settings.resolveClip = clip;
            settings.resolveKarisWeights = karis;
            settings.resolveStillAccumulation = false; // the moving behavior: clipping and the cap of 16 every frame
            return settings;
        };
        const std::array variants = {std::pair{variant(true, true), "clipping and Karis weights"},
                                     std::pair{variant(false, true), "Karis weights alone"},
                                     std::pair{variant(true, false), "clipping alone"},
                                     std::pair{variant(false, false), "neither"}};
        for (const View& view : views) {
            const auto& [x, y, z, yaw, pitch] = view.pose;
            constexpr float kRadiansPerDegree = std::numbers::pi_v<float> / 180.0F;
            const renderer::Camera camera{
                .viewToWorld = mulAffine(makeTranslation({x, y, z}),
                                         mulAffine(makeRotation({0.0F, 1.0F, 0.0F}, yaw * kRadiansPerDegree),
                                                   makeRotation({1.0F, 0.0F, 0.0F}, pitch * kRadiansPerDegree))),
                .verticalFov = 60.0F * kRadiansPerDegree};
            for (const auto& [base, name] : variants) {
                renderer::RealtimeSettings settings = base;
                settings.ev100 = view.ev100;
                const scene::Package first = test::loadCooked("sponza");
                RestirRunner runner(gpu, first, kViewSize, {.name = "sponza", .emitterPieceSize = 1.0F});
                runner.appJitter(true);
                test::requireOk(runner.scene().addPackage(test::loadCooked("sponza_lights"),
                                                          {.name = "sponza_lights", .emitterPieceSize = 1.0F}));
                std::mt19937 random(1);
                LightImages images;
                runner.readImages(false);
                runner.render(camera, settings, 32, random, images);
                runner.readImages(true);
                runner.render(camera, settings, 64, random, images, true, true);
                double out = 0.0;
                double in = 0.0;
                std::vector<double> errors;
                errors.reserve(images.litMean.size());
                for (size_t i = 0; i < images.litMean.size(); ++i) {
                    out += luminance(images.litMean[i]);
                    in += luminance(images.remodulatedMean[i]);
                }
                const double floor = 1e-2 * in / static_cast<double>(images.litMean.size());
                for (size_t i = 0; i < images.litMean.size(); ++i) {
                    const double a = luminance(images.litMean[i]);
                    const double b = luminance(images.remodulatedMean[i]);
                    errors.push_back((a - b) / std::max(b, floor));
                }
                const auto p01 =
                    errors.begin() + static_cast<std::ptrdiff_t>(0.01 * static_cast<double>(errors.size()));
                std::ranges::nth_element(errors, p01);
                MESSAGE(
                    std::format("{}, {}: resolved mean {:+.2f}% against its input's; the 1st percentile pixel {:+.0f}%",
                                view.name, name, 100.0 * (out / in - 1.0), 100.0 * *p01));
            }
        }
    });
}

namespace {

// The clarity measurements' views: the packages (the first one's camera unless a pose is given), the image size, the
// exposure (at the recorded poses, what the app's auto-exposure gave), and the regions scored, in pixels.
struct ClarityRegion {
    const char* name = "";
    uint32_t x0 = 0;
    uint32_t y0 = 0;
    uint32_t x1 = 0;
    uint32_t y1 = 0;
};

struct ClarityView {
    const char* name = ""; // the dump's folder under VCPT_DUMP_DIR
    std::vector<const char*> packages = {"sponza", "sponza_lights"};
    VkExtent2D size{.width = 2560, .height = 1440};
    std::optional<std::array<float, 5>> pose; // x, y, z, yaw and pitch in degrees, as the app's --camera
    float ev100 = 0.0F;
    std::vector<ClarityRegion> regions;
    uint32_t referenceSamples = 1024; // the reference renders this many samples, then 4 times as many
    // Independent real-time runs per variant, at least 2: detail is the mean product of every pair's high-pass images.
    uint32_t runs = 2;
};

// Per variant and region: its detail as a share of the reference's, and its noise (the high-pass energy of one run's
// mean less the detail), as a share of the reference's detail.
struct ClarityResult {
    std::vector<double> detail;
    std::vector<double> noise;
};

// The settings as decision 0090 left them (the jitter and the resolve, LOD bias -0.5, no normal detail), the clarity
// measurements' baseline, at `ev100`, then `change`.
template <typename Change>
renderer::RealtimeSettings baselineSettings(float ev100, Change change) {
    renderer::RealtimeSettings settings{.seed = 7};
    settings.jitter = true;
    settings.resolve = true;
    settings.primaryTextureLodBias = -0.5F;
    settings.denoiseNormalDetail = false;
    settings.ev100 = ev100;
    change(settings);
    return settings;
}

// Where the real-time image loses the path tracer's texture clarity, still, at `view`: the reference at n and 4n
// samples (ClarityView::referenceSamples), and per variant the real-time mean of 64 frames after 64. Per region, the
// high-pass energy of the displayed luminance (the mean square of each pixel's difference from its 3 x 3 mean): the
// reference's part from noise falls 4 times from n to 4n samples, so its detail is (4 e_4n - e_n) / 3. Each variant
// runs twice with independent seeds, and the mean product of the two runs' high-pass images is its detail with the
// noise left out (the runs' noise is uncorrelated), so variants with more noise (the denoiser off) compare fairly. With
// VCPT_DUMP_DIR, each image as a PGM.
std::vector<ClarityResult>
measureClarity(GpuContext& gpu, const ClarityView& view,
               const std::vector<std::pair<renderer::RealtimeSettings, std::string>>& variants) {
    const VkExtent2D extent = view.size;
    const scene::Package first = test::loadCooked(view.packages.front());
    // The reference with whole emitters, the real-time mode with the app's 1 m pieces (the reference's light is the
    // same either way).
    const auto addPackages = [&](scene::GpuScene& scene, float pieceSize) {
        for (size_t i = 1; i < view.packages.size(); ++i) {
            test::requireOk(scene.addPackage(test::loadCooked(view.packages[i]),
                                             {.name = view.packages[i], .emitterPieceSize = pieceSize}));
        }
    };
    // The pose as the app's --camera takes it, else the package's own camera.
    const renderer::Camera camera = [&] {
        if (!view.pose) {
            return test::packageCamera(first);
        }
        constexpr float kRadiansPerDegree = std::numbers::pi_v<float> / 180.0F;
        const auto& [x, y, z, yaw, pitch] = *view.pose;
        return renderer::Camera{.viewToWorld =
                                    mulAffine(makeTranslation({x, y, z}),
                                              mulAffine(makeRotation({0.0F, 1.0F, 0.0F}, yaw * kRadiansPerDegree),
                                                        makeRotation({1.0F, 0.0F, 0.0F}, pitch * kRadiansPerDegree))),
                                .verticalFov = 60.0F * kRadiansPerDegree};
    }();
    const double exposure = renderer::exposureFromEv100(view.ev100);
    const auto displayed = [&](const std::vector<float4>& image) {
        std::vector<double> shown(image.size());
        for (size_t i = 0; i < image.size(); ++i) {
            const double v = std::clamp(luminance(image[i]) * exposure, 0.0, 1.0);
            shown[i] = v <= 0.0031308 ? 12.92 * v : (1.055 * std::pow(v, 1.0 / 2.4)) - 0.055;
        }
        return shown;
    };
    // Each interior pixel's difference from its 3 x 3 mean.
    const auto highPass = [&](const std::vector<double>& shown, const ClarityRegion& region) {
        std::vector<double> out;
        out.reserve(size_t{region.x1 - region.x0} * (region.y1 - region.y0));
        for (uint32_t py = region.y0 + 1; py + 1 < region.y1; ++py) {
            for (uint32_t px = region.x0 + 1; px + 1 < region.x1; ++px) {
                double mean = 0.0;
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        mean += shown[(size_t(py + dy) * extent.width) + (px + dx)];
                    }
                }
                out.push_back(shown[(size_t{py} * extent.width) + px] - (mean / 9.0));
            }
        }
        return out;
    };
    const auto product = [](const std::vector<double>& a, const std::vector<double>& b) {
        double sum = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            sum += a[i] * b[i];
        }
        return sum / static_cast<double>(a.size());
    };
    const std::optional<std::string> dumpDir = test::ghosting::environmentVariable("VCPT_DUMP_DIR");
    const auto dump = [&](const std::vector<double>& shown, const std::string& name) {
        if (!dumpDir) {
            return;
        }
        const std::filesystem::path dir = std::filesystem::path(*dumpDir) / view.name;
        std::filesystem::create_directories(dir);
        std::ofstream file(dir / (name + ".pgm"), std::ios::binary);
        file << "P5\n" << extent.width << " " << extent.height << "\n255\n";
        for (const double v : shown) {
            file.put(static_cast<char>(std::lround(std::clamp(v, 0.0, 1.0) * 255.0)));
        }
    };
    std::array<std::vector<double>, 2> references;
    {
        test::ReferenceRunner reference(gpu, first, extent, {.name = view.packages.front()});
        addPackages(reference.scene(), 0.0F);
        for (size_t r = 0; r < references.size(); ++r) {
            const test::Means means = reference.render(camera, {}, view.referenceSamples << (2 * r));
            std::vector<float4> sum(means.direct.size());
            for (size_t i = 0; i < sum.size(); ++i) {
                for (size_t c = 0; c < 4; ++c) {
                    sum[i][c] = means.emission[i][c] + means.direct[i][c] + means.indirect[i][c];
                }
            }
            references[r] = displayed(sum);
            dump(references[r], std::format("reference-{}", view.referenceSamples << (2 * r)));
        }
    }
    std::vector<double> referenceDetail;
    for (const ClarityRegion& region : view.regions) {
        const std::vector<double> few = highPass(references[0], region);
        const std::vector<double> many = highPass(references[1], region);
        const double eFew = product(few, few);
        const double eMany = product(many, many);
        referenceDetail.push_back(((4.0 * eMany) - eFew) / 3.0);
        MESSAGE(std::format("{}: reference high-pass energy {:.3e} at {} samples, {:.3e} at {}, detail {:.3e}",
                            region.name, eFew, view.referenceSamples, eMany, 4 * view.referenceSamples,
                            referenceDetail.back()));
    }
    std::vector<ClarityResult> results;
    for (const auto& [base, name] : variants) {
        std::vector<std::vector<double>> means(std::max(view.runs, 2U));
        std::vector<double> last;
        for (uint32_t run = 0; run < means.size(); ++run) {
            renderer::RealtimeSettings settings = base;
            settings.seed = base.seed + run;
            RestirRunner runner(gpu, first, extent, {.name = view.packages.front(), .emitterPieceSize = 1.0F});
            runner.appJitter(true);
            addPackages(runner.scene(), 1.0F);
            std::mt19937 random(1 + run);
            LightImages images;
            runner.readImages(false);
            runner.render(camera, settings, 64, random, images);
            runner.readImages(true);
            runner.render(camera, settings, 64, random, images, true, true);
            means[run] = displayed(images.litMean);
            if (run == 0) {
                last = displayed(images.radiance);
                dump(means[run], name + " mean");
                dump(last, name + " last");
            }
        }
        std::string line = std::format("{}:", name);
        ClarityResult& result = results.emplace_back();
        for (size_t r = 0; r < view.regions.size(); ++r) {
            const ClarityRegion& region = view.regions[r];
            std::vector<std::vector<double>> passes;
            passes.reserve(means.size());
            for (const std::vector<double>& mean : means) {
                passes.push_back(highPass(mean, region));
            }
            const std::vector<double> l = highPass(last, region);
            // The runs' noise is uncorrelated, so each pair's product is the detail alone; each run's own energy is
            // detail plus noise.
            double detail = 0.0;
            double energy = 0.0;
            for (size_t i = 0; i < passes.size(); ++i) {
                energy += product(passes[i], passes[i]);
                for (size_t j = i + 1; j < passes.size(); ++j) {
                    detail += product(passes[i], passes[j]);
                }
            }
            const auto count = static_cast<double>(passes.size());
            detail /= count * (count - 1.0) / 2.0;
            energy /= count;
            result.detail.push_back(detail / referenceDetail[r]);
            result.noise.push_back((energy - detail) / referenceDetail[r]);
            line += std::format(
                " {} detail {:.1f}% of the reference's (mean {:.3e}, last frame {:.3e}, detail {:.3e}; {} runs);",
                region.name, 100.0 * detail / referenceDetail[r], energy, product(l, l), detail, passes.size());
        }
        MESSAGE(line);
    }
    return results;
}

} // namespace

// A measurement, not a check (run it by name, in release): where the real-time image loses the path tracer's texture
// clarity, at the end of the recorded strafe along the upper gallery, with the primary hit's texture LOD biased sharper
// (decision 0090) and with its filtering off (mip 0, as the reference). A first run also took the spatial filter off
// (no detail gained: it added noise), and found filtering off at 117 to 126% of the reference's detail against 56 to
// 76% for the then defaults (no bias).
TEST_CASE("texture clarity against the path tracer (measurement)" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        constexpr float kEv100 = 4.15F;
        const ClarityView view{.name = "clarity",
                               .pose = std::array{-10.79F, 4.99F, 2.45F, -88.2F, -1.3F},
                               .ev100 = kEv100,
                               .regions = {{.name = "wall", .x0 = 1700, .y0 = 350, .x1 = 2100, .y1 = 650},
                                           {.name = "floor", .x0 = 1500, .y0 = 1000, .x1 = 1900, .y1 = 1300},
                                           {.name = "pillar", .x0 = 1000, .y0 = 500, .x1 = 1400, .y1 = 800}}};
        const auto bias = [](float b) {
            return [b](renderer::RealtimeSettings& s) {
                s.primaryTextureLodBias = b;
            };
        };
        measureClarity(
            gpu, view,
            {{baselineSettings(kEv100, bias(0.0F)), "no LOD bias"},
             {baselineSettings(kEv100, bias(-0.5F)), "LOD bias -0.5"},
             {baselineSettings(kEv100, bias(-1.0F)), "LOD bias -1"},
             {baselineSettings(kEv100, bias(-1.5F)), "LOD bias -1.5"},
             {baselineSettings(kEv100, bias(-2.0F)), "LOD bias -2"},
             {baselineSettings(kEv100, [](renderer::RealtimeSettings& s) { s.primaryTextureFiltering = false; }),
              "no primary texture filtering"}});
    });
}

// A measurement, not a check (run it by name, in release): the chiselled pillar in the middle of the recorded view
// (after decision 0090's bias it still doesn't hold all the reference's detail), at the exposure the app's
// auto-exposure gives the pose. The variants split the texture's filtering (the LOD bias, mip 0) from the light's
// smoothing (the spatial filter, the whole denoiser); the plain shaft is the control.
TEST_CASE("texture clarity at the chiselled pillar (measurement)" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        constexpr float kEv100 = 5.21F;
        const ClarityView view{.name = "pillar",
                               .pose = std::array{-6.94F, 4.78F, 0.96F, -46.8F, -5.0F},
                               .ev100 = kEv100,
                               .regions = {{.name = "capital", .x0 = 1255, .y0 = 415, .x1 = 1335, .y1 = 470},
                                           {.name = "upper carving", .x0 = 1262, .y0 = 478, .x1 = 1322, .y1 = 525},
                                           {.name = "plain shaft", .x0 = 1262, .y0 = 540, .x1 = 1322, .y1 = 650},
                                           {.name = "lower carving", .x0 = 1258, .y0 = 670, .x1 = 1328, .y1 = 750}}};
        const auto mip0 = [](renderer::RealtimeSettings& s) {
            s.primaryTextureFiltering = false;
        };
        const auto noDenoiser = [](renderer::RealtimeSettings& s) {
            s.denoise = false;
        };
        measureClarity(
            gpu, view,
            {{baselineSettings(kEv100, [](renderer::RealtimeSettings&) {}), "the baseline settings (LOD bias -0.5)"},
             {baselineSettings(kEv100, [](renderer::RealtimeSettings& s) { s.denoiseNormalDetail = true; }),
              "normal detail"},
             {baselineSettings(kEv100,
                               [](renderer::RealtimeSettings& s) {
                                   s.denoiseNormalDetail = true;
                                   s.primaryTextureLodBias = -1.0F;
                               }),
              "normal detail, LOD bias -1"},
             {baselineSettings(kEv100, [](renderer::RealtimeSettings& s) { s.primaryTextureLodBias = -1.0F; }),
              "LOD bias -1"},
             {baselineSettings(kEv100, mip0), "no primary texture filtering"},
             {baselineSettings(kEv100, [](renderer::RealtimeSettings& s) { s.spatialFilterIterations = 0; }),
              "no spatial filter"},
             {baselineSettings(kEv100, [](renderer::RealtimeSettings& s) { s.spatialFilterSignals = 2; }),
              "the spatial filter on specular alone"},
             {baselineSettings(kEv100, [](renderer::RealtimeSettings& s) { s.spatialFilterSignals = 1; }),
              "the spatial filter on diffuse alone"},
             {baselineSettings(kEv100, [](renderer::RealtimeSettings& s) { s.spatialFilterIterations = 1; }),
              "one spatial filter iteration"},
             {baselineSettings(kEv100, [](renderer::RealtimeSettings& s) { s.spatialFilterNormalPower = 1024.0F; }),
              "spatial filter normal power 1024"},
             {baselineSettings(kEv100, [](renderer::RealtimeSettings& s) { s.spatialFilterLuminanceSigma = 1.0F; }),
              "spatial filter luminance sigma 1"},
             {baselineSettings(kEv100, noDenoiser), "no denoiser"},
             {baselineSettings(kEv100,
                               [&](renderer::RealtimeSettings& s) {
                                   mip0(s);
                                   noDenoiser(s);
                               }),
              "no denoiser, no primary texture filtering"}});
    });
}

// A measurement, not a check (run it by name): the bumpy wall's normal-map detail through the denoiser
// (the design notes, step 2), at the auto-exposure the app's reference gives the scene's
// camera, in the wall's upper half (nearer the lit ceiling) and lower half. The variants as at the chiselled pillar.
TEST_CASE("texture clarity on the bumpy wall (measurement)" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        constexpr float kEv100 = 5.74F;
        const ClarityView view{.name = "bumpy_wall",
                               .packages = {"bumpy_wall"},
                               .size = {.width = 320, .height = 180},
                               .ev100 = kEv100,
                               .regions = {{.name = "upper half", .x0 = 20, .y0 = 12, .x1 = 296, .y1 = 90},
                                           {.name = "lower half", .x0 = 20, .y0 = 90, .x1 = 296, .y1 = 170}},
                               .referenceSamples = 4096,
                               .runs = 8};
        const auto mip0 = [](renderer::RealtimeSettings& s) {
            s.primaryTextureFiltering = false;
        };
        measureClarity(
            gpu, view,
            {{baselineSettings(kEv100, [](renderer::RealtimeSettings&) {}), "the baseline settings (LOD bias -0.5)"},
             {baselineSettings(kEv100, [](renderer::RealtimeSettings& s) { s.denoiseNormalDetail = true; }),
              "normal detail"},
             {baselineSettings(kEv100,
                               [&](renderer::RealtimeSettings& s) {
                                   mip0(s);
                                   s.denoiseNormalDetail = true;
                               }),
              "normal detail, no primary texture filtering"},
             {baselineSettings(kEv100, [](renderer::RealtimeSettings& s) { s.spatialFilterIterations = 0; }),
              "no spatial filter"},
             {baselineSettings(kEv100,
                               [](renderer::RealtimeSettings& s) {
                                   s.denoiseNormalDetail = true;
                                   s.resolve = false;
                               }),
              "normal detail, no resolve"},
             {baselineSettings(kEv100,
                               [](renderer::RealtimeSettings& s) {
                                   s.denoiseNormalDetail = true;
                                   s.resolveClip = false;
                               }),
              "normal detail, no clipping"},
             {baselineSettings(kEv100,
                               [](renderer::RealtimeSettings& s) {
                                   s.denoiseNormalDetail = true;
                                   s.resolveStillClipDelay = s.resolveStillDelay;
                               }),
              "normal detail, clipping through the still delay (before decision 0162)"},
             {baselineSettings(kEv100,
                               [](renderer::RealtimeSettings& s) {
                                   s.denoiseNormalDetail = true;
                                   s.primaryTextureLodBias = -1.0F;
                               }),
              "normal detail, LOD bias -1 (the app's)"},
             {baselineSettings(kEv100, mip0), "no primary texture filtering"},
             {baselineSettings(kEv100,
                               [&](renderer::RealtimeSettings& s) {
                                   mip0(s);
                                   s.spatialFilterIterations = 0;
                               }),
              "no primary texture filtering, no spatial filter"},
             {baselineSettings(kEv100,
                               [&](renderer::RealtimeSettings& s) {
                                   mip0(s);
                                   s.denoise = false;
                               }),
              "no primary texture filtering, no denoiser"}});
    });
}

// The camera's normal map where the view skims the surface (decision 0244): bumps that tilt past the eye shade at the
// horizon, which the shading of a mip's one mean normal can't average. bumpy_floor from 0.6 m up, the displayed light's
// mean over the floor from 5 to 8 m out (view cosines 0.07 to 0.12), with the app's defaults, against the reference's.
TEST_CASE("normal detail: a bumpy floor seen at a grazing angle keeps the reference's brightness") {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kExtent{.width = 640, .height = 360};
        constexpr uint32_t kFrames = 64;
        const scene::Package package = test::loadCooked("bumpy_floor");
        const renderer::Camera camera = test::packageCamera(package);
        std::vector<size_t> floor;
        for (uint32_t y = 0; y < kExtent.height; ++y) {
            for (uint32_t x = 0; x < kExtent.width; ++x) {
                const Ray ray = cameraRay(camera.viewToWorld, camera.verticalFov, uint2{kExtent.width, kExtent.height},
                                          float2{static_cast<float>(x) + 0.5F, static_cast<float>(y) + 0.5F});
                if (ray.direction.y > -0.01F) {
                    continue;
                }
                const float3 hit = ray.origin + ((-ray.origin.y / ray.direction.y) * ray.direction);
                if (hit.z > 5.0F && hit.z < 8.0F && std::abs(hit.x) < 1.4F) {
                    floor.push_back((size_t{y} * kExtent.width) + x);
                }
            }
        }
        REQUIRE(floor.size() > 1000);
        const auto level = [&](const std::vector<float4>& image) {
            double sum = 0.0;
            for (const size_t pixel : floor) {
                sum += luminance(image[pixel]);
            }
            return sum / static_cast<double>(floor.size());
        };
        double reference = 0.0;
        {
            test::ReferenceRunner runner(gpu, package, kExtent);
            const test::Means means = runner.render(camera, {.maxBounces = 63}, 1024);
            reference = level(means.emission) + level(means.direct) + level(means.indirect);
        }
        const auto realtime = [&](bool grazingMip0) {
            RestirRunner runner(gpu, package, kExtent);
            runner.appJitter(true);
            renderer::RealtimeSettings settings;
            settings.normalMapGrazingMip0 = grazingMip0;
            std::mt19937 random(7);
            LightImages last;
            runner.render(camera, settings, kFrames, random, last); // the cache and the histories warm up
            runner.render(camera, settings, kFrames, random, last, true, true);
            return level(last.litMean) / reference;
        };
        const double unfiltered = realtime(true);
        const double filtered = realtime(false);
        MESSAGE(std::format("bumpy_floor at a grazing view, {} pixels: {:.3f} of the reference's light, {:.3f} with "
                            "the normal map filtered there",
                            floor.size(), unfiltered, filtered));
        CHECK(std::abs(unfiltered - 1.0) < 0.02);
        CHECK(std::abs(filtered - 1.0) > 0.03); // the check tells the two apart
    });
}

// Normal detail (decision 0091) changes nothing where a pixel's filter neighbors share its shading normal: on the
// Cornell box (flat faces, no normal maps) every tap's ratio is exactly 1, so the denoised frame matches the one
// without it, as closely as two runs without it match each other.
TEST_CASE("normal detail leaves the denoised frame unchanged where neighbors share the normal") {
    runGpuTest([](GpuContext& gpu) {
        renderer::RealtimeSettings off{.seed = 7};
        off.denoiseNormalDetail = false;
        // The denoised frame itself (the jitter and the resolve are on by default since M8 step 8c): the runner's
        // uniform jitter, and no resolve, whose clipping would carry run-to-run differences of its own.
        off.jitter = false;
        off.resolve = false;
        renderer::RealtimeSettings on = off;
        on.denoiseNormalDetail = true;
        const LightImages first = stillRun(gpu, "cornell_box", off);
        const LightImages again = stillRun(gpu, "cornell_box", off);
        const LightImages detail = stillRun(gpu, "cornell_box", on);
        // The largest relative difference of any pixel's luminance, floored at 1% of the image's mean.
        const auto largest = [](const std::vector<float4>& a, const std::vector<float4>& b) {
            double mean = 0.0;
            for (const float4& c : a) {
                mean += luminance(c);
            }
            const double floor = 1e-2 * mean / static_cast<double>(a.size());
            double worst = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
                worst = std::max(worst, std::abs(luminance(a[i]) - luminance(b[i])) / std::max(luminance(a[i]), floor));
            }
            return worst;
        };
        const double runToRun = largest(first.radiance, again.radiance);
        const double withDetail = largest(first.radiance, detail.radiance);
        MESSAGE(std::format("largest pixel difference: two runs without normal detail {:.3e}, with it against without "
                            "{:.3e}",
                            runToRun, withDetail));
        CHECK(withDetail <= (2.0 * runToRun) + 1e-6);
    });
}

// Freshly uncovered pixels on such a floor lean on the spatial filter, whose normal stop would leave them their one
// sample where the bumps are read unfiltered (decision 0244): in a mirror as seen directly. bumpy_floor with mirrors
// for walls, the floor seen in the end wall 6.5 to 11 m away (view cosines 0.05 to 0.09), two frames after a cold
// start: how far a pixel's light differs between two seeds, relative to the light.
TEST_CASE("a bumpy floor seen in a mirror at a grazing angle is filtered while its history is short") {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kExtent{.width = 640, .height = 360};
        scene::Package package = test::loadCooked("bumpy_floor");
        const auto walls = std::ranges::find(package.materials, "walls", &scene::Material::name);
        REQUIRE(walls != package.materials.end());
        walls->baseColorFactor = {.x = 0.9F, .y = 0.9F, .z = 0.9F, .w = 1.0F};
        walls->metallicFactor = 1.0F;
        walls->roughnessFactor = 0.0F;
        walls->specularWeight = 1.0F;
        const renderer::Camera camera{.viewToWorld =
                                          mulAffine(makeTranslation({0.0F, 0.6F, 4.0F}),
                                                    makeRotation({0.0F, 1.0F, 0.0F}, std::numbers::pi_v<float>)),
                                      .verticalFov = test::packageCamera(package).verticalFov};
        std::array<std::vector<float4>, 2> seeds;
        for (uint32_t seed = 0; seed < 2; ++seed) {
            RestirRunner runner(gpu, package, kExtent);
            runner.appJitter(true);
            std::mt19937 random(7);
            LightImages images;
            runner.render(camera, {.seed = 7 + seed}, 2, random, images, true, true);
            seeds[seed] = images.radiance;
        }
        double difference = 0.0;
        double sum = 0.0;
        for (uint32_t y = 0; y < kExtent.height; ++y) {
            for (uint32_t x = 0; x < kExtent.width; ++x) {
                const Ray ray = cameraRay(camera.viewToWorld, camera.verticalFov, uint2{kExtent.width, kExtent.height},
                                          float2{static_cast<float>(x) + 0.5F, static_cast<float>(y) + 0.5F});
                if (ray.direction.y > -0.01F) {
                    continue;
                }
                // Where the ray meets the floor's mirror image past the end wall at z = 10.
                const float3 hit = ray.origin + ((-ray.origin.y / ray.direction.y) * ray.direction);
                if (hit.z > 10.5F && hit.z < 15.0F && std::abs(hit.x) < 1.4F) {
                    const size_t i = (size_t{y} * kExtent.width) + x;
                    difference += std::abs(luminance(seeds[0][i]) - luminance(seeds[1][i]));
                    sum += 0.5 * (luminance(seeds[0][i]) + luminance(seeds[1][i]));
                }
            }
        }
        REQUIRE(sum > 0.0);
        MESSAGE(std::format("the mirrored floor two frames in: {:.4f} of its light apart from seed to seed",
                            difference / sum));
        // Measured 2026-12-21: 0.040, and 0.168 with the normal stop at full power in mirrors.
        CHECK(difference / sum < 0.08);
    });
}

// The spatial filter's reach, luminance stop, and history fix (decision 0248): in a strafe through door_rooms' dark
// room, lit only through its open doorway, the noise left in the frame falls and the light's edges stay where the
// reference has them. Scored as displayed (a square root of the light over itself plus the frame's median, so the dark
// room and the doorway's light both count), after a 3 x 3 box: the noise is how far the seeds lie from their mean, the
// error their mean from the reference.
TEST_CASE("the spatial filter smooths a dim room in motion and keeps its light's edges") {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kViewSize{.width = 960, .height = 540};
        constexpr uint32_t kSeeds = 4;
        constexpr uint32_t kStill = 48;
        constexpr uint32_t kMove = 40;
        const scene::Package package = test::loadCooked("door_rooms");
        const renderer::Camera start = test::packageCamera(package);
        const auto moved = [&](uint32_t frame) {
            constexpr float kStep = 0.01F; // meters a frame
            renderer::Camera camera = start;
            camera.viewToWorld[0][3] -= static_cast<float>(frame) * kStep;
            return camera;
        };
        const auto openDoor = [](scene::GpuScene& scene) {
            scene.setAnimation(scene.packages().front(), {.clip = 0, .time = 1.5F});
        };
        std::vector<float4> reference;
        {
            test::ReferenceRunner runner(gpu, package, kViewSize);
            openDoor(runner.scene());
            const test::Means means = runner.render(moved(kMove), {.maxBounces = 63}, 2048);
            reference.resize(means.emission.size());
            for (size_t i = 0; i < reference.size(); ++i) {
                reference[i] = means.emission[i] + means.direct[i] + means.indirect[i];
            }
        }
        double middle = 0.0;
        {
            std::vector<double> levels;
            levels.reserve(reference.size());
            for (const float4& pixel : reference) {
                levels.push_back(luminance(pixel));
            }
            const auto half = levels.begin() + static_cast<std::ptrdiff_t>(levels.size() / 2);
            std::ranges::nth_element(levels, half);
            middle = *half;
        }
        const auto displayed = [&](const std::vector<float4>& image) {
            const auto at = [&](uint32_t x, uint32_t y) {
                const double level = luminance(image[(size_t{y} * kViewSize.width) + x]);
                return std::sqrt(level / (level + middle));
            };
            std::vector<double> blurred(image.size());
            for (uint32_t y = 1; y + 1 < kViewSize.height; ++y) {
                for (uint32_t x = 1; x + 1 < kViewSize.width; ++x) {
                    double sum = 0.0;
                    for (uint32_t j = y - 1; j <= y + 1; ++j) {
                        for (uint32_t i = x - 1; i <= x + 1; ++i) {
                            sum += at(i, j);
                        }
                    }
                    blurred[(size_t{y} * kViewSize.width) + x] = sum / 9.0;
                }
            }
            return blurred;
        };
        const std::vector<double> target = displayed(reference);
        struct Score {
            double noise = 0.0;
            double error = 0.0;
        };
        const auto score = [&](renderer::RealtimeSettings settings) {
            std::vector<std::vector<double>> frames;
            for (uint32_t seed = 0; seed < kSeeds; ++seed) {
                settings.seed = 7 + seed;
                RestirRunner runner(gpu, package, kViewSize);
                openDoor(runner.scene());
                runner.appJitter(true);
                runner.readImages(false);
                std::mt19937 random(1);
                LightImages images;
                runner.render(start, settings, kStill, random, images);
                for (uint32_t i = 1; i < kMove; ++i) {
                    runner.render(moved(i), settings, 1, random, images, true, true);
                }
                runner.readImages(true);
                runner.render(moved(kMove), settings, 1, random, images, true, true);
                frames.push_back(displayed(images.radiance));
            }
            Score result;
            for (size_t i = 0; i < target.size(); ++i) {
                double mean = 0.0;
                for (const std::vector<double>& frame : frames) {
                    mean += frame[i] / kSeeds;
                }
                for (const std::vector<double>& frame : frames) {
                    result.noise += (frame[i] - mean) * (frame[i] - mean) / (kSeeds - 1);
                }
                result.error += (mean - target[i]) * (mean - target[i]);
            }
            result.noise = std::sqrt(result.noise / static_cast<double>(target.size()));
            result.error = std::sqrt(result.error / static_cast<double>(target.size()));
            return result;
        };
        const Score defaults = score({});
        const Score before =
            score({.spatialFilterLuminanceSigma = 4.0F, .historyFixStride = 7.0F, .denoiseDiskScale = 1.0F});
        const Score loose = score({.spatialFilterLuminanceSigma = 4.0F, .historyFixStride = 7.0F});
        MESSAGE(std::format("noise and error, x 10^-3: the defaults {:.3f} and {:.3f}, before decision 0248 {:.3f} and "
                            "{:.3f}, its reach with the old stop and stride {:.3f} and {:.3f}",
                            1e3 * defaults.noise, 1e3 * defaults.error, 1e3 * before.noise, 1e3 * before.error,
                            1e3 * loose.noise, 1e3 * loose.error));
        // Measured 2026-12-22 (release): 1.824 and 6.927, before 2.065 and 6.971, and 1.756 and 7.454. The last is the
        // breakage: the reach alone smooths as much and moves the light's edges.
        CHECK(defaults.noise < 0.94 * before.noise);
        CHECK(defaults.error < 1.02 * before.error);
        CHECK(loose.error > 1.04 * before.error);
    });
}

// The unfiltered normal maps of grazing views (decision 0244) relax the spatial filter's normal stop where a normal map
// is read, and nowhere else: a smooth sphere without one, whose rim the view always skims, denoises the same with the
// switch on and off, as closely as two runs match each other.
TEST_CASE("a surface without a normal map keeps its filter where the view skims it") {
    runGpuTest([](GpuContext& gpu) {
        renderer::RealtimeSettings off{.seed = 7};
        off.normalMapGrazingMip0 = false;
        off.jitter = false;
        off.resolve = false;
        renderer::RealtimeSettings on = off;
        on.normalMapGrazingMip0 = true;
        const LightImages first = stillRun(gpu, "glossy_curves", off);
        const LightImages again = stillRun(gpu, "glossy_curves", off);
        const LightImages grazing = stillRun(gpu, "glossy_curves", on);
        // The mean absolute difference over the image, relative to its light.
        const auto distance = [](const std::vector<float4>& a, const std::vector<float4>& b) {
            double difference = 0.0;
            double sum = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
                difference += std::abs(luminance(a[i]) - luminance(b[i]));
                sum += luminance(a[i]);
            }
            return difference / sum;
        };
        const double runToRun = distance(first.radiance, again.radiance);
        const double withSwitch = distance(first.radiance, grazing.radiance);
        MESSAGE(std::format("mean pixel difference: two runs alike {:.3e}, the switch on against off {:.3e}", runToRun,
                            withSwitch));
        CHECK(withSwitch <= (2.0 * runToRun) + 1e-6);
    });
}

// Normal detail keeps the bumpy wall's normal-mapped shading through the spatial filter (decision 0091), without its
// noise: in the wall's upper half (its lower half's reference is too noisy at 4096 samples), detail and noise as the
// clarity measurements score them. Measured 2026-10-24 in release: without normal detail 40% of the reference's detail,
// with it 75% (the spatial filter off: 76%); noise 0.082 and 0.065 of the reference's detail (the filter off: 1.6).
// On 2026-11-25, with the disk kernel the default (decision 0145): without 23%, with it 62% (à-trous: 34% and 65%), so
// the floor is 60% (decision 0146: the disk's 3 points of detail are an accepted trade). Two runs per variant put the
// detail anywhere from 46 to 68% by seed (2026-12-01, eight seeds), so the bound sat inside the test's own spread;
// eight runs per variant hold it within about 3 points (decision 0163). The frames it averages, 64 to 128 after a cold
// start, were clipped by the resolve until decision 0162 stopped still frames clipping 16 frames after a scene change.
TEST_CASE("normal detail keeps the bumpy wall's shading through the spatial filter") {
    runGpuTest([](GpuContext& gpu) {
        constexpr float kEv100 = 5.74F;
        const ClarityView view{.name = "bumpy_wall_test",
                               .packages = {"bumpy_wall"},
                               .size = {.width = 320, .height = 180},
                               .ev100 = kEv100,
                               .regions = {{.name = "upper half", .x0 = 20, .y0 = 12, .x1 = 296, .y1 = 90}},
                               .referenceSamples = 4096,
                               .runs = 8};
        const std::vector<ClarityResult> results = measureClarity(
            gpu, view,
            {{baselineSettings(kEv100, [](renderer::RealtimeSettings&) {}), "without normal detail"},
             {baselineSettings(kEv100, [](renderer::RealtimeSettings& s) { s.denoiseNormalDetail = true; }),
              "with normal detail"}});
        const ClarityResult& without = results[0];
        const ClarityResult& with = results[1];
        CHECK(with.detail[0] >= 0.60);
        CHECK(with.detail[0] >= without.detail[0] + 0.25);
        CHECK(with.noise[0] <= std::max(1.5 * without.noise[0], without.noise[0] + 0.05));
    });
}

// Virtual motion's confidence (decision 0092): after a quick move past a bumpy glossy metal wall (glossy_bumps: GGX
// alpha 0.09 under the bumpy wall's normal map, reflecting colored strips), the denoised frame a few frames after the
// stop matches the settled view at the end pose, instead of keeping the start's reflections, which no plane mirror's
// virtual image carries over (lit Sponza's gold trim). The settings: the jitter and the resolve.
TEST_CASE("virtual motion's confidence leaves no old reflections on a bumpy glossy wall after a move") {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kViewSize{.width = 320, .height = 180};
        constexpr uint32_t kStill = 32;
        constexpr uint32_t kMove = 4;
        constexpr uint32_t kHold = 8;
        const scene::Package package = test::loadCooked("glossy_bumps");
        const renderer::Camera start = test::packageCamera(package);
        const auto moved = [&](float share) {
            constexpr float kStrafe = 0.2F; // meters, sideways over the move
            renderer::Camera camera = start;
            camera.viewToWorld[0][3] += share * kStrafe;
            return camera;
        };
        // The wall's middle, clear of the room's edges.
        const auto wallError = [&](const std::vector<float4>& frame, const std::vector<float4>& settled) {
            double error = 0.0;
            double sum = 0.0;
            for (uint32_t y = 20; y < 160; ++y) {
                for (uint32_t x = 40; x < 280; ++x) {
                    const size_t i = (size_t{y} * kViewSize.width) + x;
                    error += std::abs(luminance(frame[i]) - luminance(settled[i]));
                    sum += luminance(settled[i]);
                }
            }
            return error / sum;
        };
        // Without the confidence, with it, and without virtual motion (no virtual reads: the floor a move's fresh noise
        // leaves).
        std::array<double, 3> errors{};
        for (size_t variant = 0; variant < errors.size(); ++variant) {
            renderer::RealtimeSettings settings{.seed = 7};
            settings.jitter = true;
            settings.resolve = true;
            settings.specularVirtualConfidence = variant == 1;
            settings.specularVirtualMotion = variant != 2;
            // Decision 0092's confidence alone: decision 0165's caps shorten the history after the move too, and with
            // full-resolution indirect light in motion (decision 0228) they leave the wall noisier than no virtual
            // motion at all (0.2464 against 0.2226, 0.1751 with the caps off): a trade of its own, not this test's.
            settings.specularConfidenceCaps = false;
            std::mt19937 random(1);
            LightImages images;
            {
                RestirRunner settled(gpu, package, kViewSize);
                settled.readImages(false);
                settled.render(moved(1.0F), settings, 95, random, images);
                settled.readImages(true);
                settled.render(moved(1.0F), settings, 1, random, images, true, true);
            }
            const std::vector<float4> target = images.radiance;
            RestirRunner runner(gpu, package, kViewSize);
            runner.appJitter(true);
            runner.readImages(false);
            runner.render(start, settings, kStill, random, images);
            for (uint32_t i = 1; i <= kMove; ++i) {
                runner.render(moved(static_cast<float>(i) / kMove), settings, 1, random, images, true, true);
            }
            runner.render(moved(1.0F), settings, kHold - 1, random, images, true, true);
            runner.readImages(true);
            runner.render(moved(1.0F), settings, 1, random, images, true, true);
            errors[variant] = wallError(images.radiance, target);
        }
        MESSAGE(
            std::format("the wall {} frames after the move against the settled view: without the confidence "
                        "{:.4f}, with it {:.4f}, without virtual motion {:.4f} (mean absolute luminance over the mean)",
                        kHold, errors[0], errors[1], errors[2]));
        // Measured 2026-10-24 (release): 0.2983 without, 0.1923 with, 0.2029 without virtual motion.
        // 2026-12-16, the caps off, no checkerboard: 0.3178, 0.1751, 0.2207.
        CHECK(errors[1] <= 1.1 * errors[2]);
        CHECK(errors[1] <= 0.8 * errors[0]);
    });
}

// Virtual motion on curved glossy metal (decision 0237): in a strafe past glossy_curves (a cylinder and a ring of round
// GGX alpha 0.09 and 0.16, the Cornell room around them), the denoised frame matches the settled view at its own pose.
// Taken for a plane mirror's, a curved surface's virtual image puts the history where another part of the reflection
// was and smears the highlights. skinned_curves holds the same shapes as skinned meshes, which have no curvature
// tensors and take the posed triangle's own fit (decision 0247).
TEST_CASE("virtual motion keeps curved metal's highlights in place in a strafe") {
    std::string scene;
    SUBCASE("static meshes, by their curvature tensors") {
        scene = "glossy_curves";
    }
    SUBCASE("skinned meshes, by each triangle's fit") {
        scene = "skinned_curves";
    }
    runGpuTest([scene](GpuContext& gpu) {
        constexpr VkExtent2D kViewSize{.width = 256, .height = 256};
        constexpr uint32_t kStill = 48;
        constexpr uint32_t kMove = 40;
        const scene::Package package = test::loadCooked(scene);
        const renderer::Camera start = test::packageCamera(package);
        const auto moved = [&](uint32_t frame) {
            constexpr float kStep = 0.002F; // meters a frame
            renderer::Camera camera = start;
            camera.viewToWorld[0][3] += static_cast<float>(frame) * kStep;
            return camera;
        };
        // The ring and the cylinder where they stand at the end of the strafe.
        struct Region {
            uint32_t x0, y0, x1, y1;
        };
        constexpr std::array kRegions = {Region{.x0 = 160, .y0 = 194, .x1 = 236, .y1 = 232},
                                         Region{.x0 = 91, .y0 = 136, .x1 = 139, .y1 = 224}};
        const auto regionError = [&](const std::vector<float4>& frame, const std::vector<float4>& settled,
                                     const Region& region) {
            double error = 0.0;
            double sum = 0.0;
            for (uint32_t y = region.y0; y < region.y1; ++y) {
                for (uint32_t x = region.x0; x < region.x1; ++x) {
                    const size_t i = (size_t{y} * kViewSize.width) + x;
                    error += std::abs(luminance(frame[i]) - luminance(settled[i]));
                    sum += luminance(settled[i]);
                }
            }
            return error / sum;
        };
        LightImages images;
        renderer::RealtimeSettings settings{.seed = 7};
        std::mt19937 random(1);
        {
            RestirRunner settled(gpu, package, kViewSize);
            settled.readImages(false);
            settled.render(moved(kMove), settings, 255, random, images);
            settled.readImages(true);
            settled.render(moved(kMove), settings, 1, random, images, true, true);
        }
        const std::vector<float4> target = images.radiance;
        // Every surface a plane mirror, by curvature, and no virtual motion.
        std::array<std::array<double, 2>, 3> errors{};
        for (size_t variant = 0; variant < errors.size(); ++variant) {
            settings.specularCurvedVirtualMotion = variant == 1;
            settings.specularVirtualMotion = variant != 2;
            RestirRunner runner(gpu, package, kViewSize);
            runner.appJitter(true);
            runner.readImages(false);
            runner.render(start, settings, kStill, random, images);
            for (uint32_t i = 1; i < kMove; ++i) {
                runner.render(moved(i), settings, 1, random, images, true, true);
            }
            runner.readImages(true);
            runner.render(moved(kMove), settings, 1, random, images, true, true);
            for (size_t region = 0; region < kRegions.size(); ++region) {
                errors[variant][region] = regionError(images.radiance, target, kRegions[region]);
            }
        }
        MESSAGE(
            std::format("{}: the last frame of the strafe against the settled view (mean absolute luminance over the "
                        "mean), ring and cylinder: as plane mirrors {:.4f} and {:.4f}, by curvature {:.4f} and "
                        "{:.4f}, without virtual motion {:.4f} and {:.4f}",
                        scene, errors[0][0], errors[0][1], errors[1][0], errors[1][1], errors[2][0], errors[2][1]));
        // Measured 2026-12-18 (release): 0.2511 and 0.1971 as plane mirrors, 0.1097 and 0.1079 by curvature, 0.1364 and
        // 0.1021 without virtual motion.
        for (size_t region = 0; region < kRegions.size(); ++region) {
            CHECK(errors[1][region] <= 0.75 * errors[0][region]);
            CHECK(errors[1][region] <= 1.1 * errors[2][region]);
        }
    });
}

// The firefly clamps cut every wavelength alike (decision 0239): the caustic under brilliant_diamond, where a white
// light's paths each carry one wavelength, stays white at the default settings. Clamped by luminance it came out
// purple: green and red samples read several times brighter than blue ones of the same weight.
TEST_CASE("the firefly clamps keep a dispersed caustic white") {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kViewSize{.width = 256, .height = 256};
        constexpr uint32_t kSettle = 200;
        constexpr uint32_t kFrames = 32;
        const scene::Package package = test::loadCooked("brilliant_diamond");
        RestirRunner runner(gpu, package, kViewSize);
        runner.appJitter(true);
        runner.readImages(false);
        std::mt19937 random(1);
        LightImages images;
        const renderer::Camera camera = test::packageCamera(package);
        const renderer::RealtimeSettings settings{.seed = 7};
        runner.render(camera, settings, kSettle, random, images);
        runner.readImages(true);
        std::array<double, 3> caustic{};
        for (uint32_t frame = 0; frame < kFrames; ++frame) {
            runner.render(camera, settings, 1, random, images, true, true);
            for (uint32_t y = 220; y < 230; ++y) {
                for (uint32_t x = 110; x < 160; ++x) {
                    const float4& pixel = images.radiance[(size_t{y} * kViewSize.width) + x];
                    caustic[0] += pixel.x;
                    caustic[1] += pixel.y;
                    caustic[2] += pixel.z;
                }
            }
        }
        const double red = caustic[0] / caustic[1];
        const double blue = caustic[2] / caustic[1];
        MESSAGE(std::format("the diamond's caustic: red {:.3f} and blue {:.3f} of green", red, blue));
        CHECK(std::abs(red - 1.0) <= 0.08);
        CHECK(std::abs(blue - 1.0) <= 0.08);
    });
}

// A smooth clear coat's reflection (decision 0238): the ceiling light mirrored in clear_coat's red paint, still and in
// a strafe, as displayed against the reference at the same pose. One of the indirect path's samples, 4% of them find
// it. In the glass's layer every pixel traces it, and its history is read from the pixel's center: read at the frame's
// jittered sample, as it was, a still camera's frames blurred the light's edges over three pixels.
TEST_CASE("a smooth clear coat mirrors a light sharply, still and in a strafe") {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kViewSize{.width = 384, .height = 384};
        constexpr uint32_t kStill = 160;
        constexpr uint32_t kMove = 40;
        const scene::Package package = test::loadCooked("clear_coat");
        const renderer::Camera start = test::packageCamera(package);
        const auto moved = [&](uint32_t frame) {
            constexpr float kStep = 0.002F; // meters a frame
            renderer::Camera camera = start;
            camera.viewToWorld[0][3] += static_cast<float>(frame) * kStep;
            return camera;
        };
        // The light's reflection and the paint around it, from column `left` at each pose.
        const auto highlightError = [&](const std::vector<float4>& frame, const std::vector<float4>& reference,
                                        uint32_t left) {
            double error = 0.0;
            double sum = 0.0;
            for (uint32_t y = 220; y < 260; ++y) {
                for (uint32_t x = left; x < left + 60; ++x) {
                    const size_t i = (size_t{y} * kViewSize.width) + x;
                    error += std::abs(luminance(frame[i]) - luminance(reference[i]));
                    sum += luminance(reference[i]);
                }
            }
            return error / sum;
        };
        std::array<std::vector<float4>, 2> references;
        {
            test::ReferenceRunner runner(gpu, package, kViewSize);
            for (size_t pose = 0; pose < references.size(); ++pose) {
                const test::Means means = runner.render(moved(pose == 0 ? 0 : kMove), {.maxBounces = 16}, 1024);
                references[pose].resize(means.emission.size());
                for (size_t i = 0; i < means.emission.size(); ++i) {
                    references[pose][i] = means.emission[i] + means.direct[i] + means.indirect[i];
                }
            }
        }
        // [off, on][still, moving]
        std::array<std::array<double, 2>, 2> errors{};
        for (size_t variant = 0; variant < errors.size(); ++variant) {
            // The spatial filter as before decision 0248, which the bounds were measured with: the wider one takes out
            // much of the noise that the path's few samples left, which is what this compares.
            const renderer::RealtimeSettings settings{.seed = 7,
                                                      .coatReflections = variant == 1,
                                                      .spatialFilterLuminanceSigma = 4.0F,
                                                      .historyFixStride = 7.0F,
                                                      .denoiseDiskScale = 1.0F};
            std::mt19937 random(1);
            LightImages images;
            RestirRunner runner(gpu, package, kViewSize);
            runner.appJitter(true);
            runner.readImages(false);
            runner.render(start, settings, kStill - 1, random, images);
            runner.readImages(true);
            runner.render(start, settings, 1, random, images, true, true);
            errors[variant][0] = highlightError(images.radiance, references[0], 115);
            runner.readImages(false);
            for (uint32_t i = 1; i < kMove; ++i) {
                runner.render(moved(i), settings, 1, random, images, true, true);
            }
            runner.readImages(true);
            runner.render(moved(kMove), settings, 1, random, images, true, true);
            errors[variant][1] = highlightError(images.radiance, references[1], 157);
        }
        MESSAGE(
            std::format("the light in the coat against the reference (mean absolute luminance over the mean), still "
                        "and moving: one of the path's samples {:.4f} and {:.4f}, traced at every pixel {:.4f} and "
                        "{:.4f}",
                        errors[0][0], errors[0][1], errors[1][0], errors[1][1]));
        // Measured 2026-12-18 (release): 0.0948 and 0.1125, then 0.0780 and 0.0888; with the history read at the
        // jittered sample, 0.1284 and 0.1090.
        CHECK(errors[1][0] <= 0.9 * errors[0][0]);
        CHECK(errors[1][1] <= 0.9 * errors[0][1]);
    });
}

// What a smooth clear coat mirrors is lit at the point (decision 0252): coat_mirrors' black floor shows a light
// fixture's model, bright through one emitter of many, and a wall of faint stripes, in its coat alone. The settled view
// against the reference: the fixture's light, and how much of the stripes' contrast is left (the frame's row-wise
// detail projected on the reference's). As a path, the reflection's clamp dimmed the fixture, and the glass layer's
// filter took the stripes for noise. Measured 2026-12-23 (release): 0.999 of the light and 1.013 of the contrast,
// against 0.851 and 0.029 as a path.
TEST_CASE("a smooth clear coat mirrors a light fixture and a faint pattern") {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kViewSize{.width = 384, .height = 384};
        static constexpr int kReach = 10; // the detail: a pixel less its row's mean this far each way, about a stripe
        const scene::Package package = test::loadCooked("coat_mirrors");
        const renderer::Camera camera = test::packageCamera(package);
        const auto fixture = [&](const std::vector<double>& frame) {
            double sum = 0.0;
            for (uint32_t y = 155; y < 237; ++y) {
                for (uint32_t x = 30; x < 150; ++x) {
                    sum += frame[(size_t{y} * kViewSize.width) + x];
                }
            }
            return sum;
        };
        const auto stripes = [&](const std::vector<double>& frame) {
            std::vector<double> detail;
            for (uint32_t y = 110; y < 270; ++y) {
                for (uint32_t x = 215; x < 365; ++x) {
                    const size_t i = (size_t{y} * kViewSize.width) + x;
                    double mean = 0.0;
                    for (int d = -kReach; d <= kReach; ++d) {
                        mean += frame[i + d] / ((2 * kReach) + 1);
                    }
                    detail.push_back(frame[i] - mean);
                }
            }
            return detail;
        };
        std::vector<double> expected;
        {
            test::ReferenceRunner runner(gpu, package, kViewSize);
            const test::Means means = runner.render(camera, {.maxBounces = 16}, 2048);
            for (size_t i = 0; i < means.emission.size(); ++i) {
                expected.push_back(luminance(means.emission[i]) + luminance(means.direct[i]) +
                                   luminance(means.indirect[i]));
            }
        }
        const std::vector<double> pattern = stripes(expected);
        std::array<double, 2> lights{};
        std::array<double, 2> contrasts{};
        for (size_t variant = 0; variant < lights.size(); ++variant) {
            renderer::RealtimeSettings settings{.seed = 7};
            settings.glassGatherCandidates = variant == 1 ? settings.glassGatherCandidates : 0;
            std::mt19937 random(1);
            LightImages images;
            RestirRunner runner(gpu, package, kViewSize);
            runner.appJitter(true);
            runner.readImages(false);
            runner.render(camera, settings, 99, random, images);
            runner.readImages(true);
            runner.render(camera, settings, 1, random, images, true, true);
            std::vector<double> frame;
            frame.reserve(images.radiance.size());
            for (const float4& pixel : images.radiance) {
                frame.push_back(luminance(pixel));
            }
            lights[variant] = fixture(frame) / fixture(expected);
            const std::vector<double> detail = stripes(frame);
            contrasts[variant] = std::inner_product(detail.begin(), detail.end(), pattern.begin(), 0.0) /
                                 std::inner_product(pattern.begin(), pattern.end(), pattern.begin(), 0.0);
        }
        MESSAGE(std::format("in the coat, over the reference's: the fixture's light {:.4f} lit at the point, {:.4f} as "
                            "a path; the stripes' contrast {:.4f} and {:.4f}",
                            lights[1], lights[0], contrasts[1], contrasts[0]));
        CHECK(std::abs(lights[1] - 1.0) <= 0.02);
        CHECK(contrasts[1] >= 0.85);
    });
}

// Every kind of surface a smooth clear coat mirrors keeps its light (decision 0252), with coat_mirrors' lit panel made
// of each in turn, its light in the coat over the reference's:
// - polished paint: its diffuse light comes from a light-only lamp, which only a light sample finds;
// - frosted glass: its own light sample, for the same reason;
// - glowing glass: its emission, on a surface the ray goes on through.
// Without the bounce's firefly clamp (glassReflectionLimit), which dims the lamp's glint in the paint. Measured
// 2026-12-23 (release): 1.0005, 0.9995, and 1.0007, and 0.945 for the paint with the clamp. Before the three were lit,
// 0.0007, 0, and 0.
TEST_CASE("a smooth clear coat mirrors paint and glass with their light") {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kViewSize{.width = 384, .height = 384};
        const auto kept = [&](auto change, float limit = 0.0F) {
            scene::Package package = test::loadCooked("coat_mirrors");
            const auto panel = std::ranges::find(package.materials, "receive panel", &scene::Material::name);
            REQUIRE(panel != package.materials.end());
            panel->flags = 0;
            change(*panel);
            const renderer::Camera camera = test::packageCamera(package);
            const auto light = [&](const std::vector<float4>& frame) {
                double sum = 0.0;
                for (uint32_t y = 155; y < 237; ++y) {
                    for (uint32_t x = 30; x < 150; ++x) {
                        sum += luminance(frame[(size_t{y} * kViewSize.width) + x]);
                    }
                }
                return sum;
            };
            double expected = 0.0;
            {
                test::ReferenceRunner runner(gpu, package, kViewSize);
                const test::Means means = runner.render(camera, {.maxBounces = 16}, 1024);
                expected = light(means.emission) + light(means.direct) + light(means.indirect);
            }
            renderer::RealtimeSettings settings{.seed = 7};
            settings.glassReflectionLimit = limit;
            std::mt19937 random(1);
            LightImages images;
            RestirRunner runner(gpu, package, kViewSize);
            runner.appJitter(true);
            runner.readImages(false);
            runner.render(camera, settings, 99, random, images);
            runner.readImages(true);
            double sum = 0.0;
            constexpr uint32_t kFrames = 16;
            for (uint32_t frame = 0; frame < kFrames; ++frame) {
                runner.render(camera, settings, 1, random, images, true, true);
                sum += light(images.radiance);
            }
            return sum / (kFrames * expected);
        };
        const auto polished = [](scene::Material& material) {
            material.roughnessFactor = 0.15F;
            material.specularWeight = 1.0F;
        };
        const double paint = kept(polished);
        const double clamped = kept(polished, renderer::RealtimeSettings{}.glassReflectionLimit);
        const auto glass = [](scene::Material& material) {
            material.flags = VCPT_MATERIAL_GLASS;
            material.baseColorFactor = {.x = 1.0F, .y = 1.0F, .z = 1.0F, .w = 1.0F};
            material.metallicFactor = 0.0F;
        };
        const double frosted = kept([&](scene::Material& material) {
            glass(material);
            material.roughnessFactor = 0.6F;
        });
        const double glowing = kept([&](scene::Material& material) {
            glass(material);
            material.roughnessFactor = 0.0F;
            material.emissiveFactor = {.x = 1.0F, .y = 1.0F, .z = 1.0F};
            material.emissiveStrength = 500.0F;
        });
        MESSAGE(std::format("light in the coat over the reference's: polished paint {:.4f} ({:.4f} with "
                            "the bounce's clamp), frosted glass {:.4f}, glowing glass {:.4f}",
                            paint, clamped, frosted, glowing));
        CHECK(std::abs(paint - 1.0) <= 0.05);
        CHECK(std::abs(frosted - 1.0) <= 0.05);
        CHECK(std::abs(glowing - 1.0) <= 0.05);
    });
}

// What a smooth clear coat mirrors keeps no trail in motion, and shows the light-only emitters (decision 0255):
// coat_parallax's black floor mirrors a post in front of a lit wall and the light-only quad above them, as the camera
// strafes. The last frame against the reference at its pose: the error where the post's reflection has been, over the
// wall's light, and the quad's light. Without the layer's keys the history was read at the wall's virtual depth on
// pixels that had shown the post, and nothing refused it: the post smeared over the wall. Measured 2026-12-24
// (release): 0.0158 with the keys and 0.1362 without; the lamp's light 0.978 of the reference's, 0 before.
TEST_CASE("a smooth clear coat mirrors a moving scene without a trail, and its light-only lamps") {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kViewSize{.width = 512, .height = 512};
        constexpr uint32_t kWarm = 60;
        constexpr uint32_t kMove = 24;
        // The wall's reflection the post's has just uncovered at the last pose, left of it.
        constexpr VkRect2D kUncovered{.offset = {.x = 290, .y = 270}, .extent = {.width = 42, .height = 80}};
        constexpr VkRect2D kLamp{.offset = {.x = 195, .y = 415}, .extent = {.width = 90, .height = 80}};
        // Unsigned: left of the window or above it wraps to a large number.
        const auto inside = [](const VkRect2D& window, uint32_t x, uint32_t y) {
            return x - static_cast<uint32_t>(window.offset.x) < window.extent.width &&
                   y - static_cast<uint32_t>(window.offset.y) < window.extent.height;
        };
        const scene::Package package = test::loadCooked("coat_parallax");
        const auto pose = [&](uint32_t frame) {
            constexpr float kStep = 0.02F; // meters a frame
            renderer::Camera camera = test::packageCamera(package);
            camera.viewToWorld[2][3] += static_cast<float>(frame) * kStep;
            return camera;
        };
        std::vector<double> expected;
        {
            test::ReferenceRunner runner(gpu, package, kViewSize);
            const test::Means means = runner.render(pose(kMove), {.maxBounces = 16}, 1024);
            for (size_t i = 0; i < means.emission.size(); ++i) {
                expected.push_back(luminance(means.emission[i]) + luminance(means.direct[i]) +
                                   luminance(means.indirect[i]));
            }
        }
        std::array<double, 2> trails{};
        std::array<double, 2> lamps{};
        for (size_t variant = 0; variant < trails.size(); ++variant) {
            const renderer::RealtimeSettings settings{.seed = 7, .glassLayerFacetKeys = variant == 1};
            std::mt19937 random(1);
            LightImages images;
            RestirRunner runner(gpu, package, kViewSize);
            runner.appJitter(true);
            runner.readImages(false);
            runner.render(pose(0), settings, kWarm, random, images);
            for (uint32_t i = 1; i < kMove; ++i) {
                runner.render(pose(i), settings, 1, random, images, true, true);
            }
            runner.readImages(true);
            runner.render(pose(kMove), settings, 1, random, images, true, true);
            double error = 0.0;
            double light = 0.0;
            double lamp = 0.0;
            double expectedLamp = 0.0;
            for (uint32_t y = 0; y < kViewSize.height; ++y) {
                for (uint32_t x = 0; x < kViewSize.width; ++x) {
                    const size_t i = (size_t{y} * kViewSize.width) + x;
                    const double level = luminance(images.radiance[i]);
                    if (inside(kUncovered, x, y)) {
                        error += std::abs(level - expected[i]);
                        light += expected[i];
                    }
                    if (inside(kLamp, x, y)) {
                        lamp += level;
                        expectedLamp += expected[i];
                    }
                }
            }
            trails[variant] = error / light;
            lamps[variant] = lamp / expectedLamp;
        }
        MESSAGE(std::format("in the coat: error along the post's way over the wall's light {:.4f}, {:.4f} without the "
                            "keys; the light-only lamp's light over the reference's {:.4f}",
                            trails[1], trails[0], lamps[1]));
        CHECK(trails[1] <= 0.5 * trails[0]);
        CHECK(std::abs(lamps[1] - 1.0) <= 0.04);
    });
}

// The paint under a smooth clear coat keeps its light (decision 0238): the denoiser multiplies the light back by the
// same surface the estimators divided it by, the coat's own reflection left out of both. Multiplied by the whole
// surface's albedo, the coat's share of it came back as base specular, beside the coat's reflection. Read in green,
// where the red paint's diffuse light is small and its specular light shows, below the light's reflection.
TEST_CASE("the denoiser keeps the light of paint under a smooth clear coat") {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kViewSize{.width = 384, .height = 384};
        constexpr uint32_t kSettle = 120;
        constexpr uint32_t kFrames = 32;
        // The scene's paint has no specular layer of its own (for Mitsuba); real paint has.
        scene::Package package = test::loadCooked("clear_coat");
        const auto paint = std::ranges::find(package.materials, "red paint", &scene::Material::name);
        REQUIRE(paint != package.materials.end());
        paint->specularWeight = 1.0F;
        paint->roughnessFactor = 0.6F;
        const renderer::Camera camera = test::packageCamera(package);
        const auto paintGreen = [&](const std::vector<float4>& frame) {
            double sum = 0.0;
            for (uint32_t y = 262; y < 315; ++y) {
                for (uint32_t x = 100; x < 168; ++x) {
                    sum += frame[(size_t{y} * kViewSize.width) + x].y;
                }
            }
            return sum;
        };
        double expected = 0.0;
        {
            test::ReferenceRunner runner(gpu, package, kViewSize);
            const test::Means means = runner.render(camera, {.maxBounces = 16}, 1024);
            expected = paintGreen(means.emission) + paintGreen(means.direct) + paintGreen(means.indirect);
        }
        // The spatial filter's last step composes the lit view, or without the filter the temporal pass.
        std::array<double, 2> ratios{};
        for (size_t variant = 0; variant < ratios.size(); ++variant) {
            renderer::RealtimeSettings settings{.seed = 7};
            if (variant == 1) {
                settings.spatialFilterIterations = 0;
            }
            std::mt19937 random(1);
            LightImages images;
            RestirRunner runner(gpu, package, kViewSize);
            runner.appJitter(true);
            runner.readImages(false);
            runner.render(camera, settings, kSettle, random, images);
            runner.readImages(true);
            double sum = 0.0;
            for (uint32_t frame = 0; frame < kFrames; ++frame) {
                runner.render(camera, settings, 1, random, images, true, true);
                sum += paintGreen(images.radiance);
            }
            ratios[variant] = sum / (kFrames * expected);
        }
        MESSAGE(std::format("green light of the paint under a smooth coat over the reference's: {:.4f} with the "
                            "spatial filter, {:.4f} without",
                            ratios[0], ratios[1]));
        CHECK(std::abs(ratios[0] - 1.0) <= 0.05);
        CHECK(std::abs(ratios[1] - 1.0) <= 0.05);
    });
}

namespace {

// sheer_curtain (M10 step 4, decision 0191): a strafe past the curtain (0.8 m, 2 cm a frame, after 60 still frames),
// then the first stopped frame's lit radiance over the curtain's middle, against the settled view at the end pose.
double curtainAfterStrafe(GpuContext& gpu, const renderer::RealtimeSettings& settings) {
    constexpr VkExtent2D kViewSize{.width = 320, .height = 180};
    constexpr uint32_t kStill = 60;
    constexpr uint32_t kMove = 40;
    const scene::Package package = test::loadCooked("sheer_curtain");
    const renderer::Camera start = test::packageCamera(package);
    const auto moved = [&](float share) {
        constexpr float kStrafe = 0.8F; // meters, sideways over the move
        renderer::Camera camera = start;
        camera.viewToWorld[0][3] += share * kStrafe;
        return camera;
    };
    // The curtain's middle at the end pose, clear of its edges.
    const auto curtainMean = [&](const std::vector<float4>& frame) {
        double sum = 0.0;
        for (uint32_t y = 15; y < 100; ++y) {
            for (uint32_t x = 175; x < 290; ++x) {
                sum += luminance(frame[(size_t{y} * kViewSize.width) + x]);
            }
        }
        return sum;
    };
    std::mt19937 random(1);
    LightImages images;
    {
        RestirRunner settled(gpu, package, kViewSize);
        settled.appJitter(true);
        settled.readImages(false);
        settled.render(moved(1.0F), settings, 127, random, images);
        settled.readImages(true);
        settled.render(moved(1.0F), settings, 1, random, images, true, true);
    }
    const double target = curtainMean(images.radiance);
    RestirRunner runner(gpu, package, kViewSize);
    runner.appJitter(true);
    runner.readImages(false);
    runner.render(start, settings, kStill, random, images);
    for (uint32_t i = 1; i <= kMove; ++i) {
        runner.render(moved(static_cast<float>(i) / kMove), settings, 1, random, images, true, true);
    }
    runner.readImages(true);
    runner.render(moved(1.0F), settings, 1, random, images, true, true);
    return curtainMean(images.radiance) / target;
}

renderer::RealtimeSettings curtainSettings() {
    renderer::RealtimeSettings settings{.seed = 7};
    settings.jitter = true;
    settings.resolve = true;
    return settings;
}

} // namespace

// The reactive mask (M10 step 4, decision 0191): a sheer curtain (sheer_curtain: stochastic opacity, alpha 0.5) is seen
// as one layer or the other from frame to frame, so each of its pixels' history is the layers' mean. In motion the
// Karis weights pulled that mean toward the darker layer; the reactive mask's pixels blend without them.
TEST_CASE("the reactive mask keeps a sheer curtain's light through a strafe") {
    runGpuTest([](GpuContext& gpu) {
        std::array<double, 2> ratios{};
        for (size_t variant = 0; variant < ratios.size(); ++variant) {
            renderer::RealtimeSettings settings = curtainSettings();
            settings.resolveReactive = variant == 1;
            ratios[variant] = curtainAfterStrafe(gpu, settings);
        }
        MESSAGE(
            std::format("the curtain on stopping after a strafe against the settled view: without the reactive mask "
                        "{:+.2f}%, with it {:+.2f}%",
                        100.0 * (ratios[0] - 1.0), 100.0 * (ratios[1] - 1.0)));
        // Measured 2026-12-06 (release), seeds 7, 1, 2 and 3: without the mask -4.00, -3.25, -3.02 and -3.50%, with it
        // +1.38, +2.12, +2.45 and +1.93%, the gap 5.4% at every seed. The rest of the gap to the settled view, here at
        // 320 x 180, is something else: at 1440p in the app the stopped frame read 0.65 display levels below the
        // reference with the mask, the settled frame 0.34 below.
        CHECK(ratios[1] - ratios[0] > 0.03);
        CHECK(ratios[1] > 0.99);
    });
}

// A measurement, not a check (run it by name, in release): the curtain after the strafe with each of the resolve's
// parts off in turn, and without the resolve, to find what leaves it bright with the reactive mask on.
TEST_CASE("the resolve's parts on a sheer curtain after a strafe (measurement)" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        const auto variant = [&](const char* name, auto change) {
            renderer::RealtimeSettings settings = curtainSettings();
            change(settings);
            MESSAGE(std::format("{}: {:+.2f}%", name, 100.0 * (curtainAfterStrafe(gpu, settings) - 1.0)));
        };
        variant("defaults", [](renderer::RealtimeSettings&) {});
        variant("no Karis weights", [](renderer::RealtimeSettings& s) { s.resolveKarisWeights = false; });
        variant("the reactive mask along its own motion",
                [](renderer::RealtimeSettings& s) { s.resolveReactiveOwnMotion = true; });
        variant("no clipping", [](renderer::RealtimeSettings& s) { s.resolveClip = false; });
        variant("bilinear history", [](renderer::RealtimeSettings& s) { s.resolveCatmullRom = false; });
        variant("the pixel's own motion", [](renderer::RealtimeSettings& s) { s.resolveClosestDepth = false; });
        variant("no edge history", [](renderer::RealtimeSettings& s) { s.resolveEdgeHistory = false; });
        variant("no motion share", [](renderer::RealtimeSettings& s) { s.resolveMotionPixels = 0.0F; });
        variant("no neighborhood validity",
                [](renderer::RealtimeSettings& s) { s.resolveNeighborhoodValidity = false; });
        variant("no resolve", [](renderer::RealtimeSettings& s) { s.resolve = false; });
        variant("no resolve, no jitter", [](renderer::RealtimeSettings& s) {
            s.resolve = false;
            s.jitter = false;
        });
    });
}
