// Light groups (plan: Emissive triangle lighting › Light groups; the design notes, step 6): the scene's
// group table and its powers, and the rendered effect of a multiplier, on light_groups.gltf: two ceiling lamps that
// share a mesh and a material, the left one in "left", the right one in "right" by its parent node, and a warm sconce
// in "left".

#include "GpuContext.h"
#include "ReferenceRunner.h"
#include "common/Statistics.h"
#include "core/Math.h"
#include "graph/RenderGraph.h"
#include "renderer/FiniteCheck.h"
#include "renderer/Reference.h"
#include "scene/GpuScene.h"
#include "scene/Package.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <format>
#include <functional>
#include <limits>
#include <numbers>
#include <optional>
#include <string>
#include <vector>

using namespace vcpt;
using vcpt::test::GpuContext;
using vcpt::test::loadCooked;
using vcpt::test::Means;
using vcpt::test::packageCamera;
using vcpt::test::ReferenceRunner;
using vcpt::test::requireOk;
using vcpt::test::runFrame;
using vcpt::test::runGpuTest;

namespace {

// The scene's emitters, as tools/scenes/make_test_scenes.py builds them: a 0.3 m square lamp of radiance 20 per
// channel (stored units), and a 0.2 x 0.1 m sconce of (30, 18, 8), one-sided, so power = area x luminance x pi.
constexpr float3 kLampRadiance{20.0F, 20.0F, 20.0F};
constexpr float3 kSconceRadiance{30.0F, 18.0F, 8.0F};
constexpr double kLampArea = 0.3 * 0.3;
constexpr double kSconceArea = 0.2 * 0.1;

double power(double area, const float3& radiance, const float3& multiplier) {
    return area * luminance(radiance * multiplier) * std::numbers::pi;
}

// The power of the left group (a lamp and the sconce) and of the right group (a lamp) at these multipliers.
double leftPower(const float3& multiplier) {
    return power(kLampArea, kLampRadiance, multiplier) + power(kSconceArea, kSconceRadiance, multiplier);
}
double rightPower(const float3& multiplier) {
    return power(kLampArea, kLampRadiance, multiplier);
}

constexpr float3 kOn{1.0F, 1.0F, 1.0F};
constexpr float3 kOff{0.0F, 0.0F, 0.0F};

// One frame of the scene's own passes. Returns the light groups it reported as changed.
std::vector<uint32_t> sceneFrame(GpuContext& gpu, graph::RenderGraph& graph, scene::GpuScene& scene) {
    std::vector<uint32_t> changed;
    runFrame(gpu, [&](const rhi::Frame& frame) {
        const scene::SceneBindings bindings = requireOk(scene.declareFrame(graph, *frame.transient));
        changed = bindings.changedLightGroups;
        requireOk(graph.execute(frame));
    });
    return changed;
}

} // namespace

// Names are global across packages (decision 0023), a node without a name takes its nearest named ancestor's, a group
// set before its package arrives keeps its setting, and each emitter's selection power is its group's multiplier,
// color included, applied to its power per channel, in the alias table and the light BVH's φ alike.
TEST_CASE("light groups are global names, inherited by child nodes, and scale their emitters' power") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("light_groups");
        graph::RenderGraph graph(*gpu.resources, *gpu.pipelines, *gpu.bindless);
        const auto scene = requireOk(scene::GpuScene::create(gpu.device, *gpu.resources, *gpu.frames, *gpu.pipelines));
        const auto emitted = [&] {
            return scene->stats().emittedPower;
        };

        // Set before any package brings it: the group exists, and the right lamp arrives dark.
        requireOk(scene->setLightGroup("right", kOff));
        CHECK(scene->stats().lightGroups == 1);
        const std::optional<uint32_t> right = scene->findLightGroup("right");
        REQUIRE(right.has_value());
        CHECK(*right == 1);
        const scene::PackageId first = requireOk(scene->addPackage(package, {.name = "first"}));
        CHECK(scene->stats().lightGroups == 2);
        const std::optional<uint32_t> left = scene->findLightGroup("left");
        REQUIRE(left.has_value());
        CHECK(scene->stats().emitters == 6); // two triangles per lamp and sconce
        sceneFrame(gpu, graph, *scene);
        CHECK(emitted() == doctest::Approx(leftPower(kOn)).epsilon(1e-5));

        // On again, in the same frame's selection weights.
        uint64_t version = scene->version();
        requireOk(scene->setLightGroup("right", kOn));
        CHECK(scene->version() > version);
        version = scene->version();
        requireOk(scene->setLightGroup("right", kOn)); // unchanged: no new version
        CHECK(scene->version() == version);
        CHECK(sceneFrame(gpu, graph, *scene) == std::vector<uint32_t>{*right});
        CHECK(sceneFrame(gpu, graph, *scene).empty());
        CHECK(emitted() == doctest::Approx(leftPower(kOn) + rightPower(kOn)).epsilon(1e-5));

        // A colored multiplier weighs each channel: the warm sconce loses less to a red tint than the white lamp.
        const float3 tint{1.0F, 0.5F, 0.25F};
        requireOk(scene->setLightGroup("left", float3{0.2F, 0.2F, 0.2F}));
        requireOk(scene->setLightGroup("left", tint)); // twice in one frame: reported once
        CHECK(sceneFrame(gpu, graph, *scene) == std::vector<uint32_t>{*left});
        CHECK(emitted() == doctest::Approx(leftPower(tint) + rightPower(kOn)).epsilon(1e-5));
        // The light BVH's root holds the whole power: φ was refit, not left at the emitters' own.
        REQUIRE_FALSE(scene->lightBvh().nodes.empty());
        CHECK(scene->lightBvh().nodes[0].power == doctest::Approx(emitted()).epsilon(1e-5));

        // A second copy of the package shares the groups: switching "left" off darkens both copies' left lights.
        const scene::PackageId second = requireOk(
            scene->addPackage(package, {.name = "second", .placement = makeTranslation({10.0F, 0.0F, 0.0F})}));
        CHECK(scene->stats().lightGroups == 2);
        requireOk(scene->setLightGroup("left", kOff));
        sceneFrame(gpu, graph, *scene);
        CHECK(emitted() == doctest::Approx(2.0 * rightPower(kOn)).epsilon(1e-5));

        // Every group off: nothing can be selected, and the tables still upload.
        requireOk(scene->setLightGroup("right", kOff));
        sceneFrame(gpu, graph, *scene);
        CHECK(emitted() == 0.0);
        CHECK(scene->lightBvh().nodes[0].power == 0.0F);

        // Groups outlive their packages, with their settings.
        CHECK(scene->removePackage(first));
        CHECK(scene->removePackage(second));
        sceneFrame(gpu, graph, *scene);
        CHECK(scene->stats().lightGroups == 2);
        CHECK(scene->lightGroups()[*left].multiplier == kOff);

        // The default group is always 1, and multipliers are finite and non-negative.
        CHECK_FALSE(scene->setLightGroup("", kOff).has_value());
        CHECK_FALSE(scene->setLightGroup("left", float3{-1.0F, 1.0F, 1.0F}).has_value());
        CHECK_FALSE(
            scene->setLightGroup("left", float3{std::numeric_limits<float>::quiet_NaN(), 1.0F, 1.0F}).has_value());
        CHECK(scene->lightGroups()[0].multiplier == kOn);
        requireOk(gpu.frames->waitIdle());
    });
}

// Plan: "A group set to 0 goes dark on screen and stops lighting the room in the same frame." With every group at 0,
// the first frame after the change is exactly black in every component, whatever the strategy or the selection: the
// emission the camera sees, light sampling (the alias table and the light BVH select nothing) and BSDF-found emitters
// (black) all contribute nothing, and nothing turns NaN on the way.
TEST_CASE("a light group at 0 is dark on screen and lights nothing, in the same frame") {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kExtent{.width = 64, .height = 64};
        const scene::Package package = loadCooked("light_groups");
        const renderer::Camera camera = packageCamera(package);
        ReferenceRunner runner(gpu, package, kExtent);
        using enum renderer::ReferenceStrategy;
        using enum renderer::LightSelection;
        const auto sum = [](const Means& means) {
            double total = 0.0;
            for (const auto* layer : {&means.emission, &means.direct, &means.indirect}) {
                for (const float4& value : *layer) {
                    total += std::abs(value.x) + std::abs(value.y) + std::abs(value.z);
                }
            }
            return total;
        };
        for (const renderer::ReferenceStrategy strategy : {Mis, LightOnly, BsdfOnly}) {
            for (const renderer::LightSelection selection : {Alias, Bvh}) {
                CAPTURE(static_cast<int>(strategy));
                CAPTURE(static_cast<int>(selection));
                const renderer::ReferenceSettings settings{.strategy = strategy, .lightSelection = selection};
                requireOk(runner.scene().setLightGroup("left", kOn));
                requireOk(runner.scene().setLightGroup("right", kOn));
                CHECK(sum(runner.render(camera, settings, 4)) > 0.0);
                requireOk(runner.scene().setLightGroup("left", kOff));
                requireOk(runner.scene().setLightGroup("right", kOff));
                CHECK(sum(runner.render(camera, settings, 1)) == 0.0);
            }
        }
        CHECK(runner.finiteReports().empty());
    });
}

// Light is linear in the multipliers: per pixel, the image with both groups on has the mean of the sum of the images
// with each alone, and the left group tinted by c has c times the mean of it at 1, channel by channel. Each image
// samples differently (selection follows the powers), so the identities hold in expectation: paired per pixel, they
// get a t-test per block, component and channel, as the MIS consistency test does. A multiplier missing from one
// lookup (the camera's emission, light samples, BSDF-found emitters) fails it. The selection weights only move noise
// around, so the power test above checks them instead.
TEST_CASE("light groups scale the light linearly, color included, through every estimator") {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kExtent{.width = 64, .height = 64};
        static constexpr uint32_t kSamples = 128;
        constexpr uint32_t kBlocksPerSide = 4;
        const scene::Package package = loadCooked("light_groups");
        const renderer::Camera camera = packageCamera(package);
        ReferenceRunner runner(gpu, package, kExtent);
        const float3 tint{1.0F, 0.5F, 0.25F};
        const auto render = [&](const float3& left, const float3& right, renderer::LightSelection selection) {
            requireOk(runner.scene().setLightGroup("left", left));
            requireOk(runner.scene().setLightGroup("right", right));
            return runner.render(camera, {.lightSelection = selection}, kSamples);
        };

        struct Identity {
            std::string name;
            // Per pixel and channel: what must have mean zero.
            std::function<float(size_t component, size_t pixel, size_t channel)> difference;
            std::function<float(size_t component, size_t pixel, size_t channel)> level;
        };
        double lit = 0.0;
        for (const renderer::LightSelection selection :
             {renderer::LightSelection::Alias, renderer::LightSelection::Bvh}) {
            const Means both = render(kOn, kOn, selection);
            const Means leftOnly = render(kOn, kOff, selection);
            const Means rightOnly = render(kOff, kOn, selection);
            const Means tinted = render(tint, kOff, selection);
            const auto layer = [](const Means& means, size_t component) -> const std::vector<float4>& {
                return component == 0 ? means.emission : (component == 1 ? means.direct : means.indirect);
            };
            const std::array identities = {
                Identity{.name = "both = left + right",
                         .difference =
                             [&](size_t c, size_t p, size_t k) {
                                 return layer(both, c)[p][k] - layer(leftOnly, c)[p][k] - layer(rightOnly, c)[p][k];
                             },
                         .level =
                             [&](size_t c, size_t p, size_t k) {
                                 return layer(both, c)[p][k];
                             }},
                Identity{.name = "tinted = tint x left",
                         .difference =
                             [&](size_t c, size_t p, size_t k) {
                                 return layer(tinted, c)[p][k] - (tint[k] * layer(leftOnly, c)[p][k]);
                             },
                         .level =
                             [&](size_t c, size_t p, size_t k) {
                                 return layer(tinted, c)[p][k];
                             }},
            };
            constexpr uint32_t kBlockSide = kExtent.width / kBlocksPerSide;
            constexpr uint32_t kBlockPixels = kBlockSide * kBlockSide;
            const auto tests = static_cast<uint32_t>(2 * identities.size() * 3 * 3 * kBlocksPerSide * kBlocksPerSide);
            const double quantile =
                test::studentTQuantile(1.0 - (0.5 * test::sidakLevel(1e-3, tests)), double{kBlockPixels} - 1.0);
            for (const Identity& identity : identities) {
                for (size_t c = 0; c < 3; ++c) {
                    for (size_t k = 0; k < 3; ++k) {
                        for (uint32_t by = 0; by < kBlocksPerSide; ++by) {
                            for (uint32_t bx = 0; bx < kBlocksPerSide; ++bx) {
                                double sum = 0.0;
                                double sumSquares = 0.0;
                                double level = 0.0;
                                for (uint32_t y = by * kBlockSide; y < (by + 1) * kBlockSide; ++y) {
                                    for (uint32_t x = bx * kBlockSide; x < (bx + 1) * kBlockSide; ++x) {
                                        const size_t pixel = (size_t{y} * kExtent.width) + x;
                                        const double difference = identity.difference(c, pixel, k);
                                        sum += difference;
                                        sumSquares += difference * difference;
                                        level += identity.level(c, pixel, k);
                                    }
                                }
                                lit += level;
                                const double mean = sum / kBlockPixels;
                                const double variance = (sumSquares - (sum * mean)) / (kBlockPixels - 1);
                                const double standardError = std::sqrt(std::max(variance, 0.0) / kBlockPixels);
                                // The emission the camera sees is the same in every image but for the multiplier, so
                                // its differences are float rounding with no noise: a floor of 1e-6 of the level.
                                const double bound =
                                    std::max(quantile * standardError, 1e-6 * std::abs(level) / kBlockPixels);
                                INFO(std::format("{}, selection {}, component {}, channel {}, block ({}, {}): mean "
                                                 "{:.6g}, difference {:.4g} ± {:.3g} (bound {:.3g})",
                                                 identity.name, static_cast<int>(selection), c, "RGB"[k], bx, by,
                                                 level / kBlockPixels, mean, standardError, bound));
                                CHECK(std::abs(mean) <= bound);
                            }
                        }
                    }
                }
            }
        }
        CHECK(lit > 0.0);
        CHECK(runner.finiteReports().empty());
    });
}
