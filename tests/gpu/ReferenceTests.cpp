// The reference path tracer (the design notes, step 4): MIS against each of its strategies
// alone, and the accumulation's reset. The rendered furnace (step 6) and the Mitsuba comparison (step 7) test the
// transport's values; these test that its estimators agree and that frames add up as they should.

#include "GpuContext.h"
#include "ReferenceRunner.h"
#include "common/Statistics.h"
#include "core/Math.h"
#include "renderer/FiniteCheck.h"
#include "renderer/Reference.h"
#include "scene/Package.h"
#include "scene/SceneGraph.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <span>
#include <string>
#include <utility>
#include <vector>

using namespace vcpt;
using vcpt::test::GpuContext;
using vcpt::test::loadCooked;
using vcpt::test::Means;
using vcpt::test::packageCamera;
using vcpt::test::ReferenceRunner;
using vcpt::test::runGpuTest;

namespace {

double luminance(const float4& value) {
    return (0.2126 * value.x) + (0.7152 * value.y) + (0.0722 * value.z);
}

bool allFinite(const std::vector<float4>& values) {
    for (const float4& value : values) {
        if (!std::isfinite(value.x) || !std::isfinite(value.y) || !std::isfinite(value.z)) {
            return false;
        }
    }
    return true;
}

// Two estimators of the same image, compared pixel by pixel.
struct Comparison {
    const char* name = nullptr;
    const std::vector<float4>* reference = nullptr;
    const std::vector<float4>* other = nullptr;
    double precisionFloor = 0.0; // relative to the block's reference mean
};

// Pixels are independent, so the luminance differences over a block of pixels give a paired t-test of their mean,
// block by block, Šidák-corrected over every block of every comparison. Returns the references' summed luminance, so a
// caller can check the image isn't black.
double checkComparisons(std::span<const Comparison> comparisons, VkExtent2D extent, uint32_t blocksPerSide) {
    const uint32_t blockSide = extent.width / blocksPerSide;
    const uint32_t blockPixels = blockSide * blockSide;
    const auto tests = static_cast<uint32_t>(comparisons.size() * blocksPerSide * blocksPerSide);
    const double quantile =
        test::studentTQuantile(1.0 - (0.5 * test::sidakLevel(1e-3, tests)), static_cast<double>(blockPixels) - 1.0);
    double total = 0.0;
    for (const Comparison& comparison : comparisons) {
        for (uint32_t by = 0; by < blocksPerSide; ++by) {
            for (uint32_t bx = 0; bx < blocksPerSide; ++bx) {
                double sum = 0.0;
                double sumSquares = 0.0;
                double level = 0.0;
                for (uint32_t y = by * blockSide; y < (by + 1) * blockSide; ++y) {
                    for (uint32_t x = bx * blockSide; x < (bx + 1) * blockSide; ++x) {
                        const size_t pixel = (size_t{y} * extent.width) + x;
                        const double a = luminance((*comparison.reference)[pixel]);
                        const double difference = a - luminance((*comparison.other)[pixel]);
                        sum += difference;
                        sumSquares += difference * difference;
                        level += a;
                    }
                }
                total += level;
                const double mean = sum / blockPixels;
                const double variance = (sumSquares - (sum * mean)) / (blockPixels - 1);
                const double standardError = std::sqrt(std::max(variance, 0.0) / blockPixels);
                INFO(std::format("{}, block ({}, {}): reference mean {:.6g}, difference {:.4g} ± {:.3g} (bound {:.3g})",
                                 comparison.name, bx, by, level / blockPixels, mean, standardError,
                                 quantile * standardError));
                CHECK(std::abs(mean) <=
                      std::max(quantile * standardError, comparison.precisionFloor * level / blockPixels));
            }
        }
    }
    return total;
}

} // namespace

// Light sampling alone, BSDF sampling alone and their MIS combination are three unbiased estimators of the same
// image, with either light selection (the alias table or the light BVH) and either way of picking a point on a triangle
// (by area or by solid angle), so per pixel, MIS minus any of them has mean zero. Pixels are independent, so the
// differences over a block of pixels give a paired t-test of that mean, block by block and component by component (a
// mistake that adds light in one place and removes it in another can't cancel). A wrong PDF on either side, or a
// misweighted MIS, fails it.
TEST_CASE("the reference's MIS agrees with light sampling alone, BSDF sampling alone, and the light BVH") {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kExtent{.width = 64, .height = 64};
        static constexpr uint32_t kSamples = 128;
        constexpr uint32_t kBlocksPerSide = 4;
        const scene::Package package = loadCooked("cornell_box");
        const renderer::Camera camera = packageCamera(package);
        ReferenceRunner runner(gpu, package, kExtent);
        const auto render = [&](renderer::ReferenceStrategy strategy, renderer::LightSelection selection,
                                renderer::TriangleSampling sampling = renderer::TriangleSampling::Area) {
            return runner.render(
                camera, {.strategy = strategy, .lightSelection = selection, .triangleSampling = sampling}, kSamples);
        };
        using enum renderer::ReferenceStrategy;
        using enum renderer::LightSelection;
        using enum renderer::TriangleSampling;
        const Means mis = render(Mis, Alias);
        const Means lightOnly = render(LightOnly, Alias);
        const Means bsdfOnly = render(BsdfOnly, Alias);
        const Means misBvh = render(Mis, Bvh);
        const Means lightOnlyBvh = render(LightOnly, Bvh);
        const Means misSolidAngle = render(Mis, Bvh, SolidAngle);
        const Means lightOnlySolidAngle = render(LightOnly, Bvh, SolidAngle);
        for (const Means* means :
             {&mis, &lightOnly, &bsdfOnly, &misBvh, &lightOnlyBvh, &misSolidAngle, &lightOnlySolidAngle}) {
            CHECK(allFinite(means->emission));
            CHECK(allFinite(means->direct));
            CHECK(allFinite(means->indirect));
        }
        // The camera rays are the same in every strategy, so the emission they see is too.
        CHECK(mis.emission == lightOnly.emission);
        CHECK(mis.emission == bsdfOnly.emission);
        CHECK(mis.emission == misBvh.emission);
        CHECK(mis.emission == misSolidAngle.emission);

        // The Cornell light's two triangles have the same box, normal and power, so the light BVH gives each exactly
        // the alias table's probability, to rounding: the BVH images differ from the alias ones only by float
        // rounding, which the t-test would read as a bias with a vanishing standard error. Those comparisons get a
        // precision floor of 1e-6 of the block's mean; the integrating sphere's furnace (320 emitters) tests the BVH
        // where its probabilities really differ.
        const std::array comparisons = {
            Comparison{.name = "direct, light only", .reference = &mis.direct, .other = &lightOnly.direct},
            Comparison{.name = "direct, BSDF only", .reference = &mis.direct, .other = &bsdfOnly.direct},
            Comparison{.name = "indirect, light only", .reference = &mis.indirect, .other = &lightOnly.indirect},
            Comparison{.name = "indirect, BSDF only", .reference = &mis.indirect, .other = &bsdfOnly.indirect},
            Comparison{
                .name = "direct, BVH MIS", .reference = &mis.direct, .other = &misBvh.direct, .precisionFloor = 1e-6},
            Comparison{.name = "direct, BVH light only",
                       .reference = &mis.direct,
                       .other = &lightOnlyBvh.direct,
                       .precisionFloor = 1e-6},
            Comparison{.name = "indirect, BVH MIS",
                       .reference = &mis.indirect,
                       .other = &misBvh.indirect,
                       .precisionFloor = 1e-6},
            Comparison{.name = "indirect, BVH light only",
                       .reference = &mis.indirect,
                       .other = &lightOnlyBvh.indirect,
                       .precisionFloor = 1e-6},
            // Solid-angle sampling picks different points, so these differ by real noise: no floor.
            Comparison{.name = "direct, solid angle MIS", .reference = &mis.direct, .other = &misSolidAngle.direct},
            Comparison{.name = "direct, solid angle light only",
                       .reference = &mis.direct,
                       .other = &lightOnlySolidAngle.direct},
            Comparison{
                .name = "indirect, solid angle MIS", .reference = &mis.indirect, .other = &misSolidAngle.indirect},
            Comparison{.name = "indirect, solid angle light only",
                       .reference = &mis.indirect,
                       .other = &lightOnlySolidAngle.indirect},
        };
        const double totalMis = checkComparisons(comparisons, kExtent, kBlocksPerSide);
        // The box is lit: a test of an all-black image would pass trivially.
        CHECK(totalMis > 0.0);
        // And no sample of any strategy was NaN or Inf.
        const std::vector<renderer::FiniteReport> reports = runner.finiteReports();
        for (const renderer::FiniteReport& report : reports) {
            INFO(std::format("frame {}: {} at ({}, {})", report.frame, report.check, report.x, report.y));
        }
        CHECK(reports.empty());
    });
}

// The spotlight scene's emission profiles (plan: Emission profiles, "Estimator consistency ... catches PDF mismatches
// the furnace tests cannot, including in emission profiles"): a 15/35 degree spot and a two-sided 0/60 degree panel.
// Light sampling alone sees the profile through the light sample's radiance, BSDF sampling alone through the
// emission its rays find, and the light BVH skips whatever its cone says can't be reached: if the profile differed
// between the two lookups, or the BVH's cone cut off light the profile still sends, the images would disagree.
TEST_CASE("the reference's estimators agree on emission profiles, with every light selection and triangle sampling") {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kExtent{.width = 64, .height = 64};
        static constexpr uint32_t kSamples = 256;
        constexpr uint32_t kBlocksPerSide = 4;
        const scene::Package package = loadCooked("spotlight");
        const renderer::Camera camera = packageCamera(package);
        ReferenceRunner runner(gpu, package, kExtent);
        const auto render = [&](renderer::ReferenceStrategy strategy, renderer::LightSelection selection,
                                renderer::TriangleSampling sampling) {
            return runner.render(
                camera, {.strategy = strategy, .lightSelection = selection, .triangleSampling = sampling}, kSamples);
        };
        using enum renderer::ReferenceStrategy;
        using enum renderer::LightSelection;
        using enum renderer::TriangleSampling;
        const Means mis = render(Mis, Alias, Area);
        const Means lightOnly = render(LightOnly, Alias, Area);
        const Means bsdfOnly = render(BsdfOnly, Alias, Area);
        const Means lightOnlyBvh = render(LightOnly, Bvh, Area);
        const Means lightOnlySolidAngle = render(LightOnly, Bvh, SolidAngle);
        const Means misSolidAngle = render(Mis, Bvh, SolidAngle);
        for (const Means* means : {&mis, &lightOnly, &bsdfOnly, &lightOnlyBvh, &lightOnlySolidAngle, &misSolidAngle}) {
            CHECK(allFinite(means->emission));
            CHECK(allFinite(means->direct));
            CHECK(allFinite(means->indirect));
        }
        CHECK(mis.emission == bsdfOnly.emission);
        const std::array comparisons = {
            Comparison{.name = "direct, light only", .reference = &mis.direct, .other = &lightOnly.direct},
            Comparison{.name = "direct, BSDF only", .reference = &mis.direct, .other = &bsdfOnly.direct},
            Comparison{.name = "direct, BVH light only", .reference = &mis.direct, .other = &lightOnlyBvh.direct},
            Comparison{.name = "direct, solid angle light only",
                       .reference = &mis.direct,
                       .other = &lightOnlySolidAngle.direct},
            Comparison{.name = "direct, solid angle MIS", .reference = &mis.direct, .other = &misSolidAngle.direct},
            Comparison{.name = "indirect, light only", .reference = &mis.indirect, .other = &lightOnly.indirect},
            Comparison{.name = "indirect, BSDF only", .reference = &mis.indirect, .other = &bsdfOnly.indirect},
            Comparison{.name = "indirect, BVH light only", .reference = &mis.indirect, .other = &lightOnlyBvh.indirect},
            Comparison{.name = "indirect, solid angle light only",
                       .reference = &mis.indirect,
                       .other = &lightOnlySolidAngle.indirect},
        };
        CHECK(checkComparisons(comparisons, kExtent, kBlocksPerSide) > 0.0);
        CHECK(runner.finiteReports().empty());
    });
}

// Emitter pieces (the design notes) change which emitter a point of a light belongs
// to, never the light: the same image with every emitter divided must agree with the whole one, for MIS, light
// sampling alone (with either selection and either way of picking a point) and BSDF sampling alone, whose emission
// hits now look up their piece for the MIS weight. The Cornell box's light in 6 x 6 pieces a triangle, the grazing
// strip in 31 x 31 (3 m long and close to the floor, so its pieces' probabilities differ widely: a hit that looked up
// the wrong piece weighs its emission wrongly there, where the other two scenes barely show it), and the slot scene's
// attic panel in 11 x 11.
TEST_CASE("the reference's estimators agree with emitters divided into pieces") {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kExtent{.width = 64, .height = 64};
        static constexpr uint32_t kSamples = 256;
        constexpr uint32_t kBlocksPerSide = 4;
        for (const auto& [name, pieceSize] : {std::pair{"cornell_box", 0.03F}, std::pair{"grazing_emitter", 0.1F},
                                              std::pair{"light_through_slot", 0.5F}}) {
            const std::string sceneName = name;
            CAPTURE(sceneName);
            const scene::Package package = loadCooked(name);
            const renderer::Camera camera = packageCamera(package);
            ReferenceRunner whole(gpu, package, kExtent);
            ReferenceRunner pieces(gpu, package, kExtent, {.name = "pieces", .emitterPieceSize = pieceSize});
            CHECK(pieces.scene().stats().emitters >= 36 * whole.scene().stats().emitters);
            using enum renderer::ReferenceStrategy;
            using enum renderer::LightSelection;
            using enum renderer::TriangleSampling;
            const Means mis = whole.render(camera, {}, kSamples);
            const Means misPieces = pieces.render(camera, {}, kSamples);
            const Means lightPieces = pieces.render(camera, {.strategy = LightOnly}, kSamples);
            const Means lightAreaPieces =
                pieces.render(camera, {.strategy = LightOnly, .triangleSampling = Area}, kSamples);
            const Means lightAliasPieces =
                pieces.render(camera, {.strategy = LightOnly, .lightSelection = Alias}, kSamples);
            const Means bsdfPieces = pieces.render(camera, {.strategy = BsdfOnly}, kSamples);
            for (const Means* means :
                 {&mis, &misPieces, &lightPieces, &lightAreaPieces, &lightAliasPieces, &bsdfPieces}) {
                CHECK(allFinite(means->direct));
                CHECK(allFinite(means->indirect));
            }
            const std::array comparisons = {
                Comparison{.name = "direct, MIS in pieces", .reference = &mis.direct, .other = &misPieces.direct},
                Comparison{
                    .name = "direct, light only in pieces", .reference = &mis.direct, .other = &lightPieces.direct},
                Comparison{.name = "direct, light only by area in pieces",
                           .reference = &mis.direct,
                           .other = &lightAreaPieces.direct},
                Comparison{.name = "direct, light only from the alias table in pieces",
                           .reference = &mis.direct,
                           .other = &lightAliasPieces.direct},
                Comparison{
                    .name = "direct, BSDF only in pieces", .reference = &mis.direct, .other = &bsdfPieces.direct},
                Comparison{.name = "indirect, MIS in pieces", .reference = &mis.indirect, .other = &misPieces.indirect},
                Comparison{.name = "indirect, light only in pieces",
                           .reference = &mis.indirect,
                           .other = &lightPieces.indirect},
            };
            CHECK(checkComparisons(comparisons, kExtent, kBlocksPerSide) > 0.0);
            CHECK(whole.finiteReports().empty());
            CHECK(pieces.finiteReports().empty());
        }
    });
}

// Moving emitters (plan: Moving lights): with moving_lights' clip at 0.7 s, its emissive cube has crossed the room and
// turned and its skinned bar has bent, away from the rest pose the light BVH was built in. The light BVH's light
// sampling alone must still agree with MIS and BSDF sampling: a refit that missed the pose would leave cones that
// skip faces now turned toward a point, and light-only images that lose their light.
TEST_CASE("the reference's estimators agree on moving emitters, the light BVH refit to their pose") {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kExtent{.width = 64, .height = 64};
        static constexpr uint32_t kSamples = 256;
        constexpr uint32_t kBlocksPerSide = 4;
        const scene::Package package = loadCooked("moving_lights");
        const renderer::Camera camera = packageCamera(package);
        ReferenceRunner runner(gpu, package, kExtent);
        runner.scene().setAnimation(runner.scene().packages().front(), {.clip = 0, .time = 0.7F});
        const auto render = [&](renderer::ReferenceStrategy strategy, renderer::LightSelection selection,
                                renderer::TriangleSampling sampling) {
            return runner.render(
                camera, {.strategy = strategy, .lightSelection = selection, .triangleSampling = sampling}, kSamples);
        };
        using enum renderer::ReferenceStrategy;
        using enum renderer::LightSelection;
        using enum renderer::TriangleSampling;
        const Means mis = render(Mis, Alias, Area);
        const Means bsdfOnly = render(BsdfOnly, Alias, Area);
        const Means lightOnlyBvh = render(LightOnly, Bvh, Area);
        const Means lightOnlySolidAngle = render(LightOnly, Bvh, SolidAngle);
        const Means misBvh = render(Mis, Bvh, SolidAngle);
        const std::array comparisons = {
            Comparison{.name = "direct, BSDF only", .reference = &mis.direct, .other = &bsdfOnly.direct},
            Comparison{.name = "direct, BVH light only", .reference = &mis.direct, .other = &lightOnlyBvh.direct},
            Comparison{.name = "direct, solid angle light only",
                       .reference = &mis.direct,
                       .other = &lightOnlySolidAngle.direct},
            Comparison{.name = "direct, BVH MIS", .reference = &mis.direct, .other = &misBvh.direct},
            Comparison{.name = "indirect, BSDF only", .reference = &mis.indirect, .other = &bsdfOnly.indirect},
            Comparison{.name = "indirect, BVH light only", .reference = &mis.indirect, .other = &lightOnlyBvh.indirect},
            Comparison{.name = "indirect, BVH MIS", .reference = &mis.indirect, .other = &misBvh.indirect},
        };
        CHECK(checkComparisons(comparisons, kExtent, kBlocksPerSide) > 0.0);
        CHECK(runner.finiteReports().empty());
    });
}

// The accumulation adds a sample per frame and starts over when the image would change: a reset's first frame is
// bit for bit the same as a fresh accumulation's.
// Thin glass (M10 step 3): panes pass light straight through for path rays and shadow rays alike, the transmit choice's
// probability folded into the BSDF strategy's density. Light sampling alone (its shadow rays carry the panes'
// transmittance), BSDF sampling alone (its rays pass through them) and MIS are then three estimators of the same image:
// a pane counted twice or missed by one strategy, the plan's "lamp behind a glass door", fails the paired t-test.
TEST_CASE("the reference's estimators agree through thin glass") {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kExtent{.width = 64, .height = 64};
        static constexpr uint32_t kSamples = 256;
        constexpr uint32_t kBlocksPerSide = 4;
        const scene::Package package = loadCooked("thin_glass");
        const renderer::Camera camera = packageCamera(package);
        ReferenceRunner runner(gpu, package, kExtent);
        using enum renderer::ReferenceStrategy;
        const Means mis = runner.render(camera, {.strategy = Mis}, kSamples);
        const Means lightOnly = runner.render(camera, {.strategy = LightOnly}, kSamples);
        const Means bsdfOnly = runner.render(camera, {.strategy = BsdfOnly}, kSamples);
        for (const Means* means : {&mis, &lightOnly, &bsdfOnly}) {
            CHECK(allFinite(means->emission));
            CHECK(allFinite(means->direct));
            CHECK(allFinite(means->indirect));
        }
        const std::array comparisons = {
            Comparison{.name = "direct, light only", .reference = &mis.direct, .other = &lightOnly.direct},
            Comparison{.name = "direct, BSDF only", .reference = &mis.direct, .other = &bsdfOnly.direct},
            Comparison{.name = "indirect, light only", .reference = &mis.indirect, .other = &lightOnly.indirect},
            Comparison{.name = "indirect, BSDF only", .reference = &mis.indirect, .other = &bsdfOnly.indirect},
        };
        CHECK(checkComparisons(comparisons, kExtent, kBlocksPerSide) > 0.0);
        CHECK(runner.finiteReports().empty());
    });
}

// An index-matched, untinted pane reflects nothing and passes everything, so thin_glass_invisible renders as the
// Cornell box. The two renders draw the same random numbers, and differ only by the rounding of the ray origins past
// the panes: a precision floor of 1e-4 of each block's mean, far below the 2% a pane at IOR 1.5 takes from the light
// under it.
TEST_CASE("an index-matched thin glass pane is invisible to the reference") {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kExtent{.width = 64, .height = 64};
        static constexpr uint32_t kSamples = 64;
        constexpr uint32_t kBlocksPerSide = 4;
        const scene::Package box = loadCooked("cornell_box");
        const scene::Package panes = loadCooked("thin_glass_invisible");
        const renderer::Camera camera = packageCamera(box);
        ReferenceRunner boxRunner(gpu, box, kExtent);
        const Means plain = boxRunner.render(camera, {}, kSamples);
        ReferenceRunner panesRunner(gpu, panes, kExtent);
        const Means through = panesRunner.render(camera, {}, kSamples);
        const std::array comparisons = {
            Comparison{
                .name = "emission", .reference = &plain.emission, .other = &through.emission, .precisionFloor = 1e-4},
            Comparison{.name = "direct", .reference = &plain.direct, .other = &through.direct, .precisionFloor = 1e-4},
            Comparison{
                .name = "indirect", .reference = &plain.indirect, .other = &through.indirect, .precisionFloor = 1e-4},
        };
        CHECK(checkComparisons(comparisons, kExtent, kBlocksPerSide) > 0.0);
    });
}

// Absorption inside solid glass along every segment that runs in it, whatever it ends on: glass_on_emitter's slabs
// stand sunk into an emissive floor, seen straight down, so the camera's segment from a slab's top face ends on the
// floor inside the glass. The absorbing slab halves the light over its 0.1 m (slightly more off axis, where the
// segment is longer); the clear one keeps it, Fresnel the same for both. The reference absorbed only segments that end
// on glass from behind, so both read the same, where the real-time chain (passes.PrimaryRays) absorbs.
TEST_CASE("the reference absorbs a segment inside glass that ends on a surface that isn't glass") {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kExtent{.width = 64, .height = 64};
        const scene::Package package = loadCooked("glass_on_emitter");
        const renderer::Camera camera = packageCamera(package);
        ReferenceRunner runner(gpu, package, kExtent);
        const Means means = runner.render(camera, {}, 16);
        CHECK(runner.finiteReports().empty());
        std::array<double, 2> sums{};
        std::array<uint32_t, 2> counts{};
        for (uint32_t y = 0; y < kExtent.height; ++y) {
            for (uint32_t x = 0; x < kExtent.width; ++x) {
                const Ray ray = cameraRay(camera.viewToWorld, camera.verticalFov, uint2{kExtent.width, kExtent.height},
                                          float2{static_cast<float>(x) + 0.5F, static_cast<float>(y) + 0.5F});
                const float3 top = ray.origin + (ray.direction * ((0.1F - ray.origin.y) / ray.direction.y));
                const float offset = std::abs(top.x) - 0.25F; // from either slab's center
                if (std::abs(top.z) > 0.12F || std::abs(offset) > 0.12F) {
                    continue;
                }
                const size_t i = (size_t{y} * kExtent.width) + x;
                const size_t slab = top.x > 0.0F ? 1 : 0; // the absorbing one at +x
                sums[slab] += means.emission[i].x + means.direct[i].x + means.indirect[i].x;
                ++counts[slab];
            }
        }
        REQUIRE(counts[0] > 100);
        REQUIRE(counts[1] > 100);
        const double ratio = (sums[1] / counts[1]) / (sums[0] / counts[0]);
        MESSAGE(std::format("glass_on_emitter: the absorbing slab's floor at {:.4f} of the clear one's ({} and {} "
                            "pixels), 0.5 on axis",
                            ratio, counts[1], counts[0]));
        CHECK(ratio > 0.48);
        CHECK(ratio < 0.505);
    });
}

TEST_CASE("the reference accumulates frames and resets when the camera moves") {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kExtent{.width = 32, .height = 32};
        const scene::Package package = loadCooked("cornell_box");
        const renderer::Camera camera = packageCamera(package);
        renderer::Camera moved = camera;
        moved.viewToWorld = mulAffine(makeTranslation({0.05F, 0.0F, 0.0F}), camera.viewToWorld);

        ReferenceRunner fresh(gpu, package, kExtent);
        const Means expected = fresh.render(moved, {}, 1);
        CHECK(fresh.reference().samples() == 1);

        ReferenceRunner runner(gpu, package, kExtent);
        const Means four = runner.render(camera, {}, 4);
        CHECK(runner.reference().samples() == 4);
        const Means reset = runner.render(moved, {}, 1);
        CHECK(runner.reference().samples() == 1);
        CHECK(reset.emission == expected.emission);
        CHECK(reset.direct == expected.direct);
        CHECK(reset.indirect == expected.indirect);
        // And a settings change resets too.
        runner.render(moved, {}, 2);
        CHECK(runner.reference().samples() == 3);
        runner.render(moved, {.maxBounces = 3}, 1);
        CHECK(runner.reference().samples() == 1);
        CHECK(four.direct != expected.direct);
    });
}

namespace {

// The package's `index`th camera, placed by its node.
renderer::Camera packageCameraAt(const scene::Package& package, uint32_t index) {
    const std::vector<float3x4> world = scene::computeWorldTransforms(package);
    for (uint32_t node = 0; node < package.nodes.size(); ++node) {
        if (package.nodes[node].camera != scene::kNone && index-- == 0) {
            return {.viewToWorld = world[node], .verticalFov = package.cameras[package.nodes[node].camera].verticalFov};
        }
    }
    FAIL("the package has too few cameras");
    return {};
}

} // namespace

// Light-only and display-only emitters (decision 0100). light_only's floor is lit by a light-only quad, beside a
// display-only panel; light_only_twin's by the same quad as an ordinary emitter, beside a black panel that emits
// nothing. The floors receive the same light, so the images agree block by block: a light-only emitter's light samples
// taken at a weight below 1 (as if a BSDF ray could find it), or a display-only panel that lit the floor, fails it.
TEST_CASE("light-only and display-only emitters light the floor as their ordinary twins do") {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kExtent{.width = 64, .height = 64};
        const scene::Package lightOnly = loadCooked("light_only");
        const scene::Package twin = loadCooked("light_only_twin");
        const renderer::Camera camera = packageCamera(lightOnly);
        const renderer::ReferenceSettings settings{};
        ReferenceRunner lightOnlyRunner(gpu, lightOnly, kExtent);
        const Means a = lightOnlyRunner.render(camera, settings, 256);
        ReferenceRunner twinRunner(gpu, twin, kExtent);
        const Means b = twinRunner.render(camera, settings, 256);
        CHECK(allFinite(a.direct));
        CHECK(allFinite(a.indirect));
        const std::array comparisons = {
            Comparison{.name = "direct", .reference = &b.direct, .other = &a.direct, .precisionFloor = 1e-3},
            Comparison{.name = "indirect", .reference = &b.indirect, .other = &a.indirect, .precisionFloor = 1e-3},
        };
        CHECK(checkComparisons(comparisons, kExtent, 4) > 0.0);
        double lightOnlyTotal = 0.0;
        double twinTotal = 0.0;
        for (size_t i = 0; i < a.direct.size(); ++i) {
            lightOnlyTotal += luminance(a.direct[i]) + luminance(a.indirect[i]);
            twinTotal += luminance(b.direct[i]) + luminance(b.indirect[i]);
        }
        INFO(std::format("floor light: light-only {:.9g}, twin {:.9g}", lightOnlyTotal, twinTotal));
        CHECK(std::abs(lightOnlyTotal - twinTotal) <= 0.01 * twinTotal);
    });
}

// From the fixture camera, which looks up at both: the twin's quad shows, light_only's doesn't (no ray hits a
// light-only emitter, so its pixels see the black beyond), and light_only's display-only panel shows at its own
// radiance where the twin's black panel shows nothing.
TEST_CASE("no ray sees a light-only emitter, and the camera sees a display-only one") {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kExtent{.width = 96, .height = 64};
        const scene::Package lightOnly = loadCooked("light_only");
        const scene::Package twin = loadCooked("light_only_twin");
        const renderer::Camera camera = packageCameraAt(lightOnly, 1);
        ReferenceRunner lightOnlyRunner(gpu, lightOnly, kExtent);
        const Means a = lightOnlyRunner.render(camera, {}, 4);
        ReferenceRunner twinRunner(gpu, twin, kExtent);
        const Means b = twinRunner.render(camera, {}, 4);
        constexpr double kQuad = 2.0;                                          // the quad's radiance, stored units
        const double panel = (0.2126 * 5.0) + (0.7152 * 3.0) + (0.0722 * 1.0); // the panel's luminance
        size_t quadPixels = 0;
        size_t panelPixels = 0;
        for (size_t i = 0; i < a.emission.size(); ++i) {
            const double twinEmission = luminance(b.emission[i]);
            const double emission = luminance(a.emission[i]);
            if (twinEmission > 0.5 * kQuad) {
                ++quadPixels;
                INFO("pixel ", i, ": the twin's quad ", twinEmission, ", light_only ", emission);
                CHECK(emission == 0.0);
            } else if (emission > 0.0) {
                // The camera rays jitter within the pixel, so the panel's edge pixels hold part of its radiance.
                INFO("pixel ", i, ": light_only's panel ", emission, ", the twin ", twinEmission);
                CHECK(emission <= 1.001 * panel);
                CHECK(twinEmission == 0.0);
                panelPixels += emission >= 0.999 * panel ? 1 : 0;
            }
        }
        INFO("quad pixels ", quadPixels, ", panel pixels ", panelPixels);
        CHECK(quadPixels > 20);
        CHECK(panelPixels > 20);
    });
}

// Receive-only surfaces (decision 0127): a white panel lit point-blank by a light-only quad, as a troffer's lens is.
// From the floor camera, the floor beside a receive-only panel must match the floor beside a black one: a path reaching
// the panel from the floor ends there. From the mirror camera, with black floors so nothing but the quad lights the
// panel, the receive-only panel must match an ordinary one wherever the camera sees it: directly, in the smooth strip
// (a delta), and in the near-mirror strip (GGX alpha 0.0225, its single-scattering lobe). The receive-only panel must
// also be lit there, so a rule that ended every path at it fails the second comparison.
TEST_CASE("a receive-only surface lights nothing, and the camera sees it lit, directly and in mirrors") {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kExtent{.width = 64, .height = 64};
        const auto compare = [&](const char* name, const char* twinName, uint32_t cameraIndex) {
            const scene::Package package = loadCooked(name);
            const scene::Package twin = loadCooked(twinName);
            const renderer::Camera camera = packageCameraAt(package, cameraIndex);
            ReferenceRunner runner(gpu, package, kExtent);
            const Means a = runner.render(camera, {}, 256);
            ReferenceRunner twinRunner(gpu, twin, kExtent);
            const Means b = twinRunner.render(camera, {}, 256);
            CHECK(allFinite(a.direct));
            CHECK(allFinite(a.indirect));
            const std::array comparisons = {
                Comparison{.name = "direct", .reference = &b.direct, .other = &a.direct, .precisionFloor = 1e-3},
                Comparison{.name = "indirect", .reference = &b.indirect, .other = &a.indirect, .precisionFloor = 1e-3},
            };
            INFO(std::string(name), " against ", std::string(twinName));
            CHECK(checkComparisons(comparisons, kExtent, 4) > 0.0);
            double total = 0.0;
            double twinTotal = 0.0;
            for (size_t i = 0; i < a.direct.size(); ++i) {
                total += luminance(a.direct[i]) + luminance(a.indirect[i]);
                twinTotal += luminance(b.direct[i]) + luminance(b.indirect[i]);
            }
            MESSAGE(std::format("{} {:.9g}, {} {:.9g}", name, total, twinName, twinTotal));
            CHECK(std::abs(total - twinTotal) <= 0.01 * twinTotal);
            return total;
        };
        compare("receive_only", "receive_only_black", 1);
        const double seen = compare("receive_only_dark", "receive_only_dark_twin", 0);
        CHECK(seen > 0.0);
    });
}

// The Blender units' calibration (the design notes): tools/blender/calibrate_cycles.py renders a 0.59 m,
// 10 W Cycles area light 2 m above a white floor of albedo 0.8 (1024 samples, direct light only, scene-linear EXR), and
// tools/blender/analyze_calibration.py reads 0.196477 on the floor below the light's center (analytically 0.19694,
// albedo / pi times P / (pi A) times the light's projected solid angle 0.0845751). cycles_calibration is that scene as
// the Backrooms export converts it, the light a light-only quad of radiance P / (pi A), with Blender's scene-linear 1.0
// as the engine's 1.0. Its floor must read the same, within 2%: a wrong conversion is a factor (pi, or 4 for a sphere's
// solid angle), not a percent.
TEST_CASE("the Backrooms export's units match a Cycles render of an area light") {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kExtent{.width = 16, .height = 16};
        constexpr double kCycles = 0.196477;
        const scene::Package package = loadCooked("cycles_calibration");
        ReferenceRunner runner(gpu, package, kExtent);
        const Means means = runner.render(packageCamera(package), {.maxBounces = 1}, 1024);
        REQUIRE(allFinite(means.direct));
        double floor = 0.0;
        for (const float4& value : means.direct) {
            floor += luminance(value);
        }
        floor /= static_cast<double>(means.direct.size());
        INFO(std::format("the floor below the light: {:.6g}, Cycles {:.6g} (ratio {:.4f})", floor, kCycles,
                         floor / kCycles));
        CHECK(std::abs(floor - kCycles) <= 0.02 * kCycles);
    });
}
