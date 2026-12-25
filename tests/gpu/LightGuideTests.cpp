// Visibility-aware light candidates (the design notes): where a surface sees a light
// only through a gap, ReSTIR DI's light candidates almost never find a visible point on it, and reuse copies the rare
// visible ones over whole regions (the triangle patterns under lit Sponza's roof). These are the figures the design
// sets its targets on.

#include "GhostingSuite.h"
#include "GpuContext.h"
#include "ReferenceRunner.h"
#include "RestirRunner.h"
#include "core/Math.h"
#include "core/Reservoir.h"
#include "renderer/RealtimeFrame.h"
#include "renderer/Reference.h"
#include "renderer/SceneViews.h"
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
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace vcpt;
using vcpt::test::GpuContext;
using vcpt::test::LightImages;
using vcpt::test::loadCooked;
using vcpt::test::ReferenceRunner;
using vcpt::test::requireOk;
using vcpt::test::RestirRunner;
using vcpt::test::runGpuTest;

namespace {

// A view to measure: its packages, a pose as the app's --camera gives it (x, y, z, yaw and pitch in degrees, a 60
// degree field of view, the app's default) or else the first package's camera, the region of the image scored
// (fractions of the image), the reference's sample count, and the moving runs' step per frame.
struct GuideView {
    std::string name;
    std::vector<std::string> packages;
    std::optional<std::array<float, 5>> pose;
    VkExtent2D size{};
    float2 regionMin{0.0F, 0.0F};
    float2 regionMax{1.0F, 1.0F};
    uint32_t referenceSamples = 1024;
    float3 step{0.0F, 0.0F, 0.02F};
};

// The view's camera moved by `offset` in world space.
renderer::Camera viewCamera(const GuideView& view, const scene::Package& first, float3 offset) {
    static constexpr float kRadiansPerDegree = std::numbers::pi_v<float> / 180.0F;
    renderer::Camera camera;
    if (view.pose) {
        const auto& [x, y, z, yaw, pitch] = *view.pose;
        camera = {.viewToWorld = mulAffine(makeTranslation({x, y, z}),
                                           mulAffine(makeRotation({0.0F, 1.0F, 0.0F}, yaw * kRadiansPerDegree),
                                                     makeRotation({1.0F, 0.0F, 0.0F}, pitch * kRadiansPerDegree))),
                  .verticalFov = 60.0F * kRadiansPerDegree};
    } else {
        camera = vcpt::test::packageCamera(first);
    }
    camera.viewToWorld = mulAffine(makeTranslation(offset), camera.viewToWorld);
    return camera;
}

// A sample shared by at least this many of a region's pixels counts as a clump: at 1440p, the size of the visible
// triangles starts there (most of them held 200 to 1500 pixels).
constexpr uint32_t kClump = 200;
// A pixel whose reference shows brighter than this counts as lit (measureAsSeen's threshold).
constexpr double kLitDisplay = 0.02;
// The least gain in the slot scene's visible candidates the guide must bring (decision 0065: measured 9.3 times).
constexpr double kGuideGain = 5.0;
// Runs a side for the guide's comparisons in the slot scene and on the grazing strip (the convergence test below).
constexpr uint32_t kGuideRuns = 128;

// A view's region in pixels: [x0, x1) × [y0, y1).
struct PixelRegion {
    uint32_t x0 = 0;
    uint32_t x1 = 0;
    uint32_t y0 = 0;
    uint32_t y1 = 0;
};

PixelRegion pixelRegion(const GuideView& view) {
    const auto width = static_cast<float>(view.size.width);
    const auto height = static_cast<float>(view.size.height);
    return {.x0 = static_cast<uint32_t>(view.regionMin.x * width),
            .x1 = static_cast<uint32_t>(view.regionMax.x * width),
            .y0 = static_cast<uint32_t>(view.regionMin.y * height),
            .y1 = static_cast<uint32_t>(view.regionMax.y * height)};
}

double luminance(const float4& pixel) {
    return (0.2126 * pixel.x) + (0.7152 * pixel.y) + (0.0722 * pixel.z);
}

// One frame's figures over a view's region.
struct CandidateFigures {
    double surfaces = 0.0;          // pixels with a reflecting surface (candidates drawn)
    double visibleCandidates = 0.0; // of those, the share whose candidates (7a) found a visible light this frame
    double holding = 0.0;           // the share holding a visible sample after reuse
    double clumped = 0.0;           // of the holding ones, the share whose exact sample kClump or more pixels hold
    uint32_t largestClump = 0;
    double displayedRmse = 0.0; // against the reference, exposed and sRGB-encoded, channels averaged
    double blackWhereLit = 0.0; // the share of lit pixels (by the reference) shown black
};

CandidateFigures measure(const LightImages& last, const std::vector<float4>& truth, const GuideView& view,
                         double exposure) {
    const auto display = [&](const float4& pixel) {
        double sum = 0.0;
        for (const float channel : {pixel.x, pixel.y, pixel.z}) {
            const double x = std::clamp(static_cast<double>(channel) * exposure, 0.0, 1.0);
            sum += x <= 0.0031308 ? 12.92 * x : (1.055 * std::pow(x, 1.0 / 2.4)) - 0.055;
        }
        return sum / 3.0;
    };
    // A sample's identity: its emitter and its barycentrics' unorm16 codes.
    const auto key = [](const Reservoir& reservoir) {
        const auto code = [](float value) {
            return static_cast<uint64_t>(std::lround(value * 65535.0F));
        };
        return (uint64_t{reservoir.emitter} << 32U) | (code(reservoir.barycentrics.x) << 16U) |
               code(reservoir.barycentrics.y);
    };
    const PixelRegion region = pixelRegion(view);
    CandidateFigures figures;
    double visible = 0.0;
    double holding = 0.0;
    double squares = 0.0;
    double lit = 0.0;
    double black = 0.0;
    double pixels = 0.0;
    std::unordered_map<uint64_t, uint32_t> holders;
    for (uint32_t y = region.y0; y < region.y1; ++y) {
        for (uint32_t x = region.x0; x < region.x1; ++x) {
            const size_t i = (size_t{y} * view.size.width) + x;
            const double shown = display(last.direct[i]);
            const double expected = display(truth[i]);
            squares += (shown - expected) * (shown - expected);
            pixels += 1.0;
            if (expected > kLitDisplay) {
                lit += 1.0;
                black += shown <= 0.0 ? 1.0 : 0.0;
            }
            if (last.candidates[i].count == 0) {
                continue;
            }
            figures.surfaces += 1.0;
            visible += last.candidates[i].valid ? 1.0 : 0.0;
            if (last.reservoirs[i].valid) {
                holding += 1.0;
                ++holders[key(last.reservoirs[i])];
            }
        }
    }
    double clumped = 0.0;
    for (const auto& [sample, count] : holders) {
        clumped += count >= kClump ? count : 0.0;
        figures.largestClump = std::max(figures.largestClump, count);
    }
    figures.visibleCandidates = figures.surfaces > 0.0 ? visible / figures.surfaces : 0.0;
    figures.holding = figures.surfaces > 0.0 ? holding / figures.surfaces : 0.0;
    figures.clumped = holding > 0.0 ? clumped / holding : 0.0;
    figures.displayedRmse = std::sqrt(squares / pixels);
    figures.blackWhereLit = lit > 0.0 ? black / lit : 0.0;
    return figures;
}

std::string describe(const CandidateFigures& figures) {
    return std::format("visible candidates {:.3f}%, holding {:.1f}%, clumped {:.1f}% (largest {}), displayed RMSE "
                       "{:.4f}, black where lit {:.1f}%",
                       100.0 * figures.visibleCandidates, 100.0 * figures.holding, 100.0 * figures.clumped,
                       figures.largestClump, figures.displayedRmse, 100.0 * figures.blackWhereLit);
}

// The light guide's table, as passes.LightGuideResolve leaves it (step 3): what it lists, and its order.
struct GuideTable {
    uint32_t keys = 0;        // fingerprints in use
    uint32_t entries = 0;     // listed emitters
    uint32_t folded = 0;      // of those, with a history (the rest were listed during the frame read back)
    uint32_t occluded = 0;    // folded entries with fewer visible than observed rays
    uint32_t unequal = 0;     // folded entries whose visible and observed counts differ by more than rounding
    uint32_t holes = 0;       // empty entries before a listed one in some key's list
    uint32_t emptyKeys = 0;   // keys listing nothing after their frame's fold
    uint32_t badEmitters = 0; // entries naming no emitter of the scene
};

GuideTable readGuideTable(const LightImages& last, uint32_t emitterCount) {
    GuideTable table;
    REQUIRE(last.guideFingerprints.size() == VCPT_GUIDE_CAPACITY);
    for (uint32_t key = 0; key < VCPT_GUIDE_CAPACITY; ++key) {
        if (last.guideFingerprints[key] == 0) {
            continue;
        }
        ++table.keys;
        bool empty = false;
        uint32_t listed = 0;
        uint32_t foldedHere = 0;
        for (uint32_t k = 0; k < VCPT_GUIDE_ENTRIES; ++k) {
            const size_t i = (size_t{key} * VCPT_GUIDE_ENTRIES) + k;
            const uint32_t entry = last.guideEmitters[i];
            if (entry == 0) {
                empty = true;
                continue;
            }
            ++listed;
            table.holes += empty ? 1U : 0U;
            table.badEmitters += entry - 1 >= emitterCount ? 1U : 0U;
            const float2 history = last.guideHistory[i];
            if (history.y > 0.0F) {
                ++foldedHere;
                table.occluded += history.x < history.y - 1e-3F ? 1U : 0U;
                table.unequal += std::abs(history.x - history.y) > 1e-4F * history.y ? 1U : 0U;
            }
        }
        table.entries += listed;
        table.folded += foldedHere;
        // A key the frame's observations created or refilled may list only unfolded entries; one listing nothing at
        // all should have been released by the compaction.
        table.emptyKeys += listed == 0 ? 1U : 0U;
    }
    return table;
}

// What the guide's keys learned, on average: entries listed, their estimated visibility, and the estimate for the
// emitters a key leaves unlisted (core.LightGuide's (visible + 1) / (observed + 2)).
std::string describeLearned(const LightImages& last) {
    double keys = 0.0;
    double listed = 0.0;
    double visibility = 0.0;
    double unlisted = 0.0;
    double unlistedObserved = 0.0;
    for (uint32_t key = 0; key < VCPT_GUIDE_CAPACITY; ++key) {
        if (last.guideFingerprints[key] == 0) {
            continue;
        }
        keys += 1.0;
        for (uint32_t k = 0; k < VCPT_GUIDE_ENTRIES; ++k) {
            const size_t i = (size_t{key} * VCPT_GUIDE_ENTRIES) + k;
            if (last.guideEmitters[i] != 0) {
                listed += 1.0;
                visibility += (last.guideHistory[i].x + 1.0) / (last.guideHistory[i].y + 2.0);
            }
        }
        const float2 history = last.guideUnlistedHistory[key];
        unlisted += (history.x + 1.0) / (history.y + 2.0);
        unlistedObserved += history.y;
    }
    return std::format("{} keys, {:.1f} entries each, listed visibility {:.3f}, unlisted visibility {:.3f} from {:.1f} "
                       "observations",
                       keys, listed / std::max(keys, 1.0), visibility / std::max(listed, 1.0),
                       unlisted / std::max(keys, 1.0), unlistedObserved / std::max(keys, 1.0));
}

std::string describe(const GuideTable& table) {
    return std::format(
        "{} keys, {} entries ({} folded, {} with occlusion), {} unequal, {} holes, {} empty keys, {} bad "
        "emitters",
        table.keys, table.entries, table.folded, table.occluded, table.unequal, table.holes, table.emptyKeys,
        table.badEmitters);
}
} // namespace

// The light guide learns from the shadow rays 7a and 7d trace (step 3), without changing the image. On the grazing
// strip in pieces nothing ever occludes the light, so every entry's visible count equals its observed one exactly
// (occlusion is counted only from occluded rays, and the resolve's cap and decay keep the two in proportion); in the
// slot scene most rays are occluded, and the guide records it. Either way the table stays well formed: every entry
// names an emitter, each key's entries are compacted to the front, and a key left empty gives its slot back. And with
// its share of the slots at 0 and its target off it learns without sampling: the direct light is the same, bit for
// bit, with it on or off.
TEST_CASE("the light guide learns from 7a's and 7d's shadow rays without changing the image") {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kSize{.width = 160, .height = 90};
        constexpr uint32_t kFrames = 48; // long enough for unobserved entries to decay out and keys to empty
        for (const auto& [name, pieceSize, occluded] :
             {std::tuple{"grazing_emitter", 0.1F, false}, std::tuple{"light_through_slot", 0.5F, true}}) {
            const std::string sceneName = name;
            CAPTURE(sceneName);
            const scene::Package package = loadCooked(name);
            const renderer::Camera camera = vcpt::test::packageCamera(package);
            RestirRunner runner(gpu, package, kSize, {.name = name, .emitterPieceSize = pieceSize});
            const auto emitterCount = static_cast<uint32_t>(runner.scene().stats().emitters);
            const auto render = [&](bool guide) {
                runner.readGuide(guide);
                std::mt19937 random(3);
                LightImages last;
                runner.render(camera,
                              {.lightGuide = guide,
                               .lightGuideShare = 0.0F,
                               .lightGuideTarget = false,
                               .indirectBounces = 0,
                               .denoise = false},
                              kFrames, random, last);
                return last;
            };
            const LightImages without = render(false);
            const LightImages with = render(true);
            CHECK(with.direct == without.direct);
            const GuideTable table = readGuideTable(with, emitterCount);
            MESSAGE(std::format("{} ({} emitters): {}", sceneName, emitterCount, describe(table)));
            CHECK(table.keys > 0);
            CHECK(table.folded > 0);
            CHECK(table.holes == 0);
            CHECK(table.emptyKeys == 0);
            CHECK(table.badEmitters == 0);
            if (occluded) {
                CHECK(table.occluded > 0);
            } else {
                CHECK(table.unequal == 0);
            }
        }
    });
}

// Light candidates drawn from the light guide (step 4): each cell fills half its slots from the emitters it learned to
// see, every slot storing the mixture's probability, the BSDF candidate's MIS weight asking for the same mixture, and
// 7a resampling by p̂ times the guide's visibility estimate (W finalized against the same). Every density exact, so the
// direct light still converges to the reference, which keeps its emitters whole: in the slot scene, where the guide's
// distribution and the light BVH's differ most; on the grazing strip, whose pieces are all visible, so the guide fills
// its lists within a few frames even at this resolution; in many_lights, where 174 emitters, most behind walls, fill
// the lists; and through temporal and spatial reuse. The guide learns within each run (its table starts empty with the
// run's history). The slot and strip runs take 128 runs a side: the reference finds the slot's light rarely, and
// errors in the guide's densities show as a few percent. Deliberate breakages: the BSDF candidate's MIS weight with the
// BVH's probability alone fails the strip (image -7.1%, 6.9 standard errors) and the strip with one light candidate
// and 90% of the slots from the guide (-21.3%, 20.7); the slot scene's light is too far for the BSDF candidate's weight
// to matter (under 1%).
TEST_CASE("ReSTIR's candidates drawn from the light guide converge to the reference's direct light") {
    runGpuTest([](GpuContext& gpu) {
        const renderer::RealtimeSettings candidates{.lightGuide = true, .temporalReuse = false, .spatialReuse = false};
        renderer::RealtimeSettings lightOnly = candidates;
        lightOnly.bsdfCandidate = false;
        renderer::RealtimeSettings mostlyGuided = candidates;
        mostlyGuided.lightCandidates = 1;
        mostlyGuided.lightGuideShare = 0.9F;
        const renderer::RealtimeSettings reuse{.lightGuide = true};
        renderer::RealtimeSettings unjittered = candidates;
        unjittered.lightGridJitter = 0.0F;
        const std::vector<vcpt::test::Configuration> configurations = {
            {.scene = "light_through_slot",
             .name = "light_through_slot in 0.5 m pieces, guided candidates",
             .settings = candidates,
             .emitterPieceSize = 0.5F},
            {.scene = "light_through_slot",
             .name = "light_through_slot in 0.5 m pieces, guided light candidates only",
             .settings = lightOnly,
             .emitterPieceSize = 0.5F},
            {.scene = "light_through_slot",
             .name = "light_through_slot in 0.5 m pieces, guided, temporal and spatial",
             .settings = reuse,
             .emitterPieceSize = 0.5F},
            {.scene = "grazing_emitter",
             .name = "grazing_emitter in pieces, guided candidates",
             .settings = candidates,
             .emitterPieceSize = 0.1F},
            {.scene = "grazing_emitter",
             .name = "grazing_emitter in pieces, guided light candidates only",
             .settings = lightOnly,
             .emitterPieceSize = 0.1F},
            {.scene = "grazing_emitter",
             .name = "grazing_emitter in pieces, one light candidate, 90% of the slots guided",
             .settings = mostlyGuided,
             .emitterPieceSize = 0.1F},
            {.scene = "many_lights", .name = "many_lights, guided candidates", .settings = candidates},
            // Unjittered cells, where the light BVH finds nothing for more slots: such a slot must stay empty. Taking
            // the guide's share for the emitter an empty choice leaves at 0 measured +5.1% (79 standard errors).
            {.scene = "moving_lights",
             .name = "moving_lights (posed at 0.7 s), guided candidates, unjittered cells",
             .settings = unjittered,
             .prepare = vcpt::test::poseMovingLights()},
            {.scene = "many_lights", .name = "many_lights, guided, temporal and spatial", .settings = reuse},
        };
        for (const vcpt::test::Configuration& configuration : configurations) {
            vcpt::test::compareWithReference(gpu, configuration, true,
                                             configuration.scene == "light_through_slot" ||
                                                     configuration.scene == "grazing_emitter"
                                                 ? kGuideRuns
                                                 : vcpt::test::kRuns);
        }
    });
}

// The guide draws where the light is (step 4): in the slot scene, seen from its camera, most of the panel's pieces are
// hidden from every surface, so the light BVH's candidates rarely find a visible one; once the cells have learned which
// pieces they see, half the slots draw those. Candidates alone (no reuse, so the rate is the candidates' own), 30
// frames, with the guide sampling against the guide off.
TEST_CASE("the light guide's candidates find the light through the slot") {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kSize{.width = 160, .height = 90};
        constexpr uint32_t kFrames = 30;
        const scene::Package package = loadCooked("light_through_slot");
        const renderer::Camera camera = vcpt::test::packageCamera(package);
        RestirRunner runner(gpu, package, kSize, {.name = "light_through_slot", .emitterPieceSize = 0.5F});
        std::string learned;
        const auto visibleShare = [&](bool guide) {
            std::mt19937 random(5);
            LightImages last;
            runner.readGuide(guide);
            runner.render(camera, {.lightGuide = guide, .indirectBounces = 0, .denoise = false}, kFrames, random, last);
            double surfaces = 0.0;
            double visible = 0.0;
            for (const Reservoir& candidate : last.candidates) {
                surfaces += candidate.count > 0 ? 1.0 : 0.0;
                visible += candidate.count > 0 && candidate.valid ? 1.0 : 0.0;
            }
            REQUIRE(surfaces > 0.0);
            if (guide) {
                learned = describeLearned(last);
            }
            return visible / surfaces;
        };
        const double without = visibleShare(false);
        const double with = visibleShare(true);
        MESSAGE(std::format("pixels whose candidates found a visible light at frame {}: {:.2f}% without the guide, "
                            "{:.2f}% with it",
                            kFrames, 100.0 * without, 100.0 * with));
        MESSAGE(learned);
        CHECK(with > kGuideGain * without);
    });
}

namespace {

// The views the measurements score: the slot scene, the recorded view under lit Sponza's roof (2026-10-20, scored over
// the wall where the triangles appear), and lit Sponza's well-lit arcade.
std::array<GuideView, 3> measuredViews() {
    return {
        GuideView{.name = "light_through_slot",
                  .packages = {"light_through_slot"},
                  .size = {.width = 640, .height = 360},
                  .referenceSamples = 4096},
        GuideView{.name = "Sponza under the roof",
                  .packages = {"sponza", "sponza_lights"},
                  .pose = std::array{-8.12F, 7.86F, 0.16F, -210.2F, -50.4F},
                  .size = {.width = 2560, .height = 1440},
                  .regionMin = {1700.0F / 2560.0F, 0.0F},
                  .regionMax = {1.0F, 480.0F / 1440.0F},
                  // Slower: 2 cm a frame takes the camera 0.6 m in 30 frames, off the wall and into the roof.
                  .step = {0.0F, 0.0F, 0.005F}},
        GuideView{.name = "Sponza's arcade",
                  .packages = {"sponza", "sponza_lights"},
                  .pose = std::array{-10.0F, 1.6F, -3.75F, -90.0F, 5.0F},
                  .size = {.width = 2560, .height = 1440}},
    };
}

// A configuration a measurement runs on every view: the real-time settings and the scene's emitter piece size.
struct MeasuredConfiguration {
    const char* name = "";
    renderer::RealtimeSettings settings;
    float emitterPieceSize = 0.0F;
};

// Per view and configuration, frames 5, 15, 30 and 60 of a still camera (how the clumps fade) and frame 30 moving (the
// view's step a frame), against the reference's direct light at the measured pose, and with the guide on what its
// table learned by then. Exposure is metered from the reference: the region's mean luminance shown at 0.18, as a
// camera's meter would. The reference keeps its emitters whole, since pieces don't change the light. VCPT_GUIDE_VIEW
// limits the views to those whose names contain one of its comma-separated parts.
void measureCandidates(GpuContext& gpu, std::span<const MeasuredConfiguration> configurations) {
    constexpr std::array<uint32_t, 4> kStillFrames = {5, 15, 30, 60};
    constexpr uint32_t kMovingFrames = 30;
    const std::optional<std::string> only = vcpt::test::ghosting::environmentVariable("VCPT_GUIDE_VIEW");
    for (const GuideView& view : measuredViews()) {
        if (only && std::ranges::none_of(std::views::split(*only, ','), [&](const auto& part) {
                return view.name.contains(std::string_view(part));
            })) {
            continue;
        }
        const scene::Package first = loadCooked(view.packages.front());
        const auto load = [&](auto& runner, float emitterPieceSize) {
            for (size_t p = 1; p < view.packages.size(); ++p) {
                requireOk(runner.scene().addPackage(loadCooked(view.packages[p]),
                                                    {.name = view.packages[p], .emitterPieceSize = emitterPieceSize}));
            }
        };
        // The references: still, and where the moving camera stands at its measured frame.
        ReferenceRunner reference(gpu, first, view.size);
        load(reference, 0.0F);
        const std::vector<float4> still =
            reference.render(viewCamera(view, first, {}), {}, view.referenceSamples).direct;
        const std::vector<float4> moved =
            reference
                .render(viewCamera(view, first, view.step * static_cast<float>(kMovingFrames - 1)), {},
                        view.referenceSamples)
                .direct;
        double sum = 0.0;
        double count = 0.0;
        const PixelRegion region = pixelRegion(view);
        for (uint32_t y = region.y0; y < region.y1; ++y) {
            for (uint32_t x = region.x0; x < region.x1; ++x) {
                sum += luminance(still[(size_t{y} * view.size.width) + x]);
                count += 1.0;
            }
        }
        REQUIRE(sum > 0.0);
        const double exposure = 0.18 * count / sum;
        MESSAGE(std::format("{}: exposure {:.4g} (metered on the reference, {} samples)", view.name, exposure,
                            view.referenceSamples));

        for (const MeasuredConfiguration& configuration : configurations) {
            RestirRunner runner(gpu, first, view.size,
                                {.name = view.packages.front(), .emitterPieceSize = configuration.emitterPieceSize});
            load(runner, configuration.emitterPieceSize);
            MESSAGE(std::format("{}, {}: {} emitters, light BVH depth {}", view.name, configuration.name,
                                runner.scene().stats().emitters, runner.scene().stats().lightDepth));
            for (const bool moving : {false, true}) {
                std::mt19937 random(1);
                LightImages last;
                const uint32_t frames = moving ? kMovingFrames : kStillFrames.back();
                for (uint32_t frame = 1; frame <= frames; ++frame) {
                    const bool measured = moving ? frame == kMovingFrames : std::ranges::contains(kStillFrames, frame);
                    runner.readImages(measured);
                    runner.readGuide(measured && configuration.settings.lightGuide);
                    const float3 offset = moving ? view.step * static_cast<float>(frame - 1) : float3{};
                    runner.render(viewCamera(view, first, offset), configuration.settings, 1, random, last, true,
                                  frame > 1);
                    if (measured) {
                        MESSAGE(std::format("{}, {}, {} frame {}: {}", view.name, configuration.name,
                                            moving ? "moving," : "still,", frame,
                                            describe(measure(last, moving ? moved : still, view, exposure))));
                        if (configuration.settings.lightGuide) {
                            MESSAGE(std::format("  the guide: {}", describeLearned(last)));
                        }
                    }
                }
            }
        }
    }
}
} // namespace

// A measurement, not a check (run it by name, in release; it needs the cooked Sponza): the design's baselines (step 1),
// direct light only (the indirect path and the denoiser off), with reuse in parts and the defaults with emitter pieces
// of 0.25 to 2 m (step 2: pieces alone, before any learning).
TEST_CASE("Visibility-aware candidates' baselines (measurement)" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        // Without the guide (on by default since step 5): the baselines it is measured against.
        const renderer::RealtimeSettings defaults{
            .restirMutations = 0, .lightGuide = false, .indirectBounces = 0, .denoise = false};
        renderer::RealtimeSettings temporalOnly = defaults;
        temporalOnly.spatialReuse = false;
        renderer::RealtimeSettings spatialOnly = defaults;
        spatialOnly.temporalReuse = false;
        renderer::RealtimeSettings candidatesOnly = temporalOnly;
        candidatesOnly.temporalReuse = false;
        const std::array configurations = {
            MeasuredConfiguration{.name = "defaults", .settings = defaults},
            MeasuredConfiguration{.name = "temporal reuse only", .settings = temporalOnly},
            MeasuredConfiguration{.name = "spatial reuse only", .settings = spatialOnly},
            MeasuredConfiguration{.name = "candidates only", .settings = candidatesOnly},
            MeasuredConfiguration{.name = "defaults, pieces of 2 m", .settings = defaults, .emitterPieceSize = 2.0F},
            MeasuredConfiguration{.name = "defaults, pieces of 1 m", .settings = defaults, .emitterPieceSize = 1.0F},
            MeasuredConfiguration{.name = "defaults, pieces of 0.5 m", .settings = defaults, .emitterPieceSize = 0.5F},
            MeasuredConfiguration{
                .name = "defaults, pieces of 0.25 m", .settings = defaults, .emitterPieceSize = 0.25F},
        };
        measureCandidates(gpu, configurations);
    });
}

// A measurement, not a check (run it by name, in release; it needs the cooked Sponza): the light guide's candidates
// (step 4) on the baselines' views, with the app's 1 m pieces (decision 0065): without the guide, with it (half the
// slots from the guide and 7a's target weighed by its visibility), with only its slots, and with only its target.
TEST_CASE("the light guide's candidates (measurement)" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        const renderer::RealtimeSettings pieces{
            .restirMutations = 0, .lightGuide = false, .indirectBounces = 0, .denoise = false};
        renderer::RealtimeSettings guide = pieces;
        guide.lightGuide = true;
        renderer::RealtimeSettings slotsOnly = guide;
        slotsOnly.lightGuideTarget = false;
        renderer::RealtimeSettings targetOnly = guide;
        targetOnly.lightGuideShare = 0.0F;
        const std::array configurations = {
            MeasuredConfiguration{.name = "pieces of 1 m", .settings = pieces, .emitterPieceSize = 1.0F},
            MeasuredConfiguration{.name = "the guide", .settings = guide, .emitterPieceSize = 1.0F},
            MeasuredConfiguration{.name = "the guide's slots only", .settings = slotsOnly, .emitterPieceSize = 1.0F},
            MeasuredConfiguration{.name = "the guide's target only", .settings = targetOnly, .emitterPieceSize = 1.0F},
        };
        measureCandidates(gpu, configurations);
    });
}

// A measurement, not a check (run it by name, in release, VCPT_GUIDE_VIEW to pick views): step 5's sweep of the
// guide's parameters. The piece size (pieces finer than about 0.24 m on lit Sponza's skylight hit the 64 divisions a
// triangle holds), the guide's share of the slots, and the light grid's jitter and cell size, which set how far apart
// the surfaces whose observations a key pools can be.
TEST_CASE("the light guide's sweep (measurement)" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        const renderer::RealtimeSettings plain{
            .restirMutations = 0, .lightGuide = false, .indirectBounces = 0, .denoise = false};
        renderer::RealtimeSettings guide = plain;
        guide.lightGuide = true;
        renderer::RealtimeSettings mostlyGuided = guide;
        mostlyGuided.lightGuideShare = 0.9F;
        renderer::RealtimeSettings narrowJitter = guide;
        narrowJitter.lightGridJitter = 1.0F;
        renderer::RealtimeSettings fineCells = guide;
        fineCells.lightGridCellSize = 0.125F;
        const std::array configurations = {
            MeasuredConfiguration{.name = "no guide, pieces of 0.25 m", .settings = plain, .emitterPieceSize = 0.25F},
            MeasuredConfiguration{.name = "guide, pieces of 1 m", .settings = guide, .emitterPieceSize = 1.0F},
            MeasuredConfiguration{.name = "guide, pieces of 0.5 m", .settings = guide, .emitterPieceSize = 0.5F},
            MeasuredConfiguration{.name = "guide, pieces of 0.25 m", .settings = guide, .emitterPieceSize = 0.25F},
            MeasuredConfiguration{
                .name = "guide, pieces of 0.25 m, 90% guided", .settings = mostlyGuided, .emitterPieceSize = 0.25F},
            MeasuredConfiguration{
                .name = "guide, pieces of 0.25 m, jitter 1 cell", .settings = narrowJitter, .emitterPieceSize = 0.25F},
            MeasuredConfiguration{
                .name = "guide, pieces of 0.25 m, 0.125 m cells", .settings = fineCells, .emitterPieceSize = 0.25F},
        };
        measureCandidates(gpu, configurations);
    });
}

// A measurement, not a check (run it by name, in release, VCPT_GUIDE_VIEW to pick views): MCMC mutations of the final
// sample (the design notes) on the defaults (the guide on, 1 m pieces): 1, 2 and 4 mutations,
// and 2 with wider steps. What they exist to lower is the clump share, pixels holding one exact sample.
TEST_CASE("ReSTIR's mutations (measurement)" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        const renderer::RealtimeSettings defaults{.restirMutations = 0, .indirectBounces = 0, .denoise = false};
        const auto mutated = [&](uint32_t count, float angleMax) {
            renderer::RealtimeSettings settings = defaults;
            settings.restirMutations = count;
            settings.restirMutationAngleMax = angleMax;
            return settings;
        };
        const std::array configurations = {
            MeasuredConfiguration{.name = "no mutations", .settings = defaults, .emitterPieceSize = 1.0F},
            MeasuredConfiguration{.name = "1 mutation", .settings = mutated(1, 0.05F), .emitterPieceSize = 1.0F},
            MeasuredConfiguration{.name = "2 mutations", .settings = mutated(2, 0.05F), .emitterPieceSize = 1.0F},
            MeasuredConfiguration{.name = "4 mutations", .settings = mutated(4, 0.05F), .emitterPieceSize = 1.0F},
            MeasuredConfiguration{
                .name = "2 mutations up to 0.2 radians", .settings = mutated(2, 0.2F), .emitterPieceSize = 1.0F},
        };
        measureCandidates(gpu, configurations);
    });
}

// A measurement, not a check (run it by name, in release; it needs the cooked Sponza): the indirect light under lit
// Sponza's roof, where bright spots remain after the direct light's triangles are gone (decision 0067). Per variant,
// at frame 30 still and moving, raw (no denoiser): the share of the region's pixels whose indirect light is more than
// 10 times the reference's there (spots), the image mean against the reference's indirect layer, and the displayed
// error at the exposure metered on the reference's whole light.
TEST_CASE("the indirect light under the roof (measurement)" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        const GuideView view = measuredViews()[1];
        constexpr uint32_t kFrames = 30;
        const scene::Package first = loadCooked(view.packages.front());
        ReferenceRunner reference(gpu, first, view.size);
        requireOk(reference.scene().addPackage(loadCooked(view.packages[1]), {.name = view.packages[1]}));
        const auto truthAt = [&](float3 offset) {
            return reference.render(viewCamera(view, first, offset), {}, view.referenceSamples);
        };
        const test::Means still = truthAt({});
        const test::Means moved = truthAt(view.step * static_cast<float>(kFrames - 1));
        const PixelRegion region = pixelRegion(view);
        double sum = 0.0;
        double count = 0.0;
        for (uint32_t y = region.y0; y < region.y1; ++y) {
            for (uint32_t x = region.x0; x < region.x1; ++x) {
                const size_t i = (size_t{y} * view.size.width) + x;
                sum += luminance(still.direct[i]) + luminance(still.indirect[i]);
                count += 1.0;
            }
        }
        const double exposure = 0.18 * count / sum;
        const auto score = [&](const std::vector<float4>& ours, const std::vector<float4>& truth) {
            double spots = 0.0;
            double oursSum = 0.0;
            double truthSum = 0.0;
            double squares = 0.0;
            double pixels = 0.0;
            const auto shown = [&](double value) {
                const double x = std::clamp(value * exposure, 0.0, 1.0);
                return x <= 0.0031308 ? 12.92 * x : (1.055 * std::pow(x, 1.0 / 2.4)) - 0.055;
            };
            for (uint32_t y = region.y0; y < region.y1; ++y) {
                for (uint32_t x = region.x0; x < region.x1; ++x) {
                    const size_t i = (size_t{y} * view.size.width) + x;
                    const double a = luminance(ours[i]);
                    const double b = luminance(truth[i]);
                    spots += a > 10.0 * b && a * exposure > 0.01 ? 1.0 : 0.0;
                    oursSum += a;
                    truthSum += b;
                    squares += (shown(a) - shown(b)) * (shown(a) - shown(b));
                    pixels += 1.0;
                }
            }
            return std::format("spots {:.2f}%, image mean {:+.1f}%, displayed RMSE {:.4f}", 100.0 * spots / pixels,
                               100.0 * (oursSum / truthSum - 1.0), std::sqrt(squares / pixels));
        };
        struct Variant {
            const char* name = "";
            renderer::RealtimeSettings settings;
        };
        const renderer::RealtimeSettings base{.restirGi = false, .denoise = false}; // the indirect path's own light
        renderer::RealtimeSettings noCache = base;
        noCache.radianceCache = false;
        renderer::RealtimeSettings noTermination = base;
        noTermination.cacheTermination = false;
        renderer::RealtimeSettings oneBounce = base;
        oneBounce.indirectBounces = 1;
        renderer::RealtimeSettings oneBounceNoCache = oneBounce;
        oneBounceNoCache.radianceCache = false;
        const std::array variants = {
            Variant{.name = "defaults", .settings = base},
            Variant{.name = "no radiance cache", .settings = noCache},
            Variant{.name = "no cache termination", .settings = noTermination},
            Variant{.name = "one bounce", .settings = oneBounce},
            Variant{.name = "one bounce, no radiance cache", .settings = oneBounceNoCache},
        };
        MESSAGE(std::format("exposure {:.4g}", exposure));
        // With VCPT_DUMP_DIR set: the region's indirect luminance as raw float32 (width, height, then rows), ours per
        // variant and frame and the reference's, to look at.
        const std::optional<std::string> dumpDir = vcpt::test::ghosting::environmentVariable("VCPT_DUMP_DIR");
        const auto dump = [&](const std::string& name, const std::vector<float4>& image) {
            if (!dumpDir) {
                return;
            }
            std::ofstream file(std::filesystem::path(*dumpDir) / (name + ".f32"), std::ios::binary);
            const std::array<uint32_t, 2> size = {region.x1 - region.x0, region.y1 - region.y0};
            file.write(reinterpret_cast<const char*>(size.data()), sizeof(size)); // NOLINT(*-reinterpret-cast)
            for (uint32_t y = region.y0; y < region.y1; ++y) {
                for (uint32_t x = region.x0; x < region.x1; ++x) {
                    const auto value = static_cast<float>(luminance(image[(size_t{y} * view.size.width) + x]));
                    file.write(reinterpret_cast<const char*>(&value), sizeof(value)); // NOLINT(*-reinterpret-cast)
                }
            }
        };
        dump("reference-still", still.indirect);
        for (const Variant& variant : variants) {
            RestirRunner runner(gpu, first, view.size, {.name = view.packages.front(), .emitterPieceSize = 1.0F});
            requireOk(runner.scene().addPackage(loadCooked(view.packages[1]),
                                                {.name = view.packages[1], .emitterPieceSize = 1.0F}));
            for (const bool moving : {false, true}) {
                std::mt19937 random(1);
                LightImages last;
                for (uint32_t frame = 1; frame <= kFrames; ++frame) {
                    runner.readImages(frame == kFrames);
                    const float3 offset = moving ? view.step * static_cast<float>(frame - 1) : float3{};
                    runner.render(viewCamera(view, first, offset), variant.settings, 1, random, last, true, frame > 1);
                }
                MESSAGE(std::format("{}, {}: {}", variant.name, moving ? "moving" : "still",
                                    score(last.indirectMean, moving ? moved.indirect : still.indirect)));
                if (!moving) {
                    dump(std::string(variant.name) + "-still", last.indirectMean);
                }
            }
        }
    });
}

// A measurement, not a check (run it by name, in release; it needs the cooked Sponza): the roof's triangles split by
// component at the recorded camera. Frame 60 of a still camera and of one moving 5 mm a frame, at the app's exposure
// there (EV100 -4.2), per variant: the lit output's mean against the reference's whole light, and the raw indirect
// light's against the reference's indirect layer, in linear radiance, over the recess where the triangles show (x 1000
// to 1600, y 120 to 640 at 1440p) and over the wall the measurements above score.
TEST_CASE("the roof's triangles by component (measurement)" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        const GuideView view = measuredViews()[1];
        constexpr uint32_t kFrames = 60;
        constexpr uint32_t kReferenceSamples = 4096;
        const scene::Package first = loadCooked(view.packages.front());
        ReferenceRunner reference(gpu, first, view.size);
        requireOk(reference.scene().addPackage(loadCooked(view.packages[1]), {.name = view.packages[1]}));
        const std::array<test::Means, 2> truth = {
            reference.render(viewCamera(view, first, {}), {}, kReferenceSamples),
            reference.render(viewCamera(view, first, view.step * static_cast<float>(kFrames - 1)), {},
                             kReferenceSamples)};
        const std::array regions = {std::pair{"recess", PixelRegion{.x0 = 1000, .x1 = 1600, .y0 = 120, .y1 = 640}},
                                    std::pair{"wall", pixelRegion(view)}};
        const auto regionSum = [&](const PixelRegion& region, auto&& value) {
            double sum = 0.0;
            for (uint32_t y = region.y0; y < region.y1; ++y) {
                for (uint32_t x = region.x0; x < region.x1; ++x) {
                    sum += value((size_t{y} * view.size.width) + x);
                }
            }
            return sum;
        };
        for (size_t m = 0; m < 2; ++m) {
            for (const auto& [name, region] : regions) {
                const test::Means& t = truth[m];
                MESSAGE(std::format("reference, {}, {}: emission {:.4g}, direct {:.4g}, indirect {:.4g} (sums)",
                                    m == 0 ? "still" : "moving", name,
                                    regionSum(region, [&](size_t i) { return luminance(t.emission[i]); }),
                                    regionSum(region, [&](size_t i) { return luminance(t.direct[i]); }),
                                    regionSum(region, [&](size_t i) { return luminance(t.indirect[i]); })));
            }
        }
        struct Variant {
            const char* name = "";
            renderer::RealtimeSettings settings;
        };
        renderer::RealtimeSettings base;
        base.ev100 = -4.2F;
        base.restirGi = false; // the variants named "GI off"
        const auto with = [&](auto&& change) {
            renderer::RealtimeSettings settings = base;
            settings.restirGi = true;
            change(settings);
            return settings;
        };
        const auto none = [](renderer::RealtimeSettings&) {
        };
        const std::array variants = {
            Variant{.name = "GI off", .settings = base},
            Variant{.name = "GI off, no clamp", .settings = with([](renderer::RealtimeSettings& s) {
                                                    s.restirGi = false;
                                                    s.fireflyClamp = false;
                                                })},
            Variant{.name = "GI off, raw", .settings = with([](renderer::RealtimeSettings& s) {
                                               s.restirGi = false;
                                               s.denoise = false;
                                           })},
            Variant{.name = "GI off, raw, no cache", .settings = with([](renderer::RealtimeSettings& s) {
                                                         s.restirGi = false;
                                                         s.denoise = false;
                                                         s.radianceCache = false;
                                                     })},
            Variant{.name = "GI", .settings = with(none)},
            Variant{.name = "GI, no clamp",
                    .settings = with([](renderer::RealtimeSettings& s) { s.fireflyClamp = false; })},
            Variant{.name = "GI, raw", .settings = with([](renderer::RealtimeSettings& s) { s.denoise = false; })},
            Variant{.name = "GI, raw, no cache", .settings = with([](renderer::RealtimeSettings& s) {
                                                     s.denoise = false;
                                                     s.radianceCache = false;
                                                 })},
            Variant{.name = "GI, raw, temporal only", .settings = with([](renderer::RealtimeSettings& s) {
                                                          s.denoise = false;
                                                          s.restirGiSpatialNeighbors = 0;
                                                      })},
            Variant{.name = "GI, raw, spatial only", .settings = with([](renderer::RealtimeSettings& s) {
                                                         s.denoise = false;
                                                         s.restirGiTemporalReuse = false;
                                                     })},
        };
        for (const Variant& variant : variants) {
            RestirRunner runner(gpu, first, view.size, {.name = view.packages.front(), .emitterPieceSize = 1.0F});
            requireOk(runner.scene().addPackage(loadCooked(view.packages[1]),
                                                {.name = view.packages[1], .emitterPieceSize = 1.0F}));
            for (size_t m = 0; m < 2; ++m) {
                std::mt19937 random(1);
                LightImages last;
                for (uint32_t frame = 1; frame <= kFrames; ++frame) {
                    runner.readImages(frame == kFrames);
                    const float3 offset = view.step * static_cast<float>(m == 0 ? 0 : frame - 1);
                    runner.render(viewCamera(view, first, offset), variant.settings, 1, random, last, true, frame > 1);
                }
                const test::Means& t = truth[m];
                std::string line = std::format("{}, {}:", variant.name, m == 0 ? "still" : "moving");
                for (const auto& [name, region] : regions) {
                    const double lit = regionSum(region, [&](size_t i) { return luminance(last.radiance[i]); });
                    const double litTruth = regionSum(region, [&](size_t i) {
                        return luminance(t.emission[i]) + luminance(t.direct[i]) + luminance(t.indirect[i]);
                    });
                    const double indirect =
                        regionSum(region, [&](size_t i) { return luminance(last.indirectMean[i]); });
                    const double indirectTruth = regionSum(region, [&](size_t i) { return luminance(t.indirect[i]); });
                    line += std::format(" {} lit {:+.1f}%, raw indirect {:+.1f}%;", name,
                                        100.0 * (lit / litTruth - 1.0), 100.0 * (indirect / indirectTruth - 1.0));
                }
                MESSAGE(line);
            }
        }
    });
}

// A measurement, not a check (run it by name, in release; it needs the cooked Sponza): why the indirect light under
// the roof read low with the radiance cache (the measurement above: the raw indirect light 30 to 69% below the
// reference with it, 5 to 30% without): its per-sample clamp, off by default since decision 0072. The raw indirect
// light (no denoiser, ReSTIR GI off) at the recorded camera and EV100 -4.2 against the reference's indirect layer, per
// cache switch, over the recess and the wall: still, the mean of frames 31 to 60; moving 5 mm a frame, frame 60's mean
// over three seeds.
TEST_CASE("the radiance cache under the roof (measurement)" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        const GuideView view = measuredViews()[1];
        constexpr uint32_t kFrames = 60;
        constexpr uint32_t kSeeds = 3;
        constexpr uint32_t kReferenceSamples = 4096;
        const scene::Package first = loadCooked(view.packages.front());
        ReferenceRunner reference(gpu, first, view.size);
        requireOk(reference.scene().addPackage(loadCooked(view.packages[1]), {.name = view.packages[1]}));
        const std::array<std::vector<float4>, 2> truth = {
            reference.render(viewCamera(view, first, {}), {}, kReferenceSamples).indirect,
            reference
                .render(viewCamera(view, first, view.step * static_cast<float>(kFrames - 1)), {}, kReferenceSamples)
                .indirect};
        const std::array regions = {std::pair{"recess", PixelRegion{.x0 = 1000, .x1 = 1600, .y0 = 120, .y1 = 640}},
                                    std::pair{"wall", pixelRegion(view)}};
        const auto regionSum = [&](const PixelRegion& region, const std::vector<float4>& image) {
            double sum = 0.0;
            for (uint32_t y = region.y0; y < region.y1; ++y) {
                for (uint32_t x = region.x0; x < region.x1; ++x) {
                    sum += luminance(image[(size_t{y} * view.size.width) + x]);
                }
            }
            return sum;
        };
        struct Variant {
            const char* name = "";
            renderer::RealtimeSettings settings;
        };
        const auto with = [&](auto&& change) {
            renderer::RealtimeSettings settings;
            settings.ev100 = -4.2F;
            settings.restirGi = false;
            settings.denoise = false;
            change(settings);
            return settings;
        };
        const std::array variants = {
            Variant{.name = "defaults", .settings = with([](renderer::RealtimeSettings&) {})},
            Variant{.name = "no cache",
                    .settings = with([](renderer::RealtimeSettings& s) { s.radianceCache = false; })},
            Variant{.name = "the cache clamp (off by default)",
                    .settings = with([](renderer::RealtimeSettings& s) { s.cacheClamp = true; })},
            Variant{.name = "no training boost",
                    .settings = with([](renderer::RealtimeSettings& s) { s.cacheTrainingBoost = false; })},
            Variant{.name = "glossy vertices not free",
                    .settings = with([](renderer::RealtimeSettings& s) { s.cacheGlossyVerticesFree = false; })},
            Variant{.name = "one bounce",
                    .settings = with([](renderer::RealtimeSettings& s) { s.indirectBounces = 1; })},
        };
        for (const Variant& variant : variants) {
            std::array<std::array<double, 2>, 2> sums{}; // [motion][region]
            for (uint32_t seed = 0; seed < kSeeds; ++seed) {
                RestirRunner runner(gpu, first, view.size, {.name = view.packages.front(), .emitterPieceSize = 1.0F});
                requireOk(runner.scene().addPackage(loadCooked(view.packages[1]),
                                                    {.name = view.packages[1], .emitterPieceSize = 1.0F}));
                renderer::RealtimeSettings settings = variant.settings;
                settings.seed = 1 + seed;
                std::mt19937 random(1 + seed);
                LightImages last;
                if (seed == 0) {
                    runner.readImages(false);
                    runner.render(viewCamera(view, first, {}), settings, kFrames / 2, random, last);
                    runner.readImages(true);
                    runner.render(viewCamera(view, first, {}), settings, kFrames / 2, random, last, true, true);
                    for (size_t r = 0; r < regions.size(); ++r) {
                        sums[0][r] = regionSum(regions[r].second, last.indirectMean);
                    }
                }
                for (uint32_t frame = 1; frame <= kFrames; ++frame) {
                    runner.readImages(frame == kFrames);
                    runner.render(viewCamera(view, first, view.step * static_cast<float>(frame - 1)), settings, 1,
                                  random, last, true, frame > 1);
                }
                for (size_t r = 0; r < regions.size(); ++r) {
                    sums[1][r] += regionSum(regions[r].second, last.indirectMean) / kSeeds;
                }
            }
            std::string line = std::format("{}:", variant.name);
            for (size_t m = 0; m < 2; ++m) {
                for (size_t r = 0; r < regions.size(); ++r) {
                    line += std::format(" {} {} {:+.1f}%;", m == 0 ? "still" : "moving", regions[r].first,
                                        100.0 * (sums[m][r] / regionSum(regions[r].second, truth[m]) - 1.0));
                }
            }
            MESSAGE(line);
        }
    });
}

// A measurement, not a check (run it by name, in release; it needs the cooked Sponza): ReSTIR GI's triangles under the
// roof (one bright GI sample held by every pixel that sees its point). At the recorded camera and EV100 -4.2, frame 60
// still and moving 5 mm a frame, per GI history cap, boiling filter strength and GI mutations, over the recess and the
// wall: the share of pixels holding a valid GI sample whose exact point kClump or more of the region's pixels hold
// (clumped), the largest such clump, and how many of the clumped and of all samples ended in the cache at x_s (what
// option A of the design notes can mutate); the raw indirect light's mean against the reference's
// indirect layer; and the denoised frame's displayed RMSE against the reference's whole light (exposed, clamped,
// sRGB-encoded).
TEST_CASE("ReSTIR GI's triangles (measurement)" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        const GuideView view = measuredViews()[1];
        constexpr uint32_t kFrames = 60;
        constexpr uint32_t kReferenceSamples = 4096;
        constexpr float kEv100 = -4.2F;
        const double exposure = renderer::exposureFromEv100(kEv100);
        const scene::Package first = loadCooked(view.packages.front());
        ReferenceRunner reference(gpu, first, view.size);
        requireOk(reference.scene().addPackage(loadCooked(view.packages[1]), {.name = view.packages[1]}));
        const std::array<test::Means, 2> truth = {
            reference.render(viewCamera(view, first, {}), {}, kReferenceSamples),
            reference.render(viewCamera(view, first, view.step * static_cast<float>(kFrames - 1)), {},
                             kReferenceSamples)};
        const std::array regions = {std::pair{"recess", PixelRegion{.x0 = 1000, .x1 = 1600, .y0 = 120, .y1 = 640}},
                                    std::pair{"wall", pixelRegion(view)}};
        const auto display = [&](double value) {
            const double x = std::clamp(value * exposure, 0.0, 1.0);
            return x <= 0.0031308 ? 12.92 * x : (1.055 * std::pow(x, 1.0 / 2.4)) - 0.055;
        };
        const auto score = [&](const LightImages& last, const test::Means& t, const PixelRegion& region) {
            std::unordered_map<uint64_t, std::pair<uint32_t, bool>> holders; // holders and the sample's cache end
            double holding = 0.0;
            double cacheEnded = 0.0;
            double indirect = 0.0;
            double indirectTruth = 0.0;
            double squares = 0.0;
            double pixels = 0.0;
            for (uint32_t y = region.y0; y < region.y1; ++y) {
                for (uint32_t x = region.x0; x < region.x1; ++x) {
                    const size_t i = (size_t{y} * view.size.width) + x;
                    indirect += luminance(last.indirectMean[i]);
                    indirectTruth += luminance(t.indirect[i]);
                    for (int c = 0; c < 3; ++c) {
                        const double shown = display(last.radiance[i][c]);
                        const double expected = display(t.emission[i][c] + t.direct[i][c] + t.indirect[i][c]);
                        squares += (shown - expected) * (shown - expected) / 3.0;
                    }
                    pixels += 1.0;
                    const uint4 point = last.giReservoirs[2 * i];
                    const uint4 light = last.giReservoirs[(2 * i) + 1];
                    if ((light.y & 0x10000U) != 0) { // passes.RestirCommon's kGiValid
                        holding += 1.0;
                        // x_s's position bits, folded: a collision between distinct points is negligible here.
                        const bool cacheEnd = (light.y & 0x40000U) != 0; // kGiCacheEnd
                        cacheEnded += cacheEnd ? 1.0 : 0.0;
                        auto& [count, ended] =
                            holders[(uint64_t{point.x} << 32U) ^ (uint64_t{point.y} << 16U) ^ point.z];
                        ++count;
                        ended = cacheEnd;
                    }
                }
            }
            double clumped = 0.0;
            double clumpedCacheEnded = 0.0;
            uint32_t largest = 0;
            for (const auto& [sample, holder] : holders) {
                const auto [count, ended] = holder;
                clumped += count >= kClump ? count : 0.0;
                clumpedCacheEnded += count >= kClump && ended ? count : 0.0;
                largest = std::max(largest, count);
            }
            return std::format(
                " clumped {:.1f}% (largest {}; ended in the cache at x_s: {:.0f}% of the clumped, {:.0f}% "
                "of all), raw indirect {:+.1f}%, displayed RMSE {:.4f};",
                holding > 0.0 ? 100.0 * clumped / holding : 0.0, largest,
                clumped > 0.0 ? 100.0 * clumpedCacheEnded / clumped : 0.0,
                holding > 0.0 ? 100.0 * cacheEnded / holding : 0.0, 100.0 * (indirect / indirectTruth - 1.0),
                std::sqrt(squares / pixels));
        };
        struct Variant {
            std::string name;
            renderer::RealtimeSettings settings;
        };
        const auto gi = [&](uint32_t history, float boiling, uint32_t mutations = 0, uint32_t motionHistory = 0) {
            renderer::RealtimeSettings settings;
            settings.ev100 = kEv100;
            settings.restirGi = true;
            settings.restirGiHistoryLimit = history;
            settings.restirGiBoilingFilter = boiling;
            settings.restirGiMutations = mutations;
            settings.restirGiMotionHistoryLimit = motionHistory; // decision 0227
            return Variant{.name = std::format("GI history {}, boiling filter {}, mutations {}, motion cap {}", history,
                                               boiling, mutations, motionHistory),
                           .settings = settings};
        };
        // The defaults' history (10) with decision 0227's motion cap at 2 beside it.
        const std::array variants = {gi(10, 0.0F), gi(10, 0.0F, 0, 2), gi(10, 0.0F, 1), gi(10, 0.0F, 2), gi(20, 0.0F),
                                     gi(5, 0.0F),  gi(2, 0.0F),        gi(20, 0.2F),    gi(20, 1.0F)};
        for (const Variant& variant : variants) {
            RestirRunner runner(gpu, first, view.size, {.name = view.packages.front(), .emitterPieceSize = 1.0F});
            requireOk(runner.scene().addPackage(loadCooked(view.packages[1]),
                                                {.name = view.packages[1], .emitterPieceSize = 1.0F}));
            runner.readGi(true);
            for (size_t m = 0; m < 2; ++m) {
                std::mt19937 random(1);
                LightImages last;
                for (uint32_t frame = 1; frame <= kFrames; ++frame) {
                    runner.readImages(frame == kFrames);
                    const float3 offset = view.step * static_cast<float>(m == 0 ? 0 : frame - 1);
                    runner.render(viewCamera(view, first, offset), variant.settings, 1, random, last, true, frame > 1);
                }
                std::string line = std::format("{}, {}:", variant.name, m == 0 ? "still" : "moving");
                for (const auto& [name, region] : regions) {
                    line += std::format(" {}{}", name, score(last, truth[m], region));
                }
                MESSAGE(line);
            }
        }
    });
}

// A measurement, not a check (run it by name, in release; it needs the cooked Sponza): where the denoiser loses light
// under the roof (2026-10-22: with the cache's clamp off the raw indirect light there matches the reference, the
// denoised frame reads up to a quarter low). ReSTIR GI on, the recorded camera, EV100 -4.2, still: the mean of frames
// 31 to 60 of the lit output against the reference's whole light, per denoiser stage switched off, over the recess and
// the wall.
TEST_CASE("the denoiser under the roof (measurement)" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        const GuideView view = measuredViews()[1];
        constexpr uint32_t kFrames = 60;
        constexpr uint32_t kReferenceSamples = 4096;
        const scene::Package first = loadCooked(view.packages.front());
        ReferenceRunner reference(gpu, first, view.size);
        requireOk(reference.scene().addPackage(loadCooked(view.packages[1]), {.name = view.packages[1]}));
        const test::Means truth = reference.render(viewCamera(view, first, {}), {}, kReferenceSamples);
        const std::array regions = {std::pair{"recess", PixelRegion{.x0 = 1000, .x1 = 1600, .y0 = 120, .y1 = 640}},
                                    std::pair{"wall", pixelRegion(view)}};
        struct Variant {
            const char* name = "";
            renderer::RealtimeSettings settings;
        };
        const auto with = [&](auto&& change) {
            renderer::RealtimeSettings settings;
            settings.ev100 = -4.2F;
            settings.restirGi = true;
            change(settings);
            return settings;
        };
        const std::array variants = {
            Variant{.name = "raw", .settings = with([](renderer::RealtimeSettings& s) { s.denoise = false; })},
            Variant{.name = "denoised", .settings = with([](renderer::RealtimeSettings&) {})},
            Variant{.name = "no firefly clamp",
                    .settings = with([](renderer::RealtimeSettings& s) { s.fireflyClamp = false; })},
            Variant{.name = "no firefly clamp, no spatial filter", .settings = with([](renderer::RealtimeSettings& s) {
                                                                       s.fireflyClamp = false;
                                                                       s.spatialFilterIterations = 0;
                                                                   })},
            Variant{.name = "no firefly clamp, no luminance edge stop",
                    .settings = with([](renderer::RealtimeSettings& s) {
                        s.fireflyClamp = false;
                        s.spatialFilterLuminanceSigma = 1e6F;
                    })},
            Variant{.name = "no firefly clamp, no temporal accumulation",
                    .settings = with([](renderer::RealtimeSettings& s) {
                        s.fireflyClamp = false;
                        s.temporalAccumulation = false;
                    })},
            Variant{.name = "the symmetric luminance stop",
                    .settings = with([](renderer::RealtimeSettings& s) { s.spatialFilterSymmetricStop = true; })},
            Variant{.name = "the symmetric luminance stop, the firefly clamp at 256",
                    .settings = with([](renderer::RealtimeSettings& s) {
                        s.spatialFilterSymmetricStop = true;
                        s.fireflyLimit = 256.0F;
                    })},
            Variant{.name = "the symmetric luminance stop, no firefly clamp",
                    .settings = with([](renderer::RealtimeSettings& s) {
                        s.spatialFilterSymmetricStop = true;
                        s.fireflyClamp = false;
                    })},
            Variant{.name = "the adaptive firefly clamp at 4",
                    .settings = with([](renderer::RealtimeSettings& s) { s.adaptiveFireflyScale = 4.0F; })},
            Variant{.name = "the adaptive firefly clamp at 8",
                    .settings = with([](renderer::RealtimeSettings& s) { s.adaptiveFireflyScale = 8.0F; })},
            Variant{.name = "the adaptive firefly clamp at 16",
                    .settings = with([](renderer::RealtimeSettings& s) { s.adaptiveFireflyScale = 16.0F; })},
            Variant{.name = "no firefly clamp, no spatial filter, no temporal accumulation",
                    .settings = with([](renderer::RealtimeSettings& s) {
                        s.fireflyClamp = false;
                        s.spatialFilterIterations = 0;
                        s.temporalAccumulation = false;
                    })},
        };
        for (const Variant& variant : variants) {
            RestirRunner runner(gpu, first, view.size, {.name = view.packages.front(), .emitterPieceSize = 1.0F});
            requireOk(runner.scene().addPackage(loadCooked(view.packages[1]),
                                                {.name = view.packages[1], .emitterPieceSize = 1.0F}));
            std::mt19937 random(1);
            LightImages last;
            runner.readImages(false);
            runner.render(viewCamera(view, first, {}), variant.settings, kFrames / 2, random, last);
            runner.readImages(true);
            runner.render(viewCamera(view, first, {}), variant.settings, kFrames / 2, random, last, true, true);
            std::string line = std::format("{}:", variant.name);
            for (const auto& [name, region] : regions) {
                double lit = 0.0;
                double expected = 0.0;
                for (uint32_t y = region.y0; y < region.y1; ++y) {
                    for (uint32_t x = region.x0; x < region.x1; ++x) {
                        const size_t i = (size_t{y} * view.size.width) + x;
                        lit += luminance(last.litMean[i]);
                        expected +=
                            luminance(truth.emission[i]) + luminance(truth.direct[i]) + luminance(truth.indirect[i]);
                    }
                }
                line += std::format(" {} {:+.1f}%;", name, 100.0 * (lit / expected - 1.0));
            }
            MESSAGE(line);
        }
    });
}

// A measurement, not a check (run it by name): how long ReSTIR DI's and GI's samples live in lit Sponza (light reuse
// lasted past 3 seconds in many places). Per view and camera speed (sideways, one call a frame), after kFrames frames:
// the share of pixels whose sample has lived through temporal reuse at least 30 frames (RTXDI's ReSTIR GI drops
// reservoirs older than that), at least 70 (3 seconds at 42 ms frames) and 120, and the oldest. Spatial reuse carries a
// neighbor's age with its sample.
TEST_CASE("the age of ReSTIR's samples (measurement)" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        constexpr uint32_t kFrames = 150;
        const auto describe = [](const char* name, const std::vector<uint32_t>& ages) {
            if (ages.empty()) {
                return std::format(" {}: none;", name);
            }
            const auto share = [&](uint32_t threshold) {
                return 100.0 *
                       static_cast<double>(std::ranges::count_if(ages, [&](uint32_t a) { return a >= threshold; })) /
                       static_cast<double>(ages.size());
            };
            return std::format(" {}: {:.1f}% at 30+, {:.1f}% at 70+, {:.1f}% at 120+, oldest {};", name, share(30),
                               share(70), share(120), std::ranges::max(ages));
        };
        for (const GuideView& view : {measuredViews()[1], measuredViews()[2]}) {
            for (const float speed : {0.0F, 0.02F, 0.1F}) {
                const scene::Package first = loadCooked(view.packages.front());
                RestirRunner runner(gpu, first, view.size, {.name = view.packages.front(), .emitterPieceSize = 1.0F});
                requireOk(runner.scene().addPackage(loadCooked(view.packages[1]),
                                                    {.name = view.packages[1], .emitterPieceSize = 1.0F}));
                runner.readGi(true);
                renderer::RealtimeSettings settings;
                settings.ev100 = -4.2F;
                std::mt19937 random(1);
                LightImages last;
                // Sideways: the camera's right in world space (yaw about +y).
                const renderer::Camera start = viewCamera(view, first, {});
                const float3 right = normalize(float3{start.viewToWorld[0][0], 0.0F, start.viewToWorld[2][0]});
                for (uint32_t i = 0; i < kFrames; ++i) {
                    runner.readImages(i + 1 == kFrames);
                    runner.render(viewCamera(view, first, right * (speed * static_cast<float>(i))), settings, 1, random,
                                  last, false, i > 0);
                }
                std::vector<uint32_t> di;
                for (const Reservoir& reservoir : last.reservoirs) {
                    if (reservoir.valid) {
                        di.push_back(reservoir.age);
                    }
                }
                std::vector<uint32_t> gi;
                for (size_t i = 0; i + 1 < last.giReservoirs.size(); i += 2) {
                    const uint4 light = last.giReservoirs[i + 1];
                    if ((light.y & 0x10000U) != 0) {
                        gi.push_back(light.w >> 16);
                    }
                }
                MESSAGE(std::format("{}, {} cm a frame, frame {}:{}{}", view.name, speed * 100.0F, kFrames,
                                    describe("DI", di), describe("GI", gi)));
            }
        }
    });
}

// A measurement, not a check (run it by name, in release): how long bright patches last in a still view (random bright
// patches took multiple seconds to go away at about 20 frames a second, under lit Sponza's roof,
// `--camera 2.32,8.66,-2.44,-417.3,5.6` and `0.69,8.72,-2.33,-415.8,5.6`). A patch is measured against its own place's
// long-run mean, not the reference (which differs steadily under the roof, by a bias the variants change). Per pose and
// variant, after 30 warm-up frames, 240 still frames each read back. The image is cut into 8 x 8 blocks of displayed
// luminance (the app's auto-exposure there, clamped to 1). A block is in an excursion while it is over 1.5 times its
// 240-frame mean and over 0.02 above it. Printed: the share of block-frames in an excursion, and of those, the share
// inside excursions lasting at least 10, 20, 40 and 80 frames (0.5 to 4 s at 20 frames a second); and the image mean
// against the reference's, for the variants' bias.
TEST_CASE("how long bright patches last under the roof (measurement)" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kSize{.width = 2560, .height = 1440};
        constexpr uint32_t kWarmup = 30;
        constexpr uint32_t kFrames = 240;
        constexpr uint32_t kBlock = 8;
        constexpr std::array kDurations = {10U, 20U, 40U, 80U};
        constexpr uint32_t kBlocksX = kSize.width / kBlock;
        constexpr uint32_t kBlocksY = kSize.height / kBlock;
        constexpr size_t kBlockCount = size_t{kBlocksX} * kBlocksY;
        struct Pose {
            const char* name = "";
            GuideView view;
            float ev100 = 0.0F;
        };
        const std::array poses = {Pose{.name = "first pose",
                                       .view = {.packages = {"sponza", "sponza_lights"},
                                                .pose = std::array{2.32F, 8.66F, -2.44F, -417.3F, 5.6F},
                                                .size = kSize},
                                       .ev100 = 1.02F},
                                  Pose{.name = "second pose",
                                       .view = {.packages = {"sponza", "sponza_lights"},
                                                .pose = std::array{0.69F, 8.72F, -2.33F, -415.8F, 5.6F},
                                                .size = kSize},
                                       .ev100 = 1.73F}};
        const auto baseline = [](auto change) {
            renderer::RealtimeSettings settings;
            settings.jitter = true;
            settings.resolve = true;
            change(settings);
            return settings;
        };
        const std::array variants = {
            std::pair{baseline([](renderer::RealtimeSettings&) {}), "the baseline settings"},
            std::pair{baseline([](renderer::RealtimeSettings& s) { s.stillAccumulation = false; }),
                      "no still-scene accumulation"},
            std::pair{baseline([](renderer::RealtimeSettings& s) {
                          s.stillAccumulation = false;
                          s.diffuseHistory = 16;
                          s.specularHistoryMax = 16;
                      }),
                      "no still-scene accumulation, denoiser caps 16"},
            std::pair{baseline([](renderer::RealtimeSettings& s) { s.temporalAccumulation = false; }),
                      "no denoiser accumulation"},
            std::pair{baseline([](renderer::RealtimeSettings& s) { s.temporalReuse = false; }),
                      "no ReSTIR DI temporal"},
            std::pair{baseline([](renderer::RealtimeSettings& s) { s.restirGiTemporalReuse = false; }),
                      "no ReSTIR GI temporal"},
            std::pair{baseline([](renderer::RealtimeSettings& s) { s.resolve = false; }), "no resolve"}};
        for (const Pose& pose : poses) {
            const scene::Package first = loadCooked(pose.view.packages.front());
            const renderer::Camera camera = viewCamera(pose.view, first, {});
            double truthSum = 0.0;
            {
                ReferenceRunner reference(gpu, first, kSize);
                requireOk(
                    reference.scene().addPackage(loadCooked(pose.view.packages[1]), {.name = pose.view.packages[1]}));
                const test::Means means = reference.render(camera, {}, 1024);
                for (size_t i = 0; i < means.direct.size(); ++i) {
                    truthSum +=
                        luminance(means.emission[i]) + luminance(means.direct[i]) + luminance(means.indirect[i]);
                }
            }
            const double exposure = renderer::exposureFromEv100(pose.ev100);
            for (const auto& [settings, name] : variants) {
                RestirRunner runner(gpu, first, kSize, {.name = pose.view.packages.front(), .emitterPieceSize = 1.0F});
                runner.appJitter(true);
                requireOk(runner.scene().addPackage(loadCooked(pose.view.packages[1]),
                                                    {.name = pose.view.packages[1], .emitterPieceSize = 1.0F}));
                renderer::RealtimeSettings frameSettings = settings;
                frameSettings.ev100 = pose.ev100;
                std::mt19937 random(1);
                LightImages last;
                runner.readImages(false);
                runner.render(camera, frameSettings, kWarmup, random, last);
                runner.readImages(true);
                // Each block's displayed luminance, frame by frame.
                std::vector<float> blocks(size_t{kFrames} * kBlockCount, 0.0F);
                double litSum = 0.0;
                for (uint32_t frame = 0; frame < kFrames; ++frame) {
                    runner.render(camera, frameSettings, 1, random, last, true, true);
                    float* row = &blocks[size_t{frame} * kBlockCount];
                    for (uint32_t y = 0; y < kBlocksY * kBlock; ++y) {
                        for (uint32_t x = 0; x < kBlocksX * kBlock; ++x) {
                            const double value = luminance(last.radiance[(size_t{y} * kSize.width) + x]);
                            litSum += value;
                            row[((y / kBlock) * kBlocksX) + (x / kBlock)] +=
                                static_cast<float>(std::clamp(value * exposure, 0.0, 1.0) / (kBlock * kBlock));
                        }
                    }
                }
                size_t excursionFrames = 0;
                std::array<size_t, kDurations.size()> longFrames{};
                for (size_t b = 0; b < kBlockCount; ++b) {
                    double mean = 0.0;
                    for (uint32_t frame = 0; frame < kFrames; ++frame) {
                        mean += blocks[(size_t{frame} * kBlockCount) + b];
                    }
                    mean /= kFrames;
                    uint32_t run = 0;
                    const auto endRun = [&] {
                        excursionFrames += run;
                        for (size_t d = 0; d < kDurations.size(); ++d) {
                            longFrames[d] += run >= kDurations[d] ? run : 0;
                        }
                        run = 0;
                    };
                    for (uint32_t frame = 0; frame < kFrames; ++frame) {
                        const double value = blocks[(size_t{frame} * kBlockCount) + b];
                        if (value > 1.5 * mean && value > mean + 0.02) {
                            ++run;
                        } else {
                            endRun();
                        }
                    }
                    endRun();
                }
                std::string line = std::format(
                    "{}, {}: image mean {:+.1f}% against the reference; {:.3f}% of block-frames in a bright excursion; "
                    "of those, in excursions lasting",
                    pose.name, name, 100.0 * ((litSum / kFrames) / truthSum - 1.0),
                    100.0 * static_cast<double>(excursionFrames) /
                        (double{kFrames} * static_cast<double>(kBlockCount)));
                for (size_t d = 0; d < kDurations.size(); ++d) {
                    const double share = excursionFrames > 0 ? 100.0 * static_cast<double>(longFrames[d]) /
                                                                   static_cast<double>(excursionFrames)
                                                             : 0.0;
                    line += std::format(" {}+ frames {:.1f}%,", kDurations[d], share);
                }
                MESSAGE(line);
            }
        }
    });
}
