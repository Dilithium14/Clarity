// History confidence from ReSTIR DI's temporal gradients (the design notes, stage 1's gates): exactly
// 1 wherever nothing changed, near 0 around a light switched off, and back within the temporal filter's frames.

#include "GpuContext.h"
#include "RestirRunner.h"
#include "scene/Package.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <random>
#include <string>

using namespace vcpt;
using namespace vcpt::test;

namespace {

constexpr VkExtent2D kConfidenceExtent{.width = 320, .height = 180};

renderer::RealtimeSettings confidenceSettings() {
    renderer::RealtimeSettings settings;
    settings.historyConfidence = true;
    return settings;
}

struct ConfidenceSummary {
    float minimum = 1.0F;
    double mean = 0.0;
    double lowShare = 0.0; // of pixels below 1/2 in either signal
    size_t notOne = 0;     // pixels whose either confidence isn't exactly 1
};

ConfidenceSummary summarize(const std::vector<float2>& confidence) {
    ConfidenceSummary summary;
    size_t low = 0;
    for (const float2& c : confidence) {
        const float lower = std::min(c.x, c.y);
        summary.minimum = std::min(summary.minimum, lower);
        summary.mean += lower;
        low += lower < 0.5F ? 1 : 0;
        summary.notOne += (c.x != 1.0F || c.y != 1.0F) ? 1 : 0;
    }
    summary.mean /= static_cast<double>(std::max<size_t>(confidence.size(), 1));
    summary.lowShare = static_cast<double>(low) / static_cast<double>(std::max<size_t>(confidence.size(), 1));
    return summary;
}

void checkStill(const std::string& sceneName) {
    runGpuTest([&](GpuContext& gpu) {
        const scene::Package package = loadCooked(sceneName);
        RestirRunner runner(gpu, package, kConfidenceExtent);
        std::mt19937 random(11);
        LightImages last;
        runner.render(packageCamera(package), confidenceSettings(), 8, random, last);
        REQUIRE(last.confidence.size() == runner.pixels());
        const ConfidenceSummary summary = summarize(last.confidence);
        MESSAGE(sceneName, ": minimum ", summary.minimum, ", mean ", summary.mean, ", ", summary.notOne,
                " pixels not 1");
        CHECK(summary.notOne == 0);
    });
}

} // namespace

TEST_CASE("history confidence is exactly 1 in a still scene: light_groups") {
    checkStill("light_groups");
}

TEST_CASE("history confidence is exactly 1 in a still scene: glass_room") {
    checkStill("glass_room");
}

// A moving camera changes which pixels see which surface, never the light: the gradients compare each sample's light in
// both frames at this frame's surface, so the confidence stays exactly 1 (the checkerboard's moving frames included).
TEST_CASE("history confidence is exactly 1 with the camera moving and the light still") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("light_groups");
        renderer::Camera camera = packageCamera(package);
        RestirRunner runner(gpu, package, kConfidenceExtent);
        std::mt19937 random(17);
        LightImages last;
        runner.render(camera, confidenceSettings(), 4, random, last);
        for (int frame = 0; frame < 8; ++frame) {
            camera.viewToWorld = mulAffine(makeTranslation({0.02F, 0.0F, 0.01F}), camera.viewToWorld);
            runner.render(camera, confidenceSettings(), 1, random, last, true, true);
        }
        const ConfidenceSummary summary = summarize(last.confidence);
        MESSAGE("moving: minimum ", summary.minimum, ", mean ", summary.mean, ", ", summary.notOne, " pixels not 1");
        CHECK(summary.notOne == 0);
    });
}

TEST_CASE("history confidence falls where a light group switches off, and recovers") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("light_groups");
        const renderer::Camera camera = packageCamera(package);
        RestirRunner runner(gpu, package, kConfidenceExtent);
        std::mt19937 random(13);
        LightImages last;
        runner.render(camera, confidenceSettings(), 8, random, last);
        requireOk(runner.scene().setLightGroup("left", float3{0.0F, 0.0F, 0.0F}));
        runner.render(camera, confidenceSettings(), 1, random, last, true, true);
        const ConfidenceSummary off = summarize(last.confidence);
        MESSAGE("the frame it switched off: minimum ", off.minimum, ", mean ", off.mean, ", below 1/2 ", off.lowShare);
        CHECK(off.minimum < 0.05F);
        CHECK(off.lowShare > 0.05);
        runner.render(camera, confidenceSettings(), 8, random, last, true, true);
        const ConfidenceSummary after = summarize(last.confidence);
        MESSAGE("8 frames later: minimum ", after.minimum, ", mean ", after.mean);
        CHECK(after.minimum > 0.99F);
    });
}
