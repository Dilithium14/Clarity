// The frame's passes under GPU-assisted validation (decision 0179): shaders instrumented to check every buffer device
// address access, descriptor index and ray query operand, which core validation can't see. A few frames of the scenes
// whose passes the frame's other tests reach least: the glass scenes, with both caustic options and the reference. Any
// message fails, as in every GPU test.

#include "GpuContext.h"
#include "ReferenceRunner.h"
#include "RestirRunner.h"
#include "renderer/RealtimeFrame.h"
#include "renderer/Reference.h"
#include "scene/Package.h"

#include <doctest/doctest.h>

#include <random>
#include <string>

using namespace vcpt;
using namespace vcpt::test;

namespace {

// Large enough for the rare cases a small image never reaches: the caustic walks' ray queries started past their end
// (VUID-RuntimeSpirv-OpRayQueryInitializeKHR-06350, a glass hit within 2e-5 of the light's point) showed in the app at
// 1440p.
constexpr VkExtent2D kValidationExtent{.width = 2560, .height = 1440};
constexpr uint32_t kValidationFrames = 12;

void renderUnderGpuAssistedValidation(const std::string& sceneName) {
    runGpuTest(
        [&](GpuContext& gpu) {
            const scene::Package package = loadCooked(sceneName);
            const renderer::Camera camera = packageCamera(package);
            {
                RestirRunner runner(gpu, package, kValidationExtent);
                std::mt19937 random(1);
                LightImages last;
                renderer::RealtimeSettings settings; // quality and balanced: manifold samples at the camera's hit
                runner.render(camera, settings, kValidationFrames, random, last);
                settings.causticMnee = false; // the performance preset: the radiance cache's caustic cells
                settings.causticCache = true;
                runner.render(camera, settings, kValidationFrames, random, last);
                CHECK(runner.finiteReports().empty());
            }
            ReferenceRunner reference(gpu, package, kValidationExtent);
            reference.render(camera, {}, kValidationFrames);
            CHECK(reference.finiteReports().empty());
        },
        {.gpuAssistedValidation = true});
}

} // namespace

TEST_CASE("GPU-assisted validation: glass_room's frames, both caustic options, and the reference") {
    renderUnderGpuAssistedValidation("glass_room");
}

TEST_CASE("GPU-assisted validation: glass_room_light_only's frames, both caustic options, and the reference") {
    renderUnderGpuAssistedValidation("glass_room_light_only");
}
