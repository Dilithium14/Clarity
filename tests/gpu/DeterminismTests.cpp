// Races inside a dispatch (decision 0179): two threads writing one word without an atomic, or a read racing a write,
// make the same frames come out differently from run to run. Each frame's decisions come from its seed and the pixel,
// and the frame's atomics are integer adds and claims whose results don't depend on order, so two runs of the same
// frames must agree bit for bit. A difference names the image it shows in first.

#include "GpuContext.h"
#include "ReferenceRunner.h"
#include "RestirRunner.h"
#include "core/Reservoir.h"
#include "graph/RenderGraph.h"
#include "renderer/RealtimeFrame.h"
#include "scene/Package.h"

#include <doctest/doctest.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <format>
#include <random>
#include <span>
#include <string>
#include <vector>

using namespace vcpt;
using namespace vcpt::test;

namespace {

constexpr VkExtent2D kDeterminismExtent{.width = 320, .height = 180};
constexpr uint32_t kDeterminismFrames = 8;

LightImages renderOnce(GpuContext& gpu, const scene::Package& package, const renderer::RealtimeSettings& settings,
                       graph::SyncMode sync = graph::SyncMode::Precise) {
    RestirRunner runner(gpu, package, kDeterminismExtent);
    runner.syncMode(sync);
    std::mt19937 random(7);
    LightImages last;
    runner.render(packageCamera(package), settings, kDeterminismFrames, random, last, false);
    return last;
}

// Whether two elements hold the same bits, so -0 against +0 or two NaNs with different payloads count as differences.
template <typename T>
bool sameBits(const T& a, const T& b) {
    using Bytes = std::array<std::byte, sizeof(T)>;
    return std::bit_cast<Bytes>(a) == std::bit_cast<Bytes>(b);
}

// A reservoir's fields one by one: the bytes after its last one, a bool, are padding, which holds whatever was there.
bool sameBits(const Reservoir& a, const Reservoir& b) {
    static_assert(sizeof(Reservoir) == 9 * sizeof(uint32_t), "a new field needs a line here");
    return a.emitter == b.emitter && sameBits(a.barycentrics, b.barycentrics) && sameBits(a.targetPdf, b.targetPdf) &&
           sameBits(a.weightSum, b.weightSum) && sameBits(a.contributionWeight, b.contributionWeight) &&
           a.count == b.count && a.age == b.age && a.valid == b.valid;
}

// How many elements differ in their bits, out of how many.
template <typename T>
std::string differences(const std::vector<T>& a, const std::vector<T>& b) {
    if (a.size() != b.size()) {
        return std::format("sizes {} and {}", a.size(), b.size());
    }
    size_t count = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        count += sameBits(a[i], b[i]) ? 0 : 1;
    }
    return count == 0 ? std::string() : std::format("{} of {} differ", count, a.size());
}

// Two runs' images, bit for bit.
void checkSame(const LightImages& first, const LightImages& second) {
    REQUIRE_FALSE(first.radiance.empty());
    CHECK_MESSAGE(differences(first.candidates, second.candidates).empty(),
                  "ReSTIR DI's candidates: ", differences(first.candidates, second.candidates));
    CHECK_MESSAGE(differences(first.reservoirs, second.reservoirs).empty(),
                  "ReSTIR DI's reservoirs: ", differences(first.reservoirs, second.reservoirs));
    CHECK_MESSAGE(differences(first.direct, second.direct).empty(),
                  "the direct light: ", differences(first.direct, second.direct));
    CHECK_MESSAGE(differences(first.indirectDiffuse, second.indirectDiffuse).empty(),
                  "the indirect diffuse: ", differences(first.indirectDiffuse, second.indirectDiffuse));
    CHECK_MESSAGE(differences(first.indirectSpecular, second.indirectSpecular).empty(),
                  "the indirect specular: ", differences(first.indirectSpecular, second.indirectSpecular));
    CHECK_MESSAGE(differences(first.radiance, second.radiance).empty(),
                  "the frame's radiance: ", differences(first.radiance, second.radiance));
}

void checkDeterministic(const std::string& sceneName, const renderer::RealtimeSettings& settings) {
    runGpuTest([&](GpuContext& gpu) {
        const scene::Package package = loadCooked(sceneName);
        checkSame(renderOnce(gpu, package, settings), renderOnce(gpu, package, settings));
    });
}

} // namespace

TEST_CASE("the real-time frame is deterministic: glass_room's frames twice, bit for bit") {
    checkDeterministic("glass_room", renderer::RealtimeSettings{});
}

TEST_CASE("the real-time frame is deterministic: the performance preset's caustic cells, bit for bit") {
    renderer::RealtimeSettings settings;
    settings.causticMnee = false;
    settings.causticCache = true;
    checkDeterministic("glass_room_light_only", settings);
}

// In precise mode the barriers come from the passes' declarations alone, so a pointer a pass follows without declaring
// its buffer may get none; conservative mode puts a full barrier before every pass. The same seeded frames must come
// out the same in both, bit for bit, at the default settings and with the checkerboard and half-resolution indirect
// light (--check-addresses audits the declarations).
TEST_CASE("precise barriers render what conservative ones do: glass_room's frames, bit for bit") {
    renderer::RealtimeSettings settings;
    SUBCASE("default settings") {}
    SUBCASE("the checkerboard and half-resolution indirect light") {
        settings.checkerboard = renderer::Checkerboard::Always;
        settings.indirectResolution = renderer::IndirectResolution::HalfRotating;
    }
    runGpuTest([&](GpuContext& gpu) {
        const scene::Package package = loadCooked("glass_room");
        checkSame(renderOnce(gpu, package, settings, graph::SyncMode::Precise),
                  renderOnce(gpu, package, settings, graph::SyncMode::Conservative));
    });
}

// The material layers' code runs over a list of the threads that need it, over every thread, or, past
// RealtimeSettings::layerListLimit, whichever passes.LayerLists picks (decision 0250): the frames must be the same.
TEST_CASE("the material layers' lists render what every pixel running their code does, bit for bit") {
    std::string sceneName;
    SUBCASE("brushed metal") {
        sceneName = "brushed_metal";
    }
    SUBCASE("a clear coat") {
        sceneName = "clear_coat";
    }
    CAPTURE(sceneName);
    runGpuTest([&](GpuContext& gpu) {
        const scene::Package package = loadCooked(sceneName);
        const auto withLimit = [&](float limit) {
            renderer::RealtimeSettings settings;
            settings.layerListLimit = limit;
            return renderOnce(gpu, package, settings);
        };
        const LightImages whole = withLimit(0.0F);
        {
            INFO("lists in every frame");
            checkSame(withLimit(1.0F), whole);
        }
        INFO("lists in the first frame, then the whole pipelines, picked on the GPU");
        checkSame(withLimit(1e-6F), whole);
    });
}

// The video memory check (decision 0231) sizes a frame by running the real-time frame's own declarations through a
// sizing graph before the frame: they must name exactly the resources the frame then creates, history valid or not,
// or the estimate drifts and the check frees what the frame keeps.
TEST_CASE("a sizing graph declares exactly the resources the real-time frame then creates") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("glass_room");
        RestirRunner runner(gpu, package, kDeterminismExtent);
        runner.readImages(false);
        runner.sizeFrames(true);
        std::mt19937 random(7);
        LightImages last;
        renderer::RealtimeSettings settings;
        renderer::Camera camera = packageCamera(package);
        const auto frame = [&](bool continueHistory) {
            runner.render(camera, settings, 1, random, last, false, continueHistory);
            return runner.lastProjection();
        };
        const graph::MemoryProjection first = frame(false);
        CHECK(first.added > 0);
        for (uint32_t i = 0; i < 3; ++i) {
            const graph::MemoryProjection steady = frame(true);
            CHECK(steady.added == 0);
            CHECK(steady.kept + steady.freeable >= first.added);
            if (i > 0) {
                CHECK(steady.freeable == 0); // what only the first frame declared is gone by then
            }
        }
        // The checkerboard halving the indirect light while the camera moves changes no resource: its images and ReSTIR
        // GI's reservoirs keep the requested resolution's size.
        settings.checkerboard = renderer::Checkerboard::Moving;
        for (uint32_t i = 0; i < 2; ++i) {
            camera.viewToWorld[0][3] += 0.05F;
            const graph::MemoryProjection moving = frame(true);
            CHECK(moving.added == 0);
            CHECK(moving.freeable == 0);
        }
        CHECK(frame(true).added == 0); // and stopping
        // A requested change: the sizing sees it before the frame makes it.
        settings.indirectResolution = renderer::IndirectResolution::HalfRotating;
        const graph::MemoryProjection changed = frame(true);
        CHECK(changed.added > 0);
        CHECK(changed.freeable > changed.added); // a quarter of the indirect light's pixels
        CHECK(frame(true).added == 0);
    });
}
