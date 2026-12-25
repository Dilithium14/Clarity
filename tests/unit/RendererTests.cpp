// The renderer's host-side formulas: exposure, the view-projection motion vectors project with, when history is
// valid, and the index remap that carries it across package changes.

#include "core/Handle.h"
#include "core/Math.h"
#include "renderer/CameraPath.h"
#include "renderer/RealtimeFrame.h"
#include "renderer/Renderer.h"
#include "renderer/SceneViews.h"
#include "scene/GpuScene.h"

#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <numbers>
#include <optional>
#include <string>
#include <vector>

using namespace vcpt;
using vcpt::renderer::exposureFromEv100;
using vcpt::renderer::kNeutralEv100;

// Decision 0095: what the app records is what the ghosting suite and --replay-path read back, and the summary names
// the marked frame, its time and camera, and the speed.
TEST_CASE("a recorded camera path round-trips through its file, and its summary names the marked frames") {
    renderer::CameraPath path{.packages = {"sponza", "sponza_lights"}, .arguments = "--realtime --scene sponza"};
    for (uint32_t i = 0; i < 4; ++i) {
        renderer::CameraPathFrame frame{.seconds = 0.05F, .ev100 = 4.0F + (0.1F * static_cast<float>(i))};
        frame.camera.viewToWorld = makeTranslation({1.0F, 2.0F, 3.0F + (0.25F * static_cast<float>(i))});
        frame.camera.verticalFov = 1.0471976F;
        frame.marked = i == 2;
        if (i > 0) { // the first frame at the rest pose, as every path before animations were recorded
            frame.animation = {.clip = 1, .seconds = 7.0F + (0.05F * static_cast<float>(i)), .speed = 1.5F};
        }
        path.frames.push_back(frame);
    }
    const std::filesystem::path file = std::filesystem::temp_directory_path() / "vcpt_camera_path_test.txt";
    REQUIRE(renderer::writeCameraPath(file, path).has_value());
    const auto read = renderer::readCameraPath(file);
    REQUIRE(read.has_value());
    CHECK(read->packages == path.packages);
    CHECK(read->arguments == path.arguments);
    REQUIRE(read->frames.size() == path.frames.size());
    for (size_t i = 0; i < path.frames.size(); ++i) {
        CHECK(read->frames[i].marked == path.frames[i].marked);
        CHECK(read->frames[i].ev100 == path.frames[i].ev100);
        const std::optional<renderer::CameraPathAnimation>& wrote = path.frames[i].animation;
        const std::optional<renderer::CameraPathAnimation>& animation = read->frames[i].animation;
        CHECK(animation.has_value() == (i > 0));
        if (animation && wrote) {
            CHECK(animation->clip == 1);
            CHECK(animation->seconds == wrote->seconds);
            CHECK(animation->speed == 1.5F);
        }
        CHECK(read->frames[i].camera.viewToWorld[2][3] == path.frames[i].camera.viewToWorld[2][3]);
    }
    const std::string summary = renderer::describeCameraPath(*read, file);
    CHECK(summary.find("4 frames over 0.20 s (20.0 fps on average)") != std::string::npos);
    CHECK(summary.find("marked frame 2 at 0.10 s: --camera \"1.00,2.00,3.50,0.0,0.0\", EV100 4.20, clip 1 at 7.10 s, "
                       "1.50x speed") != std::string::npos);
    CHECK(summary.find("5.00 m/s while moving") != std::string::npos);
    // The replay names the recorded scene's packages, not the launch's (Sponza launched, then the Backrooms loaded from
    // the UI).
    CHECK(summary.find("replay: --scene sponza --scene sponza_lights --replay-path") != std::string::npos);
    std::filesystem::remove(file);
    CHECK_FALSE(renderer::readCameraPath(file).has_value());
}

// The render height scales the window's aspect, within the largest image side every desktop GPU supports: a tall
// render height in a wide window took the width past it.
TEST_CASE("the render extent keeps the window's aspect within the largest image side") {
    using renderer::kMaxRenderDimension;
    using renderer::renderExtent;
    const VkExtent2D same = renderExtent({.width = 2560, .height = 1440}, 0);
    CHECK(same.width == 2560);
    CHECK(same.height == 1440);
    const VkExtent2D half = renderExtent({.width = 2560, .height = 1440}, 720);
    CHECK(half.width == 1280);
    CHECK(half.height == 720);
    const VkExtent2D wide = renderExtent({.width = 7680, .height = 1080}, 4320);
    CHECK(wide.width == kMaxRenderDimension);
    CHECK(wide.height == kMaxRenderDimension * 1080 / 7680);
    const VkExtent2D tall = renderExtent({.width = 1000, .height = 1000}, 20000);
    CHECK(tall.width == kMaxRenderDimension);
    CHECK(tall.height == kMaxRenderDimension);
}

// A subframe presents nothing but must render at the displayed frame's size, or every subframe recreates the images and
// loses the history. At each of the video memory check's render heights in a 1366 x 768 window; scaled from the already
// rounded 1281 x 720 instead, 540 gave 961 wide against the presented 960.
TEST_CASE("a windowed subframe renders at the displayed frame's size, whatever the render height steps down to") {
    const VkExtent2D window{.width = 1366, .height = 768};
    for (const uint32_t height : {0U, 1080U, 900U, 720U, 540U}) {
        CAPTURE(height);
        renderer::FrameSettings settings;
        settings.renderHeight = height;
        const VkExtent2D presented = renderer::frameExtent(settings, window);
        settings.windowExtent = window;
        const VkExtent2D subframe = renderer::frameExtent(settings, {});
        CHECK(subframe.width == presented.width);
        CHECK(subframe.height == presented.height);
    }
    const VkExtent2D headless = renderer::frameExtent({.headlessExtent = {.width = 640, .height = 360}}, {});
    CHECK(headless.width == 640);
    CHECK(headless.height == 360);
}

// The checkerboard while moving follows the displayed frame: a subframe has the camera of the one before it, and counts
// as moving with it (decision 0226). Compared by the cameras alone, the indirect resolution alternated between
// subframes and ReSTIR GI's history started over at each.
TEST_CASE("every subframe of a moving frame takes the moving checkerboard") {
    const renderer::RealtimeSettings settings{.checkerboard = renderer::Checkerboard::Moving};
    renderer::SceneFrame frame;
    frame.framesSinceCameraMoved = 0; // a subframe of a moving frame: the same camera as the last
    CHECK(renderer::RealtimeFrame::checkerboardThisFrame(settings, frame));
    frame.framesSinceCameraMoved = 1;
    CHECK_FALSE(renderer::RealtimeFrame::checkerboardThisFrame(settings, frame));
    frame.framesSinceCameraMoved = renderer::kCameraNeverMoved;
    CHECK_FALSE(renderer::RealtimeFrame::checkerboardThisFrame(settings, frame));
}

TEST_CASE("exposure maps stored radiance (1.0 = 100 cd/m^2) to display per EV100") {
    // At the neutral EV100, log2(100 / 1.2), 100 cd/m^2 (a stored 1.0) displays as 1.0.
    CHECK(exposureFromEv100(kNeutralEv100) == doctest::Approx(1.0F).epsilon(1e-6));
    // The saturating luminance at EV100 0 is 1.2 cd/m^2: a stored 0.012 displays as 1.0.
    CHECK(exposureFromEv100(0.0F) * 0.012F == doctest::Approx(1.0F).epsilon(1e-6));
    // One stop more halves the exposure.
    for (const float ev100 : {-2.0F, 0.0F, 6.0F, 12.5F}) {
        CHECK(exposureFromEv100(ev100 + 1.0F) == doctest::Approx(exposureFromEv100(ev100) * 0.5F).epsilon(1e-6));
    }
    // A sunny exterior, EV100 15: the saturating luminance is 1.2 * 2^15 = 39,322 cd/m^2.
    CHECK(1.0F / exposureFromEv100(15.0F) * 100.0F == doctest::Approx(1.2F * 32768.0F).epsilon(1e-5));
}

TEST_CASE("the view-projection maps a camera ray's points back to its pixel, at any aspect") {
    for (const VkExtent2D extent : {VkExtent2D{.width = 640, .height = 360}, VkExtent2D{.width = 300, .height = 500}}) {
        CAPTURE(extent.width);
        const renderer::Camera camera{
            .viewToWorld = lookAt({4.0F, -1.0F, 2.5F}, {-3.0F, 0.5F, -6.0F}, {0.0F, 1.0F, 0.0F}),
            .verticalFov = 50.0F * std::numbers::pi_v<float> / 180.0F,
        };
        const float4x4 viewProjection = renderer::viewProjection(camera, extent);
        const uint2 size{extent.width, extent.height};
        for (const float2 pixel : {float2{0.5F, 0.5F}, float2{100.25F, 200.75F}, float2{299.5F, 359.5F}}) {
            for (const float distance : {0.5F, 2.0F, 400.0F}) {
                const Ray ray = cameraRay(camera.viewToWorld, camera.verticalFov, size, pixel);
                const float2 projected =
                    projectToPixel(viewProjection, size, ray.origin + ray.direction * distance).value_or(float2{});
                CHECK(std::abs(projected.x - pixel.x) < 2e-3F);
                CHECK(std::abs(projected.y - pixel.y) < 2e-3F);
            }
        }
    }
}

// The primary rays' jitter (M8 step 8): the Halton (2, 3) points 1 to 16, cycling, inside the pixel, and even: each
// axis's mean over the cycle is the pixel's center within a phase's share.
TEST_CASE("the jitter cycles through the first 16 Halton (2, 3) points inside the pixel") {
    using renderer::haltonJitter;
    using renderer::kJitterPhases;
    const std::array<float2, 4> first = {float2{0.5F, 1.0F / 3.0F}, float2{0.25F, 2.0F / 3.0F},
                                         float2{0.75F, 1.0F / 9.0F}, float2{0.125F, 4.0F / 9.0F}};
    for (uint32_t i = 0; i < first.size(); ++i) {
        CAPTURE(i);
        CHECK(haltonJitter(i).x == doctest::Approx(first[i].x).epsilon(1e-6));
        CHECK(haltonJitter(i).y == doctest::Approx(first[i].y).epsilon(1e-6));
    }
    float2 sum{};
    for (uint32_t i = 0; i < kJitterPhases; ++i) {
        const float2 point = haltonJitter(i);
        CHECK(point.x > 0.0F);
        CHECK(point.x < 1.0F);
        CHECK(point.y > 0.0F);
        CHECK(point.y < 1.0F);
        CHECK(haltonJitter(i + kJitterPhases).x == point.x);
        CHECK(haltonJitter(i + (7 * kJitterPhases)).y == point.y);
        sum.x += point.x;
        sum.y += point.y;
    }
    const auto phases = static_cast<float>(kJitterPhases);
    CHECK(std::abs((sum.x / phases) - 0.5F) < 1.0F / phases);
    CHECK(std::abs((sum.y / phases) - 0.5F) < 1.0F / phases);
}

// When last frame's primary hits are this frame's history (SceneFrame::historyValid): every temporal pass treats a
// false as a full disocclusion, so each way history can stop belonging to the frame must give false, once. A package
// set change isn't one (decision 0033: the scene's index remaps carry the history across it).
TEST_CASE("temporal history is valid only after a frame of the same scene that wrote its hits") {
    renderer::HistoryTracker history;
    const int sceneA = 0;
    const int sceneB = 0;
    CHECK_FALSE(history.advance(&sceneA, true, false)); // the first frame has no history
    CHECK(history.advance(&sceneA, true, false));
    CHECK(history.advance(&sceneA, true, false));
    CHECK_FALSE(history.advance(&sceneA, true, true)); // a camera cut
    CHECK(history.advance(&sceneA, true, false));
    CHECK_FALSE(history.advance(&sceneB, true, false)); // another scene
    CHECK(history.advance(&sceneB, false, false));      // a reference frame: valid to read, but writes nothing,
    CHECK_FALSE(history.advance(&sceneB, true, false)); // so the frame after it has no history
    CHECK(history.advance(&sceneB, true, false));
    history.skip(); // a test pattern frame
    CHECK_FALSE(history.advance(&sceneB, true, false));
}

// Last frame's instance and emitter indices in this frame's tables after the package set changed (decision 0033): a
// surviving package's entries move with it, a removed package's are gone, and a package whose emitters stopped being
// usable (the scene lost every emitter with power) keeps its instances but not its emitters.
TEST_CASE("the index remap follows the packages that stay") {
    HandlePool<int, scene::PackageTag> pool;
    const scene::PackageId a = pool.insert(0);
    const scene::PackageId b = pool.insert(1);
    const scene::PackageId c = pool.insert(2);
    const scene::PackageId d = pool.insert(3);
    constexpr uint32_t kRemoved = VCPT_REMOVED_INDEX;
    const std::vector<scene::PackageSpan> before = {
        {.id = a, .firstInstance = 0, .instanceCount = 3, .firstEmitter = 0, .emitterCount = 4},
        {.id = b, .firstInstance = 3, .instanceCount = 2, .firstEmitter = 4, .emitterCount = 1},
        {.id = c, .firstInstance = 5, .instanceCount = 1, .firstEmitter = 5, .emitterCount = 0},
    };
    // A leaves and D joins at the end.
    const std::vector<scene::PackageSpan> after = {
        {.id = b, .firstInstance = 0, .instanceCount = 2, .firstEmitter = 0, .emitterCount = 1},
        {.id = c, .firstInstance = 2, .instanceCount = 1, .firstEmitter = 1, .emitterCount = 0},
        {.id = d, .firstInstance = 3, .instanceCount = 3, .firstEmitter = 1, .emitterCount = 2},
    };
    const scene::IndexRemap remap = scene::remapIndices(before, after);
    CHECK(remap.instances == std::vector<uint32_t>{kRemoved, kRemoved, kRemoved, 0, 1, 2});
    CHECK(remap.emitters == std::vector<uint32_t>{kRemoved, kRemoved, kRemoved, kRemoved, 0});
    // Back again: D's entries were added after B and C, which didn't move.
    const scene::IndexRemap back = scene::remapIndices(after, before);
    CHECK(back.instances == std::vector<uint32_t>{3, 4, 5, kRemoved, kRemoved, kRemoved});
    CHECK(back.emitters == std::vector<uint32_t>{4, kRemoved, kRemoved});
    // B's emitters lose their power: its instances stay, its emitters don't.
    std::vector<scene::PackageSpan> dark = after;
    for (scene::PackageSpan& span : dark) {
        span.firstEmitter = 0;
        span.emitterCount = 0;
    }
    const scene::IndexRemap unlit = scene::remapIndices(after, dark);
    CHECK(unlit.instances == std::vector<uint32_t>{0, 1, 2, 3, 4, 5});
    CHECK(unlit.emitters == std::vector<uint32_t>{kRemoved, kRemoved, kRemoved});
}

TEST_CASE("the denoiser's history while moving holds its span of time as the frame rate rises") {
    CHECK(renderer::motionHistoryFrames(0.2F, 1.0F / 20.0F) == 4); // 4 frames at 20 a second (decision 0089)
    CHECK(renderer::motionHistoryFrames(0.2F, 1.0F / 60.0F) == 12);
    CHECK(renderer::motionHistoryFrames(0.2F, 1.0F) == 2);
    CHECK(renderer::motionHistoryFrames(0.2F, 0.0F) == 32);
}
