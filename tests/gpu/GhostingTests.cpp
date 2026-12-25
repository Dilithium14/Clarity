// The ghosting suite (plan: Testing › Ghosting suite; the design notes, "The ghosting
// suite"; M8 step 3): scenarios on the scenes that exist so far, each run in the real-time mode against converged
// references of its sampled frames, with the frame error, settling, trail error and flicker printed. The scenarios run
// under their own ctest entry, `ghosting` (skipped elsewhere; nightly or on demand, never in the fast tier): their
// references take about 26 s a frame at 1440p and 1024 samples the first time, and come from out/ghosting-cache
// afterwards. Thresholds: tests/baselines/ghosting_thresholds.txt (decision 0097).
//
// The "ghosting suite's measures" cases at the end check the harness itself on small synthetic inputs and run with
// the rest of the GPU tests.

#include "GhostingSuite.h"
#include "GpuContext.h"
#include "ReferenceRunner.h"
#include "core/Math.h"
#include "renderer/CameraPath.h"
#include "renderer/ExrFile.h"
#include "scene/Package.h"
#include "shared/Scene.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <map>
#include <numbers>
#include <optional>
#include <print>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

using namespace vcpt;
using vcpt::test::GpuContext;
using vcpt::test::runGpuTest;
using namespace vcpt::test::ghosting;

namespace {

constexpr float kRadiansPerDegree = std::numbers::pi_v<float> / 180.0F;

// The scenarios' resolution: native 1440p (decision 0058), or VCPT_GHOSTING_SIZE ("WxH") for a quicker look.
VkExtent2D suiteExtent() {
    VkExtent2D extent{.width = 2560, .height = 1440};
    if (const std::optional<std::string> text = environmentVariable("VCPT_GHOSTING_SIZE")) {
        const std::string& value = *text;
        const size_t x = value.find('x');
        REQUIRE_MESSAGE(x != std::string::npos, "VCPT_GHOSTING_SIZE needs WxH, got ", value);
        std::from_chars(value.data(), value.data() + x, extent.width);
        std::from_chars(value.data() + x + 1, value.data() + value.size(), extent.height);
    }
    return extent;
}

renderer::Camera view(float3 position, float yawDegrees, float pitchDegrees) {
    return {.viewToWorld = mulAffine(makeTranslation(position),
                                     mulAffine(makeRotation({0.0F, 1.0F, 0.0F}, yawDegrees * kRadiansPerDegree),
                                               makeRotation({1.0F, 0.0F, 0.0F}, pitchDegrees * kRadiansPerDegree))),
            .verticalFov = 60.0F * kRadiansPerDegree};
}

Event lightGroup(uint32_t frame, const std::string& group, float multiplier) {
    return {.frame = frame,
            .name = std::format("{} {}", group, multiplier > 0.0F ? "on" : "off"),
            // NOLINTNEXTLINE(bugprone-exception-escape): requireOk ends the test on failure, by design
            .apply = [group, multiplier](scene::GpuScene& scene) {
                test::requireOk(scene.setLightGroup(group, float3{multiplier, multiplier, multiplier}));
            }};
}

// Lit Sponza's courtyard, panning 2 degrees a frame (120 degrees a second at 60 frames a second) from the README's
// view: reprojection and history validity, and the screen edge's reveals.
Scenario courtyardPan() {
    return {
        .name = "fast pan across lit Sponza's courtyard",
        .packages = {"sponza", "sponza_lights"},
        .frames = 61,
        .camera =
            [](uint32_t frame) { return view({-9.0F, 1.5F, 0.4F}, -90.0F + 2.0F * static_cast<float>(frame), 8.0F); },
        .ev100 = 4.77F, // the courtyard's auto-exposure at the defaults (decision 0059: Krawczyk's key, -0.75)
        .referenceSamples = 1024};
}

// light_groups with the left lamp and sconce switched off at frame 60 and on at 120: lighting change rejection and the
// cache's lag.
Scenario lightSwitch() {
    const renderer::Camera camera = test::packageCamera(test::loadCooked("light_groups"));
    return {.name = "a light group switched off and on",
            .packages = {"light_groups"},
            .frames = 180,
            .camera = [camera](uint32_t) { return camera; },
            .events = {lightGroup(60, "left", 0.0F), lightGroup(120, "left", 1.0F)},
            .ev100 = 4.79F,
            .referenceSamples = 1024};
}

// light_groups' right lamp toggled every 6 frames from 60 to 96: light group events and history resets.
Scenario flickeringGroup() {
    const renderer::Camera camera = test::packageCamera(test::loadCooked("light_groups"));
    Scenario scenario{.name = "a flickering light group",
                      .packages = {"light_groups"},
                      .frames = 130,
                      .camera = [camera](uint32_t) { return camera; },
                      .ev100 = 4.79F,
                      .referenceSamples = 1024};
    for (uint32_t frame = 60; frame <= 96; frame += 6) {
        scenario.events.push_back(lightGroup(frame, "right", (frame / 6) % 2 == 0 ? 0.0F : 1.0F));
    }
    return scenario;
}

// moving_lights' clip at 60 frames a second: an emissive cube carried on an animated node and a skinned emissive
// bar, so moving emitters and moving shadows (the swinging lamp's and the skinned character's stand-ins until their
// scenes arrive in step 11).
Scenario movingLights() {
    const renderer::Camera camera = test::packageCamera(test::loadCooked("moving_lights"));
    return {.name = "moving lights",
            .packages = {"moving_lights"},
            .frames = 90,
            .camera = [camera](uint32_t) { return camera; },
            .animate =
                [](scene::GpuScene& scene, uint32_t frame) {
                    scene.setAnimation(scene.packages().front(),
                                       {.clip = 0, .time = 0.1F + (static_cast<float>(frame) / 60.0F)});
                },
            .ev100 = 6.36F, // the scene's auto-exposure at the defaults
            .referenceSamples = 1024};
}

// thin_pole: the camera strafes 2 cm a frame past a dark 4 cm pole in front of a lit backdrop, revealing backdrop
// beside the pole every frame (about 3 pixels a frame at 1440p): the history fix must take the backdrop's light,
// never the pole's (design note M8, testing: GPU 4, no bleeding).
Scenario thinPole() {
    return {.name = "a thin pole in front of a lit backdrop",
            .packages = {"thin_pole"},
            .frames = 61,
            .camera =
                [](uint32_t frame) {
                    return view({-0.6F + (0.02F * static_cast<float>(frame)), 1.3F, -2.0F}, 180.0F, 0.0F);
                },
            .ev100 = 5.95F, // the scene's auto-exposure at the defaults
            .referenceSamples = 1024};
}

// corner_room: the camera walks 2.5 cm a frame down a dim corridor, looking ahead and to the right, past the corner of
// its right wall into a lit room: whole regions with no history revealed each frame.
Scenario cornerRoom() {
    return {.name = "a corner into a lit room never seen",
            .packages = {"corner_room"},
            .frames = 91,
            .camera =
                [](uint32_t frame) {
                    return view({0.0F, 1.5F, -3.5F + (0.025F * static_cast<float>(frame))}, 225.0F, 0.0F);
                },
            .ev100 = 5.0F, // the auto-exposure at the path's end (3.8 at its start, in the corridor)
            .referenceSamples = 1024};
}

// glossy_floor: the camera walks 3 cm a frame down the hall, looking ahead and down at the floor, whose reflections
// (a near-mirror half and a glossy half) slide at their virtual images' depth: specular reprojection (the plan's
// "Walking over a glossy floor"; M8 step 7).
Scenario glossyFloor() {
    return {.name = "walking over a glossy floor",
            .packages = {"glossy_floor"},
            .frames = 61,
            .camera =
                [](uint32_t frame) {
                    return view({0.0F, 1.6F, -5.0F + (0.03F * static_cast<float>(frame))}, 180.0F, -10.0F);
                },
            .ev100 = 7.0F, // the scene's auto-exposure at the defaults
            .referenceSamples = 1024};
}

// The animated scenes (M8 step 11; tools/scenes/make_test_scenes.py): a still camera, each scene's one clip posed at
// frame / 60 s (wrapped where it loops), 121 frames, at each scene's auto-exposure at the defaults.
Scenario animatedScene(std::string name, const std::string& package, float period, float ev100) {
    const renderer::Camera camera = test::packageCamera(test::loadCooked(package));
    return {.name = std::move(name),
            .packages = {package},
            .frames = 121,
            .camera = [camera](uint32_t) { return camera; },
            .animate =
                [period](scene::GpuScene& scene, uint32_t frame) {
                    const float time = static_cast<float>(frame) / 60.0F;
                    scene.setAnimation(scene.packages().front(),
                                       {.clip = 0, .time = period > 0.0F ? std::fmod(time, period) : time});
                },
            .ev100 = ev100,
            .referenceSamples = 1024};
}

// crossing_object: a dark box crossing a bright panel and back, 2.4 m a second: the panel revealed behind its trailing
// edge (the plan's "object crossing an emissive background").
Scenario crossingObject() {
    return animatedScene("an object crossing a bright panel", "crossing_object", 2.0F, 7.57F);
}

// door_rooms: the door opens over 1.5 s onto a lit room never seen, then stays open. The exposure sits between the
// closed door's (EV100 -1.2: the dark room alone) and a lit room's, so both read.
Scenario doorRooms() {
    return animatedScene("a door opening onto a lit room", "door_rooms", 0.0F, 2.5F);
}

// door_rooms again: the door opens as above, then is shut in 6 frames from frame 90 and held shut to frame 179 (slid
// shut in the app, the dark room took 3 seconds to fade back; decision 0097). The event at frame 96, a change of
// nothing, samples the frames after the door shuts densely and times their settling.
Scenario doorSlammed() {
    Scenario scenario = doorRooms();
    scenario.name = "a door slammed shut";
    scenario.frames = 180;
    scenario.events = {{.frame = 96, .name = "shut", .apply = [](scene::GpuScene&) {
                        }}};
    scenario.animate = [](scene::GpuScene& scene, uint32_t frame) {
        const float time = frame <= 90 ? static_cast<float>(frame) / 60.0F
                                       : std::max(1.5F - (0.25F * static_cast<float>(frame - 90)), 0.0F);
        scene.setAnimation(scene.packages().front(), {.clip = 0, .time = time});
    };
    return scenario;
}

// spinning_fan: four blades turning a full turn a second in front of a bright panel.
Scenario spinningFan() {
    return animatedScene("a fan spinning in front of a light", "spinning_fan", 1.0F, 6.81F);
}

// swinging_lamp: the room's only light swinging 30 degrees either way on its cord, two seconds a swing.
Scenario swingingLamp() {
    return animatedScene("a lamp swinging on a cord", "swinging_lamp", 2.0F, 4.87F);
}

// waving_figure: a skinned figure waving both arms twice a second in front of a bright panel.
Scenario wavingFigure() {
    return animatedScene("a figure waving its arms in front of a light", "waving_figure", 0.5F, 7.70F);
}

// corner_room: the camera stands in the lit room looking down the corridor (-z) and strafes 8 cm a frame toward -x,
// across the plane of the corridor's right wall (x = 0.75) between frames 13 and 14: that wall, hidden behind the
// corner's brightly lit tip until then, shows first edge-on and then opens up (a known issue: light stretched over
// surfaces revealed while strafing past a corner). The app moves about 5 m/s at 25 to 30 frames a second, so 8 cm a
// frame is gentler than a strafe in the app.
Scenario cornerStrafe() {
    return {
        .name = "strafing past a corner",
        .packages = {"corner_room"},
        .frames = 31,
        .camera =
            [](uint32_t frame) { return view({1.8F - (0.08F * static_cast<float>(frame)), 1.5F, 2.5F}, 0.0F, 0.0F); },
        .events = {{.frame = 14,
                    .name = "the camera crosses the corridor wall's plane",
                    .apply =
                        [](scene::GpuScene&) {
                        }}},
        .ev100 = 5.0F,
        .referenceSamples = 1024};
}

// corner_room: the camera sinks 4 cm a frame through the lit room's floor between frames 12 and 13, looking ahead and
// slightly down; below, it sees the floor's one-sided underside, which is black (a known issue: light stretched while
// moving vertically, worst when clipping through a floor).
Scenario floorCrossing() {
    return {
        .name = "sinking through a floor",
        .packages = {"corner_room"},
        .frames = 31,
        .camera =
            [](uint32_t frame) { return view({3.0F, 0.5F - (0.04F * static_cast<float>(frame)), 4.5F}, 0.0F, -5.0F); },
        .events = {{.frame = 13,
                    .name = "the camera crosses the floor",
                    .apply =
                        [](scene::GpuScene&) {
                        }}},
        .ev100 = 5.0F,
        .referenceSamples = 1024};
}

// corner_room: the camera rises 4 cm a frame from 2 cm above the lit room's floor, looking ahead and slightly down
// (samples stretch across newly exposed faces at grazing angles; moving vertically, worst through a floor). Near the
// floor its N·V grows several times a frame, so each pixel's history is spread over several pixels.
Scenario floorRise() {
    return {
        .name = "rising off a floor",
        .packages = {"corner_room"},
        .frames = 31,
        .camera =
            [](uint32_t frame) { return view({3.0F, 0.02F + (0.04F * static_cast<float>(frame)), 4.5F}, 0.0F, -5.0F); },
        .ev100 = 5.0F,
        .referenceSamples = 1024};
}

// Lit Sponza's courtyard under the README's view, rising 4 cm a frame from 2 cm above the floor.
Scenario sponzaFloorRise() {
    return {.name = "rising off lit Sponza's courtyard floor",
            .packages = {"sponza", "sponza_lights"},
            .frames = 31,
            .camera =
                [](uint32_t frame) {
                    return view({-9.0F, 0.02F + (0.04F * static_cast<float>(frame)), 0.4F}, -90.0F, -5.0F);
                },
            .ev100 = 4.77F,
            .referenceSamples = 1024};
}

// Lit Sponza's courtyard from the README's view, strafing right 8 cm a frame past the blue banner and its gold trim
// (the shiny gold ghosted badly with the final resolve). A pan can't show it: under a rotation a reflection moves with
// its surface, under a translation it doesn't.
Scenario bannerStrafe() {
    return {.name = "strafing past lit Sponza's banners",
            .packages = {"sponza", "sponza_lights"},
            .frames = 31,
            .camera =
                [](uint32_t frame) {
                    // The camera's right: the rotation's first column.
                    const renderer::Camera start = view({-9.0F, 1.5F, 0.4F}, -90.0F, 8.0F);
                    const float3 right{start.viewToWorld[0].x, start.viewToWorld[1].x, start.viewToWorld[2].x};
                    return view(float3{-9.0F, 1.5F, 0.4F} + right * (0.08F * static_cast<float>(frame)), -90.0F, 8.0F);
                },
            .ev100 = 4.77F,
            .referenceSamples = 1024};
}

// The recorded view down lit Sponza's upper gallery (2026-10-23, `--camera -10.89,4.99,-2.47,-86.7,-1.0`; EV100 4.15,
// the app's auto-exposure there): edges seen at grazing angles shimmered, middle of the screen. Still.
Scenario galleryView() {
    return {.name = "the recorded view down the upper gallery",
            .packages = {"sponza", "sponza_lights"},
            .frames = 1,
            .camera = [](uint32_t) { return view({-10.89F, 4.99F, -2.47F}, -86.7F, -1.0F); },
            .ev100 = 4.15F,
            .referenceSamples = 1024};
}

// The recorded strafe along lit Sponza's upper gallery (2026-10-23): from `--camera -10.83,4.99,1.21,-87.9,-1.7` to
// `-10.79,4.99,2.45,-88.2,-1.3`, where many artifacts appeared on the newly exposed pillars. 1.24 m over 8 frames (15.5
// cm a frame, about the recorded speed at 42 ms frames), then 32 still frames at the end.
Scenario galleryStrafe() {
    return {.name = "the recorded strafe past the upper gallery's pillars",
            .packages = {"sponza", "sponza_lights"},
            .frames = 41,
            .camera =
                [](uint32_t frame) {
                    const float t = std::min(static_cast<float>(frame) / 8.0F, 1.0F);
                    const auto mix = [t](float a, float b) {
                        return a + ((b - a) * t);
                    };
                    return view({mix(-10.83F, -10.79F), 4.99F, mix(1.21F, 2.45F)}, mix(-87.9F, -88.2F),
                                mix(-1.7F, -1.3F));
                },
            // No change: it only samples frames 4 to 8, while the near pillar's side face is uncovered.
            .events = {{.frame = 6,
                        .name = "the near pillar's side face uncovered",
                        .apply =
                            [](scene::GpuScene&) {
                            }}},
            .ev100 = 4.15F,
            .referenceSamples = 1024};
}

// The recorded vertical move through lit Sponza's ground-floor ceiling and the gallery floor above it (2026-10-23):
// between `--camera -10.76,2.41,3.06,-86.9,0.9` and `-10.76,3.71,3.06,-87.4,0.6`, upward or downward (artifacts showed
// in motion both ways). 1.3 m over 8 frames (16 cm a frame), then 32 still frames at the end.
Scenario slabCrossing(bool up) {
    return {.name =
                up ? "the recorded rise through the gallery floor" : "the recorded descent through the gallery floor",
            .packages = {"sponza", "sponza_lights"},
            .frames = 41,
            .camera =
                [up](uint32_t frame) {
                    const float s = std::min(static_cast<float>(frame) / 8.0F, 1.0F);
                    const float t = up ? s : 1.0F - s;
                    const auto mix = [t](float a, float b) {
                        return a + ((b - a) * t);
                    };
                    return view({-10.76F, mix(2.41F, 3.71F), 3.06F}, mix(-86.9F, -87.4F), mix(0.9F, 0.6F));
                },
            // No change: it only samples every frame of the move's middle.
            .events = {{.frame = 4,
                        .name = "halfway through the move",
                        .apply =
                            [](scene::GpuScene&) {
                            }}},
            .ev100 = 4.15F,
            .referenceSamples = 1024};
}

void runScenario(const Scenario& scenario, const renderer::RealtimeSettings& settings = {},
                 std::string_view dumpLabel = {}) {
    runGpuTest([&](GpuContext& gpu) {
        const Report report = run(gpu, scenario, suiteExtent(), settings, dumpLabel);
        print(scenario, report);
        REQUIRE(!report.frames.empty());
        for (const FrameError& error : report.frames) {
            CHECK(std::isfinite(error.mean));
        }
    });
}

// The suite's thresholds (M8 step 11; decision 0097): tests/baselines/ghosting_thresholds.txt, "key.metric value"
// lines,
// '#' starting a comment; a scenario's key is its name with every character but letters and digits as '_'.
std::map<std::string, double> readGhostingThresholds() {
    std::ifstream file(std::filesystem::path(VCPT_BASELINE_DIR) / "ghosting_thresholds.txt");
    REQUIRE_MESSAGE(file.good(), "tests/baselines/ghosting_thresholds.txt is missing");
    std::map<std::string, double> thresholds;
    std::string line;
    while (std::getline(file, line)) {
        line = line.substr(0, line.find('#'));
        std::istringstream fields(line);
        std::string name;
        double value = 0.0;
        if (fields >> name >> value) {
            thresholds[name] = value;
        }
    }
    return thresholds;
}

std::string thresholdKey(std::string_view name) {
    std::string key;
    for (const char c : name) {
        key += std::isalnum(static_cast<unsigned char>(c)) != 0 ? c : '_';
    }
    return key;
}

// The figures the suite holds a scenario to (decision 0097), from its report: past the first 8 frames (frame 0 has no
// history anywhere), the worst sampled frame's mean FLIP and 99th percentile; the worst trail error at each revealed
// age; the slowest settling after an event, in frames (scenarios with events only); and from frame 32 on, the largest
// brightness bias either way.
struct ScenarioFigures {
    double frameMean = 0.0;
    double frameP99 = 0.0;
    std::array<double, 4> trail{};
    std::optional<double> settling;
    double brightness = 0.0;
};

ScenarioFigures figuresOf(const Report& report) {
    ScenarioFigures figures;
    for (const FrameError& error : report.frames) {
        if (error.frame >= 8) {
            figures.frameMean = std::max(figures.frameMean, error.mean);
            figures.frameP99 = std::max(figures.frameP99, error.p99);
        }
        for (size_t age = 0; age < 4; ++age) {
            if (error.trailPixels[age] > 0 && error.frame >= 8) {
                figures.trail[age] = std::max(figures.trail[age], error.trail[age]);
            }
        }
        if (error.frame >= 32) {
            figures.brightness = std::max(figures.brightness, std::abs(error.brightness));
        }
    }
    for (const Settling& settling : report.settling) {
        if (settling.frames) {
            figures.settling = std::max(figures.settling.value_or(0.0), static_cast<double>(*settling.frames));
        }
    }
    return figures;
}

// Runs a checked scenario at the defaults and holds it to its thresholds (at 1440p, which they were measured at; any
// other VCPT_GHOSTING_SIZE only reports).
void checkScenario(const Scenario& scenario) {
    runGpuTest([&](GpuContext& gpu) {
        const Report report = run(gpu, scenario, suiteExtent(), {});
        print(scenario, report);
        REQUIRE(!report.frames.empty());
        const ScenarioFigures figures = figuresOf(report);
        const std::string key = thresholdKey(scenario.name);
        std::println("  thresholds' key {}: frame {:.4f}, p99 {:.4f}, trail {:.4f}/{:.4f}/{:.4f}/{:.4f}, settling {}, "
                     "brightness {:.4f}",
                     key, figures.frameMean, figures.frameP99, figures.trail[0], figures.trail[1], figures.trail[2],
                     figures.trail[3], figures.settling ? std::format("{:.0f}", *figures.settling) : "-",
                     figures.brightness);
        if (suiteExtent().width != 2560 || suiteExtent().height != 1440) {
            return;
        }
        const std::map<std::string, double> thresholds = readGhostingThresholds();
        const auto bound = [&](const std::string& metric) -> std::optional<double> {
            const auto found = thresholds.find(key + "." + metric);
            return found == thresholds.end() ? std::nullopt : std::optional<double>(found->second);
        };
        REQUIRE_MESSAGE(bound("frame_mean_max").has_value(), "ghosting_thresholds.txt has no ", key);
        const auto check = [&](const std::string& metric, double value) {
            if (const std::optional<double> limit = bound(metric)) {
                CHECK_MESSAGE(value <= *limit, key, ".", metric, ": ", value, " over its threshold ", *limit);
            }
        };
        check("frame_mean_max", figures.frameMean);
        check("frame_p99_max", figures.frameP99);
        for (size_t age = 0; age < 4; ++age) {
            check(std::format("trail{}_max", std::array{1, 2, 4, 8}[age]), figures.trail[age]);
        }
        if (figures.settling) {
            check("settling_max", *figures.settling);
        } else {
            CHECK_MESSAGE(!bound("settling_max").has_value(), key, " settled when measured and no longer does");
        }
        check("brightness_abs_max", figures.brightness);
    });
}

} // namespace

TEST_CASE("ghosting: fast pan across lit Sponza's courtyard" * doctest::skip()) {
    checkScenario(courtyardPan());
}

TEST_CASE("ghosting: a light group switched off and on" * doctest::skip()) {
    checkScenario(lightSwitch());
}

TEST_CASE("ghosting: a flickering light group" * doctest::skip()) {
    checkScenario(flickeringGroup());
}

TEST_CASE("ghosting: moving lights" * doctest::skip()) {
    checkScenario(movingLights());
}

// No bleeding (design note M8, testing: GPU 4; decision 0078): beside the thin pole, the pixels revealed 1 and 2 frames
// ago stay within thresholds over every sampled frame, set midway between the history fix with its edge stops (worst
// 0.0653 and 0.044) and without them, the deliberate breakage (0.134 and 0.096). Without the history fix: 0.078, 0.050.
constexpr double kPoleTrailAge1 = 0.09;
constexpr double kPoleTrailAge2 = 0.07;

TEST_CASE("ghosting: a thin pole in front of a lit backdrop" * doctest::skip()) {
    runGpuTest([&](GpuContext& gpu) {
        const Scenario scenario = thinPole();
        const Report report = run(gpu, scenario, suiteExtent(), {});
        print(scenario, report);
        REQUIRE(!report.frames.empty());
        double worstAge1 = 0.0;
        double worstAge2 = 0.0;
        for (const FrameError& error : report.frames) {
            if (error.trailPixels[0] > 0 && error.frame > 0) {
                worstAge1 = std::max(worstAge1, error.trail[0]);
            }
            if (error.trailPixels[1] > 0 && error.frame > 1) {
                worstAge2 = std::max(worstAge2, error.trail[1]);
            }
        }
        MESSAGE(std::format("worst trail error: {:.4f} at 1 frame (threshold {}), {:.4f} at 2 frames (threshold {})",
                            worstAge1, kPoleTrailAge1, worstAge2, kPoleTrailAge2));
        if (suiteExtent().width == 2560) { // the thresholds are 1440p's
            CHECK(worstAge1 <= kPoleTrailAge1);
            CHECK(worstAge2 <= kPoleTrailAge2);
        }
    });
}

TEST_CASE("ghosting: a corner into a lit room never seen" * doctest::skip()) {
    checkScenario(cornerRoom());
}

TEST_CASE("ghosting: walking over a glossy floor" * doctest::skip()) {
    checkScenario(glossyFloor());
}

TEST_CASE("ghosting: an object crossing a bright panel" * doctest::skip()) {
    checkScenario(crossingObject());
}

TEST_CASE("ghosting: a door opening onto a lit room" * doctest::skip()) {
    checkScenario(doorRooms());
}

TEST_CASE("ghosting: a door slammed shut" * doctest::skip()) {
    checkScenario(doorSlammed());
}

TEST_CASE("ghosting: a fan spinning in front of a light" * doctest::skip()) {
    checkScenario(spinningFan());
}

TEST_CASE("ghosting: a lamp swinging on a cord" * doctest::skip()) {
    checkScenario(swingingLamp());
}

TEST_CASE("ghosting: a figure waving its arms in front of a light" * doctest::skip()) {
    checkScenario(wavingFigure());
}

// A measurement, not a check (run it by name, in release): the swinging lamp's trail as the filter's doubled reach
// (decision 0248) grows over a pixel's first frames; 0: whole at once.
TEST_CASE("ghosting: the filter's reach over a pixel's first frames (measurement)" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        for (const float frames : {0.0F, 2.0F, 3.0F, 4.0F, 8.0F}) {
            renderer::RealtimeSettings settings;
            settings.denoiseDiskScaleFrames = frames;
            const ScenarioFigures figures = figuresOf(run(gpu, swingingLamp(), suiteExtent(), settings));
            MESSAGE(std::format("over {:2} frames: frame {:.4f}, p99 {:.4f}, trail {:.4f}/{:.4f}/{:.4f}/{:.4f}", frames,
                                figures.frameMean, figures.frameP99, figures.trail[0], figures.trail[1],
                                figures.trail[2], figures.trail[3]));
        }
    });
}

// A measurement, not a check (run it by name, in release): the suite with ReSTIR GI (on by default, decision 0077) and
// without, each scenario's two runs back to back so both see the same GPU, and the still courtyard's flicker both
// ways.
TEST_CASE("ghosting: the suite with ReSTIR GI against without (measurement)" * doctest::skip()) {
    const renderer::RealtimeSettings gi;
    renderer::RealtimeSettings off;
    off.restirGi = false;
    for (const Scenario& scenario : {courtyardPan(), lightSwitch(), flickeringGroup(), movingLights()}) {
        MESSAGE("without ReSTIR GI:");
        runScenario(scenario, off);
        MESSAGE("ReSTIR GI:");
        runScenario(scenario, gi);
    }
    runGpuTest([&](GpuContext& gpu) {
        for (const auto& [settings, name] : {std::pair{off, "without ReSTIR GI"}, std::pair{gi, "ReSTIR GI"}}) {
            const Flicker flicker = measureFlicker(gpu, courtyardPan(), suiteExtent(), settings, 30, 120);
            MESSAGE(std::format("{}: flicker over 120 still frames: mean {:.5f}, p99 {:.4f}, max {:.3f}", name,
                                flicker.mean, flicker.p99, flicker.max));
        }
    });
}

// A measurement, not a check (run it by name, in release): what holds ReSTIR GI's light back after a light switches on
// (decision 0076: 30 frames to settle against 16 without GI). The light switch scenario without GI, with it, without
// its temporal reuse, and with its history capped at once the fresh sample's M.
TEST_CASE("ghosting: the light switch's settling with ReSTIR GI (measurement)" * doctest::skip()) {
    renderer::RealtimeSettings off;
    off.restirGi = false;
    const renderer::RealtimeSettings gi;
    renderer::RealtimeSettings noTemporal;
    noTemporal.restirGiTemporalReuse = false;
    renderer::RealtimeSettings shortHistory;
    shortHistory.restirGiHistoryLimit = 1;
    const auto window = [](uint32_t frames) {
        renderer::RealtimeSettings settings;
        settings.restirGiLightChangeFrames = frames;
        return settings;
    };
    for (const auto& [settings, name] :
         {std::pair{off, "without ReSTIR GI"}, std::pair{gi, "ReSTIR GI"},
          std::pair{noTemporal, "ReSTIR GI without temporal reuse"}, std::pair{shortHistory, "ReSTIR GI, history 1"},
          std::pair{window(4), "ReSTIR GI, 1 x M for 4 frames after a change"},
          std::pair{window(8), "ReSTIR GI, 1 x M for 8 frames after a change"},
          std::pair{window(16), "ReSTIR GI, 1 x M for 16 frames after a change"},
          std::pair{window(32), "ReSTIR GI, 1 x M for 32 frames after a change"}}) {
        MESSAGE(std::string(name));
        runScenario(lightSwitch(), settings);
    }
}

// A measurement, not a check (run it by name, in release): the light switch's settling with the final resolve on by
// default (M8 step 8c: 'left on' settled in 59 frames against 16 before, decision 0094), without it, without its
// still-scene accumulation, and with that starting after 0, 16 (the default) and 32 still frames: a light change under
// a still camera is one frame that isn't still.
TEST_CASE("ghosting: the light switch's settling with the final resolve (measurement)" * doctest::skip()) {
    const auto with = [](auto change) {
        renderer::RealtimeSettings settings;
        change(settings);
        return settings;
    };
    for (const auto& [settings, name] :
         {std::pair{with([](renderer::RealtimeSettings&) {}), "defaults"},
          std::pair{with([](renderer::RealtimeSettings& s) { s.resolve = false; }), "jitter, no resolve"},
          std::pair{with([](renderer::RealtimeSettings& s) {
                        s.resolve = false;
                        s.jitter = false;
                    }),
                    "pixel centers, no resolve"},
          std::pair{with([](renderer::RealtimeSettings& s) { s.resolveStillAccumulation = false; }),
                    "no resolve still accumulation"},
          std::pair{with([](renderer::RealtimeSettings& s) { s.resolveStillDelay = 0; }),
                    "resolve still accumulation from the first still frame"},
          std::pair{with([](renderer::RealtimeSettings& s) { s.resolveStillDelay = 32; }),
                    "resolve still accumulation after 32 still frames"},
          std::pair{with([](renderer::RealtimeSettings& s) { s.resolveStillClipDelay = 96; }),
                    "clipping for 96 still frames (before decision 0162)"},
          std::pair{with([](renderer::RealtimeSettings& s) { s.resolveStillClipDelay = 32; }),
                    "clipping for 32 still frames"},
          std::pair{with([](renderer::RealtimeSettings& s) { s.resolveStillClipDelay = 8; }),
                    "clipping for 8 still frames"},
          std::pair{with([](renderer::RealtimeSettings& s) { s.resolveStillClipDelay = 0; }),
                    "no clipping on still frames"}}) {
        MESSAGE(std::string(name));
        runScenario(lightSwitch(), settings);
    }
}

// A measurement, not a check (run it by name, in release): the history fix (10c, M8 step 6) on the reveals: the thin
// pole and the corner, without it, at its defaults, with 8 frames' reach, and with a narrower base stride.
TEST_CASE("ghosting: the history fix on the reveals (measurement)" * doctest::skip()) {
    const auto fix = [](uint32_t frames, float stride) {
        renderer::RealtimeSettings settings;
        settings.historyFixFrames = frames;
        settings.historyFixStride = stride;
        return settings;
    };
    for (const Scenario& scenario : {thinPole(), cornerRoom()}) {
        for (const auto& [settings, name] :
             {std::pair{fix(0, 14.0F), "no history fix"}, std::pair{fix(4, 14.0F), "history fix, 4 frames, stride 14"},
              std::pair{fix(8, 14.0F), "history fix, 8 frames, stride 14"},
              std::pair{fix(4, 7.0F), "history fix, 4 frames, stride 7"}}) {
            MESSAGE(std::string(name));
            runScenario(scenario, settings);
        }
    }
}

// A measurement, not a check (run it by name, in release): anti-lag (10d, M8 step 6) by its box's width, on the light
// switch, the moving lights, the thin pole and the corner, and the still courtyard's flicker (a box too narrow lets the
// fast history's noise through).
TEST_CASE("ghosting: anti-lag (measurement)" * doctest::skip()) {
    const auto lag = [](float sigmas) {
        renderer::RealtimeSettings settings;
        settings.antiLagSigmas = sigmas;
        return settings;
    };
    const std::array variants = {std::pair{lag(0.0F), "no anti-lag"}, std::pair{lag(2.0F), "anti-lag 2 sigma"},
                                 std::pair{lag(3.0F), "anti-lag 3 sigma"}, std::pair{lag(4.0F), "anti-lag 4 sigma"}};
    for (const Scenario& scenario : {lightSwitch(), movingLights(), thinPole(), cornerRoom()}) {
        for (const auto& [settings, name] : variants) {
            MESSAGE(std::string(name));
            runScenario(scenario, settings);
        }
    }
    runGpuTest([&](GpuContext& gpu) {
        for (const auto& [settings, name] : variants) {
            const Flicker flicker = measureFlicker(gpu, courtyardPan(), suiteExtent(), settings, 30, 120);
            MESSAGE(std::format("{}: flicker over 120 still frames: mean {:.5f}, p99 {:.4f}, max {:.3f}", name,
                                flicker.mean, flicker.p99, flicker.max));
        }
    });
}

// Two measurements, not checks (run them by name, in release): history confidence (the design notes,
// stage 2) with and without decision 0040's and 0097's records, on the scenarios whose light changes, and on the still
// courtyard's flicker (patchy invalidation would show there). Their four variants: confidence off and on, with the
// denoiser's records and without them.
namespace {

std::array<std::pair<renderer::RealtimeSettings, const char*>, 4> historyConfidenceVariants() {
    const auto variant = [](bool confidence, bool records) {
        renderer::RealtimeSettings settings;
        settings.historyConfidence = confidence;
        if (!records) {
            settings.denoiseLightChangeHistory = VCPT_STILL_HISTORY;
            settings.denoiseMovingLightHistory = VCPT_STILL_HISTORY;
            settings.denoiseOccluderHistory = VCPT_STILL_HISTORY;
        }
        return settings;
    };
    return {std::pair{variant(false, true), "defaults"}, std::pair{variant(true, true), "history confidence"},
            std::pair{variant(false, false), "no records"},
            std::pair{variant(true, false), "no records, history confidence"}};
}

} // namespace

TEST_CASE("ghosting: history confidence (measurement)" * doctest::skip()) {
    const auto variants = historyConfidenceVariants();
    for (const Scenario& scenario :
         {lightSwitch(), flickeringGroup(), movingLights(), spinningFan(), wavingFigure(), swingingLamp()}) {
        for (const auto& [settings, name] : variants) {
            MESSAGE(std::string(name));
            runScenario(scenario, settings);
        }
    }
}

// The same variants on the still courtyard's flicker, apart so it can run alone (a few minutes).
TEST_CASE("ghosting: history confidence's flicker (measurement)" * doctest::skip()) {
    const auto variants = historyConfidenceVariants();
    runGpuTest([&](GpuContext& gpu) {
        for (const auto& [settings, name] : variants) {
            const Flicker flicker = measureFlicker(gpu, courtyardPan(), suiteExtent(), settings, 30, 120);
            MESSAGE(std::format("{}: flicker over 120 still frames: mean {:.5f}, p99 {:.4f}, max {:.3f}", name,
                                flicker.mean, flicker.p99, flicker.max));
        }
    });
}

// A measurement, not a check (run it by name, in release): still-scene accumulation (M8 step 6d) on the still
// courtyard's flicker, after 30 and after 200 still frames.
TEST_CASE("ghosting: still-scene accumulation's flicker (measurement)" * doctest::skip()) {
    runGpuTest([&](GpuContext& gpu) {
        for (const bool accumulate : {false, true}) {
            renderer::RealtimeSettings settings;
            settings.stillAccumulation = accumulate;
            for (const uint32_t warmup : {30U, 200U}) {
                const Flicker flicker = measureFlicker(gpu, courtyardPan(), suiteExtent(), settings, warmup, 120);
                MESSAGE(std::format("{}, after {} still frames: flicker mean {:.5f}, p99 {:.4f}, max {:.3f}",
                                    accumulate ? "still-scene accumulation" : "without", warmup, flicker.mean,
                                    flicker.p99, flicker.max));
            }
        }
    });
}

// A measurement, not a check (run it by name, in release): the spatial filter's symmetric luminance stop and the
// firefly clamp (M8 step 6e: together they made the roof's sparse light read a quarter dark), on the suite's scenarios
// and the still courtyard's flicker.
TEST_CASE("ghosting: the symmetric stop and the firefly clamp (measurement)" * doctest::skip()) {
    const auto variant = [](bool symmetric, bool clamp, float limit) {
        renderer::RealtimeSettings settings;
        settings.spatialFilterSymmetricStop = symmetric;
        settings.fireflyClamp = clamp;
        settings.fireflyLimit = limit;
        return settings;
    };
    const std::array variants = {std::pair{variant(false, true, 64.0F), "defaults"},
                                 std::pair{variant(true, true, 64.0F), "symmetric stop"},
                                 std::pair{variant(true, true, 256.0F), "symmetric stop, clamp at 256"},
                                 std::pair{variant(true, false, 64.0F), "symmetric stop, no clamp"}};
    for (const Scenario& scenario : {courtyardPan(), lightSwitch(), movingLights(), thinPole()}) {
        for (const auto& [settings, name] : variants) {
            MESSAGE(std::string(name));
            runScenario(scenario, settings);
        }
    }
    runGpuTest([&](GpuContext& gpu) {
        for (const auto& [settings, name] : variants) {
            const Flicker flicker = measureFlicker(gpu, courtyardPan(), suiteExtent(), settings, 30, 120);
            MESSAGE(std::format("{}: flicker over 120 still frames: mean {:.5f}, p99 {:.4f}, max {:.3f}", name,
                                flicker.mean, flicker.p99, flicker.max));
        }
    });
}

// A measurement, not a check (run it by name, in release): the adaptive firefly clamp (M8 step 6e, decision 0082)
// against the fixed one and none, on the fast pan, the moving lights and the still courtyard's flicker.
TEST_CASE("ghosting: the adaptive firefly clamp (measurement)" * doctest::skip()) {
    const auto variant = [](bool clamp, float scale) {
        renderer::RealtimeSettings settings;
        settings.fireflyClamp = clamp;
        settings.adaptiveFireflyScale = scale;
        return settings;
    };
    const std::array variants = {
        std::pair{variant(true, 0.0F), "the fixed clamp at 64"}, std::pair{variant(false, 0.0F), "no clamp"},
        std::pair{variant(true, 4.0F), "adaptive at 4"}, std::pair{variant(true, 8.0F), "adaptive at 8"},
        std::pair{variant(true, 16.0F), "adaptive at 16"}};
    for (const Scenario& scenario : {courtyardPan(), movingLights()}) {
        for (const auto& [settings, name] : variants) {
            MESSAGE(std::string(name));
            runScenario(scenario, settings);
        }
    }
    runGpuTest([&](GpuContext& gpu) {
        for (const auto& [settings, name] : variants) {
            const Flicker flicker = measureFlicker(gpu, courtyardPan(), suiteExtent(), settings, 30, 120);
            MESSAGE(std::format("{}: flicker over 120 still frames: mean {:.5f}, p99 {:.4f}, max {:.3f}", name,
                                flicker.mean, flicker.p99, flicker.max));
        }
    });
}

// A measurement, not a check (run it by name, in release): the adaptive firefly clamp's near-mirror rule (M8 step 7):
// near-mirror specular cut or left alone, on the courtyard pan and the still courtyard's flicker.
TEST_CASE("ghosting: the firefly clamp on near-mirrors (measurement)" * doctest::skip()) {
    renderer::RealtimeSettings uncut;
    uncut.fireflyClampNearMirrors = false;
    const renderer::RealtimeSettings cut;
    const std::array variants = {std::pair{cut, "near-mirrors cut"}, std::pair{uncut, "near-mirrors uncut"}};
    for (const auto& [settings, name] : variants) {
        MESSAGE(std::string(name));
        runScenario(courtyardPan(), settings);
    }
    runGpuTest([&](GpuContext& gpu) {
        for (const auto& [settings, name] : variants) {
            const Flicker flicker = measureFlicker(gpu, courtyardPan(), suiteExtent(), settings, 30, 120);
            MESSAGE(std::format("{}: flicker over 120 still frames: mean {:.5f}, p99 {:.4f}, max {:.3f}", name,
                                flicker.mean, flicker.p99, flicker.max));
        }
    });
}

// A measurement, not a check (run it by name, in release): specular virtual motion (M8 step 7) on the glossy floor and
// in the courtyard pan: off, on without its confidence (decision 0092), and on.
TEST_CASE("ghosting: specular virtual motion (measurement)" * doctest::skip()) {
    renderer::RealtimeSettings off;
    off.specularVirtualMotion = false;
    renderer::RealtimeSettings unweighed;
    unweighed.specularVirtualConfidence = false;
    const renderer::RealtimeSettings on;
    for (const Scenario& scenario : {glossyFloor(), courtyardPan()}) {
        for (const auto& [settings, name] :
             {std::pair{off, "surface motion only"}, std::pair{unweighed, "virtual motion without its confidence"},
              std::pair{on, "virtual motion"}}) {
            MESSAGE(std::string(name));
            runScenario(scenario, settings);
        }
    }
}

// A measurement, not a check (run it by name, in release; VCPT_DUMP_DIR writes the sampled frames): which temporal
// layer carries light onto surfaces revealed by a sideways or vertical move (a known issue), each switched off in turn.
TEST_CASE("ghosting: light stretched over revealed surfaces (measurement)" * doctest::skip()) {
    const auto variant = [](auto change) {
        renderer::RealtimeSettings settings;
        change(settings);
        return settings;
    };
    const std::array variants = {
        std::pair{renderer::RealtimeSettings{}, "defaults"},
        std::pair{variant([](renderer::RealtimeSettings& s) { s.temporalAccumulation = false; }),
                  "no denoiser accumulation"},
        std::pair{variant([](renderer::RealtimeSettings& s) { s.historyFixFrames = 0; }), "no history fix"},
        std::pair{variant([](renderer::RealtimeSettings& s) { s.temporalReuse = false; }), "no ReSTIR DI temporal"},
        std::pair{variant([](renderer::RealtimeSettings& s) { s.restirGiTemporalReuse = false; }),
                  "no ReSTIR GI temporal"},
        std::pair{variant([](renderer::RealtimeSettings& s) {
                      s.temporalAccumulation = false;
                      s.temporalReuse = false;
                      s.restirGiTemporalReuse = false;
                  }),
                  "no temporal reuse"}};
    for (const Scenario& scenario : {cornerStrafe(), floorCrossing()}) {
        for (const auto& [settings, name] : variants) {
            MESSAGE(std::string(name));
            runScenario(scenario, settings, name);
        }
    }
}

// A measurement, not a check (run it by name, in release): the Halton jitter alone, before the final resolve (M8 step
// 8a), on the courtyard pan, the thin pole and the glossy floor, and the still courtyard's flicker: what the resolve
// starts from.
TEST_CASE("ghosting: the jitter without a resolve (measurement)" * doctest::skip()) {
    renderer::RealtimeSettings jittered;
    jittered.jitter = true;
    const std::array variants = {std::pair{renderer::RealtimeSettings{}, "pixel centers"},
                                 std::pair{jittered, "Halton (2, 3) jitter"}};
    for (const Scenario& scenario : {courtyardPan(), thinPole(), glossyFloor()}) {
        for (const auto& [settings, name] : variants) {
            MESSAGE(std::string(name));
            runScenario(scenario, settings, name);
        }
    }
    runGpuTest([&](GpuContext& gpu) {
        for (const auto& [settings, name] : variants) {
            const Flicker flicker = measureFlicker(gpu, courtyardPan(), suiteExtent(), settings, 30, 120);
            MESSAGE(std::format("{}: flicker over 120 still frames: mean {:.5f}, p99 {:.4f}, max {:.3f}", name,
                                flicker.mean, flicker.p99, flicker.max));
        }
    });
}

// A measurement, not a check (run it by name, in release): the final resolve (M8 step 8b) with the jitter, against the
// defaults before it (pixel centers, no resolve), on the courtyard pan, the thin pole, the glossy floor and the moving
// lights, and the still courtyard's flicker; with its Karis weights off, and with wider clipping.
TEST_CASE("ghosting: the final resolve (measurement)" * doctest::skip()) {
    const auto resolve = [](bool karis, float gamma) {
        renderer::RealtimeSettings settings;
        settings.jitter = true;
        settings.resolve = true;
        settings.resolveKarisWeights = karis;
        settings.resolveClipGamma = gamma;
        return settings;
    };
    const std::array variants = {std::pair{renderer::RealtimeSettings{}, "no resolve, pixel centers"},
                                 std::pair{resolve(true, 1.0F), "resolve"},
                                 std::pair{resolve(false, 1.0F), "resolve without Karis weights"},
                                 std::pair{resolve(true, 2.0F), "resolve, clipping at 2 sigma"}};
    for (const Scenario& scenario : {courtyardPan(), thinPole(), glossyFloor(), movingLights()}) {
        for (const auto& [settings, name] : variants) {
            MESSAGE(std::string(name));
            runScenario(scenario, settings, name);
        }
    }
    runGpuTest([&](GpuContext& gpu) {
        for (const auto& [settings, name] : variants) {
            const Flicker flicker = measureFlicker(gpu, courtyardPan(), suiteExtent(), settings, 30, 120);
            MESSAGE(std::format("{}: flicker over 120 still frames: mean {:.5f}, p99 {:.4f}, max {:.3f}", name,
                                flicker.mean, flicker.p99, flicker.max));
        }
    });
}

// A measurement, not a check (run it by name, in release): the final resolve's softening in the courtyard pan, by its
// history read and by the current frame's share in motion.
TEST_CASE("ghosting: the final resolve in motion (measurement)" * doctest::skip()) {
    const auto resolve = [](bool catmullRom, float motionPixels, float motionShare) {
        renderer::RealtimeSettings settings;
        settings.jitter = true;
        settings.resolve = true;
        settings.resolveCatmullRom = catmullRom;
        settings.resolveMotionPixels = motionPixels;
        settings.resolveMotionShare = motionShare;
        return settings;
    };
    const std::array variants = {std::pair{resolve(true, 0.0F, 0.0F), "resolve"},
                                 std::pair{resolve(false, 0.0F, 0.0F), "resolve, bilinear history"},
                                 std::pair{resolve(true, 32.0F, 0.25F), "resolve, share to 0.25 at 32 pixels"},
                                 std::pair{resolve(true, 32.0F, 0.5F), "resolve, share to 0.5 at 32 pixels"}};
    for (const Scenario& scenario : {courtyardPan(), glossyFloor()}) {
        for (const auto& [settings, name] : variants) {
            MESSAGE(std::string(name));
            runScenario(scenario, settings, name);
        }
    }
}

TEST_CASE("ghosting: flicker with a still camera in lit Sponza's courtyard" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        const Flicker flicker = measureFlicker(gpu, courtyardPan(), suiteExtent(), {}, 30, 120);
        MESSAGE("flicker over 120 still frames: mean ", flicker.mean, ", p99 ", flicker.p99, ", max ", flicker.max);
        CHECK(std::isfinite(flicker.mean));
    });
}

namespace {

// A still view for the flicker test: a scene's camera held for the warm-up and the measured frames.
Scenario stillView(std::string name, std::vector<std::string> packages, renderer::Camera camera, float ev100) {
    return {.name = std::move(name),
            .packages = std::move(packages),
            .frames = 1,
            .camera = [camera](uint32_t) { return camera; },
            .ev100 = ev100};
}

Scenario packageView(const std::string& scene, float ev100) {
    return stillView(scene, {scene}, test::packageCamera(test::loadCooked(scene)), ev100);
}

// Still frames before the flicker test's measured ones (unread, so cheap): the views settle first. After 30, the
// recorded roof camera measured 0.0100 mean flicker against 0.0014 after 200 (decision 0094): from a cold start the
// resolve's still-scene accumulation averages the warming frames in with the rest, so its mean creeps for seconds,
// which a standard deviation over time counts as flicker. That creep is its own known issue, not flicker. The 96 are
// the still delays (decision 0104), which keep the bounds' 200 frames of accumulation.
constexpr uint32_t kFlickerWarmup = 200 + 96;

// The flicker test's views (design note M8, testing: GPU 8): lit Sponza's courtyard (the README's view), the recorded
// view down the upper gallery (decision 0088's shimmer) and the recorded roof camera (sparse light; decisions 0067 and
// 0075), and the validation scenes' cameras, each at the app's auto-exposure there.
std::vector<Scenario> flickerViews() {
    return {stillView("lit Sponza's courtyard", {"sponza", "sponza_lights"}, courtyardPan().camera(0), 4.77F),
            stillView("the recorded view down the upper gallery", {"sponza", "sponza_lights"}, galleryView().camera(0),
                      4.15F),
            stillView("the recorded roof camera", {"sponza", "sponza_lights"},
                      view({-8.12F, 7.86F, 0.16F}, -210.2F, -50.4F), -4.2F),
            packageView("cornell_box", 0.51F),
            packageView("light_groups", 4.79F),
            packageView("mirror_corridor", 6.83F),
            stillView("glossy_floor", {"glossy_floor"}, glossyFloor().camera(0), 7.0F),
            stillView("thin_pole", {"thin_pole"}, thinPole().camera(0), 5.95F)};
}

} // namespace

// Flicker (design note M8, testing: GPU 8; decision 0094): each still view's flicker at native 1440p, over 120 frames
// after kFlickerWarmup, within bounds set from the defaults' measurement (2026-10-26): 1.25 times its mean and 99th
// percentile, floored at 5e-5 and 5e-4 for the near-black validation scenes. Every view's mean fails with the jitter
// and no resolve (the deliberate breakage: 1.8 to 40 times the defaults'). The defaults measured below the pixel
// centers without a resolve in every view, mean and p99 alike. Per-pixel maxima are printed, not held: one pixel's
// flicker in 3.7 million is noise from a rare sample. One test case per view, each lit Sponza view its own ctest entry
// (as one entry it took 363 s in the fast tier's parallel run).
namespace {

struct FlickerBound {
    double mean = 0.0;
    double p99 = 0.0;
};

// In flickerViews()'s order; measured mean and p99 in the comments.
constexpr std::array kFlickerBounds = {
    FlickerBound{.mean = 0.00028, .p99 = 0.0034}, // lit Sponza's courtyard: 0.00022, 0.0027
    FlickerBound{.mean = 0.00023, .p99 = 0.0030}, // the upper gallery: 0.00018, 0.0024
    FlickerBound{.mean = 0.0015, .p99 = 0.0077},  // the roof camera: 0.00122, 0.0061
    FlickerBound{.mean = 0.00005, .p99 = 0.0005}, // cornell_box: 0.00001, 0.0002
    FlickerBound{.mean = 0.00005, .p99 = 0.0010}, // light_groups: 0.00003, 0.0008
    FlickerBound{.mean = 0.0008, .p99 = 0.0077},  // mirror_corridor: 0.00064, 0.0062
    FlickerBound{.mean = 0.00010, .p99 = 0.0016}, // glossy_floor: 0.00008, 0.0013
    FlickerBound{.mean = 0.00005, .p99 = 0.0008}, // thin_pole: 0.00003, 0.0006
};

void checkFlicker(size_t index) {
    runGpuTest([index](GpuContext& gpu) {
        const std::vector<Scenario> views = flickerViews();
        REQUIRE(views.size() == kFlickerBounds.size());
        const Scenario& scenario = views.at(index);
        const FlickerBound& bound = kFlickerBounds.at(index);
        const Flicker flicker = measureFlicker(gpu, scenario, suiteExtent(), {}, kFlickerWarmup, 120);
        MESSAGE(std::format("{}: flicker over 120 still frames: mean {:.6f} (bound {}), p99 {:.5f} (bound {}), max "
                            "{:.3f}",
                            scenario.name, flicker.mean, bound.mean, flicker.p99, bound.p99, flicker.max));
        if (suiteExtent().width == 2560) { // the bounds are 1440p's
            CHECK(flicker.mean <= bound.mean);
            CHECK(flicker.p99 <= bound.p99);
        }
    });
}

} // namespace

// Blobs along a crease (decisions 0104 and 0123): the displayed frame's band above the back wall's floor line in the
// Backrooms' room lit only indirectly, straightened, 56 pixels tall, at the recorded camera. Each seed's band is
// divided by the seeds' median band, pixel by pixel: seeds differ only by noise, so the wall's texture (its wallpaper
// since 2026-11-08, which the first score took for blobs everywhere) and the lighting's own gradient cancel, and a
// blob, which sits elsewhere at every seed, stays. A pixel is hot where that ratio is over 1.2 times the median of its
// own row over 201 pixels. Scored on the display because that's where the blobs are: the denoiser spreads a cell's
// error into them and still accumulation holds them. In the raw layers, and in cells compared across runs, full paths
// and self-training measured alike.
namespace {

constexpr int32_t kCreaseFirst = 540;
constexpr int32_t kCreaseLast = 1630;
constexpr int32_t kCreaseHeight = 56;
constexpr int32_t kCreaseColumns = kCreaseLast - kCreaseFirst;

// The band's linear luminance, row by row.
std::vector<float> creaseBand(std::span<const uint8_t> display, uint32_t width) {
    constexpr int32_t kFirst = kCreaseFirst;
    constexpr int32_t kHeight = kCreaseHeight;
    constexpr int32_t kColumns = kCreaseColumns;
    std::vector<float> band(size_t{kColumns} * kHeight);
    const auto decode = [](uint8_t value) {
        const float encoded = static_cast<float>(value) / 255.0F;
        return encoded <= 0.04045F ? encoded / 12.92F : std::pow((encoded + 0.055F) / 1.055F, 2.4F);
    };
    for (int32_t column = 0; column < kColumns; ++column) {
        // The floor line falls 58 pixels over 1110, seen from here.
        const auto floorLine =
            static_cast<int32_t>(1178.0F - (static_cast<float>(kFirst + column - 530) * (58.0F / 1110.0F)));
        for (int32_t row = 0; row < kHeight; ++row) {
            const size_t pixel =
                4 * ((static_cast<size_t>(floorLine - kHeight + row) * width) + static_cast<size_t>(kFirst + column));
            band[(static_cast<size_t>(row) * kColumns) + static_cast<size_t>(column)] =
                luminance(float3{decode(display[pixel]), decode(display[pixel + 1]), decode(display[pixel + 2])});
        }
    }
    return band;
}

// Each pixel's median over the seeds' bands.
std::vector<float> creaseMedian(std::span<const std::vector<float>> bands) {
    std::vector<float> median(bands.front().size());
    std::vector<float> values(bands.size());
    for (size_t i = 0; i < median.size(); ++i) {
        for (size_t seed = 0; seed < bands.size(); ++seed) {
            values[seed] = bands[seed][i];
        }
        std::ranges::sort(values);
        median[i] = 0.5F * (values[(values.size() - 1) / 2] + values[values.size() / 2]);
    }
    return median;
}

uint32_t creaseHotPixels(std::span<const float> seedBand, std::span<const float> median) {
    constexpr int32_t kHeight = kCreaseHeight;
    constexpr int32_t kHalfWindow = 100;
    constexpr int32_t kColumns = kCreaseColumns;
    std::vector<float> band(seedBand.size());
    for (size_t i = 0; i < band.size(); ++i) {
        band[i] = seedBand[i] / std::max(median[i], 1e-3F);
    }
    uint32_t hot = 0;
    std::vector<float> window;
    for (int32_t row = 0; row < kHeight; ++row) {
        const std::span<const float> line(band.data() + (static_cast<size_t>(row) * kColumns), kColumns);
        for (int32_t column = 0; column < kColumns; ++column) {
            // Past the band's ends the window repeats its edge: cut short, it would sit lopsided on the wall's
            // gradient.
            window.clear();
            for (int32_t i = column - kHalfWindow; i <= column + kHalfWindow; ++i) {
                window.push_back(line[static_cast<size_t>(std::clamp(i, 0, kColumns - 1))]);
            }
            std::ranges::nth_element(window, window.begin() + static_cast<std::ptrdiff_t>(window.size() / 2));
            hot += line[static_cast<size_t>(column)] > 1.2F * std::max(window[window.size() / 2], 1e-3F) ? 1U : 0U;
        }
    }
    return hot;
}

} // namespace

// Four seeds, which move these blobs by several times: a one-seed win has misled this measurement before.
TEST_CASE("Backrooms: no blobs along the crease of the room lit only indirectly" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        static constexpr uint32_t kFrame = 240;
        static constexpr uint32_t kCreaseSeeds = 4;
        // The limit is decision 0104's (its first score read 0 to 3 at the four seeds, and 213 to 3556 with full
        // training paths and the old delays).
        static constexpr uint32_t kHotLimit = 100;
        renderer::Camera camera = view({-19.99F, 1.49F, 14.24F}, 615.4F, 1.1F);
        camera.verticalFov = 0.7175414F; // the scene camera's, as the app's --camera keeps it
        Scenario scenario = stillView("the room lit only indirectly", {"backrooms"}, camera, 4.97F);
        scenario.frames = kFrame + 1;
        std::vector<std::vector<float>> bands;
        for (uint32_t seed = 0; seed < kCreaseSeeds; ++seed) {
            const std::vector<std::vector<uint8_t>> displays =
                captureDisplays(gpu, scenario, {.width = 2560, .height = 1440}, {.seed = seed}, std::array{kFrame});
            REQUIRE(displays.size() == 1);
            bands.push_back(creaseBand(displays.front(), 2560));
        }
        const std::vector<float> median = creaseMedian(bands);
        for (uint32_t seed = 0; seed < kCreaseSeeds; ++seed) {
            const uint32_t hot = creaseHotPixels(bands[seed], median);
            MESSAGE(std::format("seed {}: {} hot pixels", seed, hot));
            CHECK(hot <= kHotLimit);
        }
    });
}

// Blobs in a near-mirror's reflection (decision 0124): the Backrooms' metal cube seen from above (the recorded view,
// 2026-11-10), its top reflecting a ceiling the camera doesn't see, at 1920 x 1080 after 233 frames. The cells that
// ceiling's light is read from are written by training paths that start on the metal, and while those never
// self-trained, each cell's error showed in the reflection as a blob tens of pixels across. The score is the
// displayed luminance's contrast at that scale over the cube's top: a box blur of 6 pixels less one of 40, its
// standard deviation in display levels (0 to 255), averaged over three seeds.
namespace {

// The standard deviation over `box` (x0, y0, x1, y1) of a small box blur less a large one of the display's luminance.
double blobContrast(std::span<const uint8_t> display, uint32_t width, uint32_t height, std::array<uint32_t, 4> box) {
    // Summed-area table of the sRGB-encoded luminance, in display levels.
    std::vector<double> sums((size_t{width} + 1) * (size_t{height} + 1), 0.0);
    for (uint32_t y = 0; y < height; ++y) {
        double row = 0.0;
        for (uint32_t x = 0; x < width; ++x) {
            const size_t pixel = 4 * ((size_t{y} * width) + x);
            row += (0.2126 * display[pixel]) + (0.7152 * display[pixel + 1]) + (0.0722 * display[pixel + 2]);
            sums[((size_t{y} + 1) * (width + 1)) + x + 1] = sums[(size_t{y} * (width + 1)) + x + 1] + row;
        }
    }
    const auto blur = [&](uint32_t x, uint32_t y, uint32_t radius) {
        const size_t x0 = x - radius;
        const size_t x1 = size_t{x} + radius + 1;
        const size_t y0 = y - radius;
        const size_t y1 = size_t{y} + radius + 1;
        const size_t stride = size_t{width} + 1;
        const double sum =
            sums[(y1 * stride) + x1] - sums[(y0 * stride) + x1] - sums[(y1 * stride) + x0] + sums[(y0 * stride) + x0];
        return sum / static_cast<double>((x1 - x0) * (y1 - y0));
    };
    double mean = 0.0;
    double meanSquare = 0.0;
    for (uint32_t y = box[1]; y < box[3]; ++y) {
        for (uint32_t x = box[0]; x < box[2]; ++x) {
            const double band = blur(x, y, 6) - blur(x, y, 40);
            mean += band;
            meanSquare += band * band;
        }
    }
    const auto count = static_cast<double>((box[2] - box[0]) * (box[3] - box[1]));
    mean /= count;
    return std::sqrt(std::max((meanSquare / count) - (mean * mean), 0.0));
}

} // namespace

TEST_CASE("metal room: no blobs in the cube's reflection of the ceiling" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        static constexpr uint32_t kFrame = 233;
        static constexpr uint32_t kSeeds = 3;
        static constexpr VkExtent2D kExtent{.width = 1920, .height = 1080};
        // Measured 2026-11-14 with this score: 3.75, 3.97, and 4.05 at the three seeds (mean 3.92) with decision
        // 0124's guard; 5.71, 5.52, and 6.00 (mean 5.74) with the guard before it (no self-training past a glossy
        // vertex). The bound sits between.
        static constexpr double kBound = 4.8;
        renderer::Camera camera = view({-14.48F, 1.78F, 8.80F}, -131.3F, -49.8F);
        camera.verticalFov = 0.7175414F; // the scene camera's, as the app's --camera keeps it
        Scenario scenario = stillView("the metal cube's top", {"backrooms"}, camera, 6.4F);
        scenario.frames = kFrame + 1;
        double sum = 0.0;
        for (uint32_t seed = 0; seed < kSeeds; ++seed) {
            // The cube unreplaced, as measured: decision 0124's guard on the path through near-mirrors, which still
            // runs for metals between the replacement's α and the roughness ramp's.
            renderer::RealtimeSettings settings{.seed = seed};
            settings.replaceMaxAlpha = renderer::kReplacementMaxAlpha;
            settings.materialMirrors = false;
            const std::vector<std::vector<uint8_t>> displays =
                captureDisplays(gpu, scenario, kExtent, settings, std::array{kFrame});
            REQUIRE(displays.size() == 1);
            const double contrast =
                blobContrast(displays.front(), kExtent.width, kExtent.height, std::array{500U, 300U, 1500U, 900U});
            MESSAGE(std::format("seed {}: blob contrast {:.2f} display levels", seed, contrast));
            sum += contrast;
        }
        MESSAGE(std::format("mean blob contrast {:.2f} display levels", sum / kSeeds));
        CHECK(sum / kSeeds <= kBound);
    });
}

// With near-mirrors replaced (--replace-max-alpha 0.05) and the camera still, the highlights' edges on Suzanne
// flickered and never settled. Through a crease, where the normal turns within a pixel, the jittered ray reflects to
// another surface every frame, the shared reprojection fails across the neighborhood, and the resolve's history
// restarted every frame; a still frame now keeps it in place (VCPT_RESOLVE_STILL_HISTORY). Measured over the whole
// frame after the resolve's still delay (2026-11-19, repeatable to the digit): mean 0.00058 and p99 0.0027 with it,
// 0.00088 and 0.0055 with keepStill forced off (the deliberate breakage). The bounds sit between.
TEST_CASE("metal room: Suzanne's highlights settle on a still view with near-mirrors replaced" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        static constexpr VkExtent2D kExtent{.width = 1920, .height = 1080};
        renderer::Camera camera = view({-15.27F, 1.00F, 7.94F}, 299.1F, -28.1F);
        camera.verticalFov = 0.7175414F; // the scene camera's, as the app's --camera keeps it
        const Scenario scenario = stillView("Suzanne up close", {"backrooms"}, camera, 6.19F);
        renderer::RealtimeSettings settings;
        settings.replaceMaxAlpha = 0.05F;
        // Past the resolve's still delay (96 frames from the cold start), so its history grows without clipping.
        const Flicker flicker = measureFlicker(gpu, scenario, kExtent, settings, 104, 16, "suzanne");
        MESSAGE(std::format("flicker over 16 still frames: mean {:.5f}, p99 {:.4f}, max {:.3f}", flicker.mean,
                            flicker.p99, flicker.max));
        CHECK(flicker.mean <= 0.00072);
        CHECK(flicker.p99 <= 0.0040);
    });
}

namespace {

// The recorded camera at Suzanne (2026-11-19), turned by `yawDegrees` more.
renderer::Camera suzanneCamera(float yawDegrees) {
    renderer::Camera camera = view({-15.27F, 1.00F, 7.94F}, 299.1F + yawDegrees, -28.1F);
    camera.verticalFov = 0.7175414F; // the scene camera's, as the app's --camera keeps it
    return camera;
}

} // namespace

// The same view: Suzanne's crease highlights flickered in motion too. Through a curved mirror's crease the jittered ray
// reflects to another surface every frame, so the crease's band fails the shared reprojection and the resolve restarted
// its history every frame, and the 3 x 3 box of the minified reflection clipped its highlights in and out (decision
// 0132). With the resolve's still accumulation off, a still camera runs the moving resolve (clipping, the cap of 16,
// the shared reprojection's validity) without resampling, so what flickers is the resolve's alone. Measured over the
// whole frame (2026-11-19, repeatable to the digit): mean 0.00113 and p99 0.0054 with the replaced pixels' search and
// box, 0.00144 and 0.0086 without either (the deliberate breakage). The bounds sit between. Re-measured 2026-12-10
// (decision 0218, whose clamp cuts less of the highlights): mean 0.00130 and p99 0.0061 with them, 0.00170 and 0.0112
// without; the mean's bound re-centered between.
TEST_CASE("metal room: Suzanne's crease highlights keep their history in the moving resolve" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        static constexpr VkExtent2D kExtent{.width = 1920, .height = 1080};
        const Scenario scenario = stillView("Suzanne up close", {"backrooms"}, suzanneCamera(0.0F), 6.19F);
        renderer::RealtimeSettings settings;
        settings.replaceMaxAlpha = 0.05F;
        settings.resolveStillAccumulation = false;
        const Flicker flicker = measureFlicker(gpu, scenario, kExtent, settings, 64, 16, "suzanne moving resolve");
        MESSAGE(std::format("flicker over 16 frames of the moving resolve: mean {:.5f}, p99 {:.4f}, max {:.3f}",
                            flicker.mean, flicker.p99, flicker.max));
        CHECK(flicker.mean <= 0.00150);
        CHECK(flicker.p99 <= 0.0070);
    });
}

// Still accumulation starts as soon as the camera stops, not a few seconds later. The resolve's still delay counted
// still frames, so after every stop it clipped for 96 more frames, and Suzanne's crease highlights flickered through
// them. It now counts frames since the scene last changed (SceneFrame::unchangedSceneFrames, decision 0132): a pan from
// a warm start that stops is settled at once. Measured over the 16th to 31st frames after the stop (2026-11-19,
// repeatable to the digit): mean 0.00059 and p99 0.0029, against 0.00121 and 0.0056 with the delay past the run's
// length (the deliberate breakage: the stop still clipping). The bounds sit between.
TEST_CASE("metal room: the resolve settles as soon as the camera stops" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        static constexpr VkExtent2D kExtent{.width = 1920, .height = 1080};
        static constexpr uint32_t kStop = 100; // past the resolve's still delay from the cold start
        static constexpr uint32_t kMeasured = 16;
        const Scenario scenario{
            .name = "Suzanne after a pan",
            .packages = {"backrooms"},
            .frames = kStop + (2 * kMeasured),
            .camera =
                [](uint32_t frame) {
                    return suzanneCamera(-0.5F * static_cast<float>(kStop - std::min(frame, kStop)));
                },
            .ev100 = 6.19F,
        };
        renderer::RealtimeSettings settings;
        settings.replaceMaxAlpha = 0.05F;
        std::vector<uint32_t> frames(kMeasured);
        for (uint32_t i = 0; i < kMeasured; ++i) {
            frames[i] = kStop + kMeasured + i;
        }
        const Flicker flicker = displayFlicker(captureDisplays(gpu, scenario, kExtent, settings, frames));
        MESSAGE(std::format("flicker over 16 frames after the stop: mean {:.5f}, p99 {:.4f}, max {:.3f}", flicker.mean,
                            flicker.p99, flicker.max));
        CHECK(flicker.mean <= 0.00090);
        CHECK(flicker.p99 <= 0.0042);
    });
}

namespace {

// The recorded strafe past Suzanne (2026-11-20): the path's line, 0.4 cm a frame, `moved` frames along it.
renderer::Camera suzanneStrafe(uint32_t moved) {
    const float t = static_cast<float>(moved) / 68.0F; // the path moved 0.30 m in 68 frames
    renderer::Camera camera = view({-14.96F + (0.21F * t), 0.75F, 7.92F + (0.22F * t)}, 314.7F, -16.2F);
    camera.verticalFov = 0.7175414F; // the scene camera's, as the app's --camera keeps it
    return camera;
}

// The mean absolute difference of two displays' (RGBA8, sRGB-encoded) linear luminance over `box` (x0, y0, x1, y1).
double displayDifference(std::span<const uint8_t> a, std::span<const uint8_t> b, uint32_t width,
                         std::array<uint32_t, 4> box) {
    std::array<double, 256> decoded{};
    for (uint32_t code = 0; code < 256; ++code) {
        const double encoded = code / 255.0;
        decoded.at(code) = encoded <= 0.04045 ? encoded / 12.92 : std::pow((encoded + 0.055) / 1.055, 2.4);
    }
    const auto luminance = [&](std::span<const uint8_t> display, size_t pixel) {
        return (0.2126 * decoded.at(display[pixel])) + (0.7152 * decoded.at(display[pixel + 1])) +
               (0.0722 * decoded.at(display[pixel + 2]));
    };
    double sum = 0.0;
    for (uint32_t y = box[1]; y < box[3]; ++y) {
        for (uint32_t x = box[0]; x < box[2]; ++x) {
            const size_t pixel = 4 * ((size_t{y} * width) + x);
            sum += std::abs(luminance(a, pixel) - luminance(b, pixel));
        }
    }
    return sum / static_cast<double>(size_t{box[2] - box[0]} * (box[3] - box[1]));
}

} // namespace

// On a strafe past Suzanne with near-mirrors replaced, the highlights ghosted and became very thin in motion. Through
// her curved surface the motion vectors follow the paraxial virtual image (decision 0131), which is approximate: in a
// strafe, history slid along her reflections, and the resolve's search, 5 x 5 box and Karis weights (decision 0132)
// kept it. Replaced pixels now trust their history less as the curved correction to their motion grows (decision 0133).
// The score is the last moving frame's error against the same pose held still until settled, over Suzanne: mean
// absolute linear luminance. Measured at 1080p (2026-11-20, repeatable to the fourth digit): 0.01494 with it, 0.01888
// with the switch off (the deliberate breakage). The bound sits between. It measures that fix, so it runs without the
// checkerboard (decision 0148's default in motion): with it, 0.01798, and 0.02081 with the switch off (2026-11-25), the
// fix's margin kept, the checkerboard's own motion error added over Suzanne's reflections.
TEST_CASE("metal room: Suzanne's reflections keep their highlights in a strafe" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        static constexpr VkExtent2D kExtent{.width = 1920, .height = 1080};
        static constexpr uint32_t kStart = 100; // past the resolve's still delay from the cold start
        static constexpr uint32_t kMoved = 40;
        static constexpr uint32_t kSettled = 160;
        static constexpr std::array<uint32_t, 4> kSuzanne{600, 150, 1500, 975};
        renderer::RealtimeSettings settings;
        settings.replaceMaxAlpha = 0.05F;
        settings.checkerboard = renderer::Checkerboard::Off;
        const Scenario strafe{
            .name = "Suzanne in a strafe",
            .packages = {"backrooms"},
            .frames = kStart + kMoved + 1,
            .camera = [](uint32_t frame) { return suzanneStrafe(frame > kStart ? frame - kStart : 0); },
            .ev100 = 6.19F,
        };
        Scenario settled = stillView("Suzanne where the strafe ends", {"backrooms"}, suzanneStrafe(kMoved), 6.19F);
        settled.frames = kSettled + 1;
        const std::vector<std::vector<uint8_t>> moving =
            captureDisplays(gpu, strafe, kExtent, settings, std::array{kStart + kMoved});
        const std::vector<std::vector<uint8_t>> still =
            captureDisplays(gpu, settled, kExtent, settings, std::array{kSettled});
        const double error = displayDifference(moving.front(), still.front(), kExtent.width, kSuzanne);
        MESSAGE(std::format("the strafe's last frame against its settled pose, over Suzanne: {:.5f}", error));
        CHECK(error <= 0.0170);
    });
}

namespace {

// Pixels of a display (RGBA8, sRGB-encoded) whose luminance in display levels is over 60 under their 5 x 5 median and
// under 30: the dark dots a curved mirror's reflection aliased at one ray a pixel leaves in Suzanne's creases
// (decision 0233; tools/benchmark/metal_strafe.py's test).
uint32_t darkDots(std::span<const uint8_t> display, uint32_t width, uint32_t height) {
    std::vector<float> levels(size_t{width} * height);
    for (size_t pixel = 0; pixel < levels.size(); ++pixel) {
        levels[pixel] = (0.2126F * static_cast<float>(display[(4 * pixel)])) +
                        (0.7152F * static_cast<float>(display[(4 * pixel) + 1])) +
                        (0.0722F * static_cast<float>(display[(4 * pixel) + 2]));
    }
    uint32_t dots = 0;
    std::array<float, 25> window{};
    for (uint32_t y = 2; y + 2 < height; ++y) {
        for (uint32_t x = 2; x + 2 < width; ++x) {
            const float level = levels[(size_t{y} * width) + x];
            if (level >= 30.0F) {
                continue;
            }
            size_t i = 0;
            for (uint32_t dy = 0; dy < 5; ++dy) {
                for (uint32_t dx = 0; dx < 5; ++dx) {
                    window.at(i++) = levels[(size_t{y + dy - 2} * width) + (x + dx - 2)];
                }
            }
            std::ranges::nth_element(window, window.begin() + 12);
            dots += window[12] - level > 60.0F ? 1U : 0U;
        }
    }
    return dots;
}

} // namespace

// Dark dots in Suzanne's creases in motion (decision 0233): where her normal turns within a pixel, one ray a frame
// reflects to one point of a fast-changing image; still, the resolve's jittered accumulation averages them, moving it
// can't. The lobe gains the reflected direction's range across the pixel (lobePixelFootprint), so the lobe filter
// averages it. The camera and strafe are metal_strafe.py's (1 cm a frame to the right), 1440p, EV 6.15; dots counted on
// ten moving frames. Measured (2026-12-17, twice): 1 at k = 1, 2,024 and 2,021 at k = 0 (the deliberate breakage).
// The bound on the default sits far under the breakage, and the breakage's floor proves the count sees the dots.
TEST_CASE("metal room: no dark dots in Suzanne's creases in a strafe" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        static constexpr VkExtent2D kExtent{.width = 2560, .height = 1440};
        static constexpr uint32_t kStart = 100; // past the resolve's still delay from the cold start
        static constexpr std::array<uint32_t, 10> kCounted{121, 124, 127, 130, 133, 136, 139, 142, 145, 148};
        const Scenario strafe{
            .name = "metal_strafe.py's strafe",
            .packages = {"backrooms"},
            .frames = kCounted.back() + 1,
            .camera =
                [](uint32_t frame) {
                    const float moved = frame > kStart ? static_cast<float>(frame - kStart) : 0.0F;
                    renderer::Camera camera = view({-16.4F, 1.4F, 7.3F + (0.01F * moved)}, -90.0F, -15.0F);
                    camera.verticalFov = 0.7175414F; // the scene camera's, as the app's --camera keeps it
                    return camera;
                },
            .ev100 = 6.15F,
        };
        std::array<uint32_t, 2> dots{};
        for (const float k : {1.0F, 0.0F}) {
            renderer::RealtimeSettings settings;
            settings.lobePixelFootprint = k;
            for (const std::vector<uint8_t>& display : captureDisplays(gpu, strafe, kExtent, settings, kCounted)) {
                dots.at(k > 0.0F ? 0 : 1) += darkDots(display, kExtent.width, kExtent.height);
            }
        }
        MESSAGE(
            std::format("dark dots over ten moving frames: {} at k = 1, {} at k = 0 (the breakage)", dots[0], dots[1]));
        CHECK(dots[0] <= 100U);
        CHECK(dots[1] >= 1000U);
    });
}

// Metal seen in metal (decision 0249): Suzanne in the metal sphere, whose highlights there are smaller than a pixel's
// reflected footprint, so four glow rays found them in some frames and missed them in others and the lobe filter spread
// each find into a blob. One pose at the end of a strafe, reached a frame later each run, so its frames hold the
// jitter's phases as consecutive ones do: how far a pixel strays over them, in display levels, and the mean level (the
// extra rays are unbiased).
TEST_CASE("metal room: Suzanne's highlights in the metal sphere flicker less with more glow rays" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        static constexpr VkExtent2D kExtent{.width = 1920, .height = 1080};
        static constexpr uint32_t kPhases = 6;
        static constexpr uint32_t kStill = 60;
        static constexpr uint32_t kMove = 30;
        std::array<double, 2> flicker{};
        std::array<double, 2> level{};
        for (const uint32_t side : {6U, 2U}) {
            std::vector<std::vector<uint8_t>> phases;
            for (uint32_t phase = 0; phase < kPhases; ++phase) {
                const Scenario strafe{
                    .name = "a strafe past the metal sphere",
                    .packages = {"backrooms"},
                    .frames = kStill + kMove + phase + 1,
                    .camera =
                        [phase](uint32_t frame) {
                            const float moved =
                                std::clamp(static_cast<float>(frame) - static_cast<float>(kStill + phase), 0.0F, 30.0F);
                            renderer::Camera camera =
                                view({-15.7273F, 0.7148F, 4.4031F + (0.01F * moved)}, 225.61F, -2.143F);
                            camera.verticalFov = 0.7175414F; // the scene camera's, as the app's --camera keeps it
                            return camera;
                        },
                    .ev100 = 6.69F,
                };
                renderer::RealtimeSettings settings{.seed = phase};
                settings.glowMaxSide = side;
                phases.push_back(
                    captureDisplays(gpu, strafe, kExtent, settings, std::array{kStill + kMove + phase}).front());
            }
            double squares = 0.0;
            double sum = 0.0;
            double count = 0.0;
            for (uint32_t y = 518; y < 720; ++y) {
                for (uint32_t x = 735; x < 792; ++x) {
                    std::array<double, kPhases> values{};
                    double mean = 0.0;
                    for (uint32_t phase = 0; phase < kPhases; ++phase) {
                        const size_t i = 4 * ((size_t{y} * kExtent.width) + x);
                        values.at(phase) = (phases[phase][i] + phases[phase][i + 1] + phases[phase][i + 2]) / 3.0;
                        mean += values.at(phase) / kPhases;
                    }
                    for (const double value : values) {
                        squares += (value - mean) * (value - mean) / (kPhases - 1);
                    }
                    sum += mean;
                    count += 1.0;
                }
            }
            flicker.at(side > 2 ? 0 : 1) = std::sqrt(squares / count);
            level.at(side > 2 ? 0 : 1) = sum / count;
        }
        MESSAGE(
            std::format("Suzanne in the sphere, display levels: flicker {:.2f} at up to 6 x 6 rays, {:.2f} at 2 x 2; "
                        "level {:.2f} and {:.2f}",
                        flicker[0], flicker[1], level[0], level[1]));
        CHECK(flicker[0] < 0.9 * flicker[1]);
        CHECK(std::abs(level[0] - level[1]) < 1.0);
    });
}

// Near-mirror highlights read thin and dim (2026-12-09): the denoiser's adaptive firefly clamp limits each signal to
// 16 times the larger of its history's and its ring's mean (decision 0082). Through Suzanne's curves a quarter of her
// highlight pixels fail the shared reprojection every frame, still or not, so the ring was their only reference, and
// the ring 2 pixels out shows other, darker surfaces of the minified reflection: it cut real highlights. Through
// curved mirrors the ring's brightest pixel is now the reference (RealtimeSettings::fireflyClampCurvedMax). The score
// is the settled display's linear luminance over the pixels bright without the clamp, against that clamp-free display,
// at an exposure where the highlights don't saturate. Measured at 1080p (2026-12-09, twice, repeatable to the digit):
// 0.9166 with it, 0.8997 with fireflyClampCurvedMax off (the deliberate breakage). The bound sits between. The rest of
// the gap is the clamp working as designed on heavy-tailed light (the design notes).
TEST_CASE("metal room: the firefly clamp keeps Suzanne's highlights through curved mirrors" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        static constexpr VkExtent2D kExtent{.width = 1920, .height = 1080};
        static constexpr uint32_t kSettled = 120;
        static constexpr std::array<uint32_t, 4> kSuzanne{600, 150, 1500, 975};
        Scenario settled = stillView("Suzanne's highlights", {"backrooms"}, suzanneCamera(0.0F), 8.2F);
        settled.frames = kSettled + 1;
        const auto capture = [&](bool clamp) {
            renderer::RealtimeSettings settings;
            settings.replaceMaxAlpha = 0.05F;
            settings.fireflyClamp = clamp;
            return captureDisplays(gpu, settled, kExtent, settings, std::array{kSettled}).front();
        };
        const std::vector<uint8_t> unclamped = capture(false);
        const std::vector<uint8_t> clamped = capture(true);
        std::array<double, 256> decoded{};
        for (uint32_t code = 0; code < 256; ++code) {
            const double encoded = code / 255.0;
            decoded.at(code) = encoded <= 0.04045 ? encoded / 12.92 : std::pow((encoded + 0.055) / 1.055, 2.4);
        }
        const auto luminance = [&](std::span<const uint8_t> display, size_t pixel) {
            return (0.2126 * decoded.at(display[pixel])) + (0.7152 * decoded.at(display[pixel + 1])) +
                   (0.0722 * decoded.at(display[pixel + 2]));
        };
        double free = 0.0;
        double kept = 0.0;
        size_t pixels = 0;
        for (uint32_t y = kSuzanne[1]; y < kSuzanne[3]; ++y) {
            for (uint32_t x = kSuzanne[0]; x < kSuzanne[2]; ++x) {
                const size_t pixel = 4 * ((size_t{y} * kExtent.width) + x);
                const double reference = luminance(unclamped, pixel);
                if (reference > 0.25) {
                    free += reference;
                    kept += luminance(clamped, pixel);
                    ++pixels;
                }
            }
        }
        REQUIRE(pixels > 0);
        MESSAGE(std::format("Suzanne's highlights ({} pixels), clamped against the clamp off: {:.4f}", pixels,
                            kept / free));
        CHECK(pixels > 2000);
        CHECK(kept / free >= 0.908);
    });
}

// The firefly clamp's owed light (RealtimeSettings::fireflyClampRepayFrames, the design notes, stage 2):
// the adaptive clamp drops the light it cuts, and at Suzanne's view that was about 5% of the frame's light settled.
// Repaid over later frames, the clamped mean converges toward the unclamped one. The score is the settled display's
// mean linear luminance over the whole frame against the clamp-free display, at an exposure where little saturates.
// Measured at 1080p (2026-12-10, twice, repeatable to the digit): 0.9782 repaid over 32 frames, 0.9428 with the light
// dropped (the setting at 0, the default: the deliberate breakage). The bound sits between.
TEST_CASE("metal room: the firefly clamp's repaid light brings the settled view toward the unclamped one" *
          doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        static constexpr VkExtent2D kExtent{.width = 1920, .height = 1080};
        static constexpr uint32_t kSettled = 120;
        Scenario settled = stillView("Suzanne's view", {"backrooms"}, suzanneCamera(0.0F), 10.0F);
        settled.frames = kSettled + 1;
        std::array<double, 256> decoded{};
        for (uint32_t code = 0; code < 256; ++code) {
            const double encoded = code / 255.0;
            decoded.at(code) = encoded <= 0.04045 ? encoded / 12.92 : std::pow((encoded + 0.055) / 1.055, 2.4);
        }
        const auto light = [&](bool clamp, float repay) {
            renderer::RealtimeSettings settings;
            settings.replaceMaxAlpha = 0.05F;
            settings.fireflyClamp = clamp;
            settings.fireflyClampRepayFrames = repay;
            const std::vector<uint8_t> display =
                captureDisplays(gpu, settled, kExtent, settings, std::array{kSettled}).front();
            double sum = 0.0;
            for (size_t pixel = 0; pixel < display.size(); pixel += 4) {
                sum += (0.2126 * decoded.at(display[pixel])) + (0.7152 * decoded.at(display[pixel + 1])) +
                       (0.0722 * decoded.at(display[pixel + 2]));
            }
            return sum;
        };
        const double repaid = light(true, 32.0F) / light(false, 0.0F);
        MESSAGE(std::format("the settled frame's light against the clamp off: {:.4f} repaid over 32 frames", repaid));
        CHECK(repaid >= 0.96);
    });
}

// The roughness blur lost sharp angles such as the cube's corners. The lobe filter's mask is every replaced pixel, so
// its blur crossed the metal cube's edges from one face's reflection into the next. It now takes from each level only
// the pixel's own face on a flat-shaded mirror (decision 0134). The score is the error over a band along the cube's
// vertical edge against the same view without near-mirrors replaced (the path tracer's own glossy reflection, which
// keeps the edge), both settled: mean absolute linear luminance. Measured at 1080p (2026-11-20): 0.00490 and 0.00489
// with it, 0.00605 twice with RealtimeSettings::lobeFilterFacets off (the deliberate breakage). The bound sits between.
TEST_CASE("metal room: the lobe filter keeps the cube's edges" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        static constexpr VkExtent2D kExtent{.width = 1920, .height = 1080};
        static constexpr uint32_t kFrame = 200;
        static constexpr std::array<uint32_t, 4> kEdge{998, 450, 1102, 975};
        renderer::Camera camera = view({-15.4F, 1.5F, 7.9F}, -131.3F, -28.0F);
        camera.verticalFov = 0.7175414F; // the scene camera's, as the app's --camera keeps it
        Scenario scenario = stillView("the metal cube's edge", {"backrooms"}, camera, 6.4F);
        scenario.frames = kFrame + 1;
        renderer::RealtimeSettings unreplaced;
        unreplaced.replaceMaxAlpha = renderer::kReplacementMaxAlpha;
        unreplaced.materialMirrors = false;
        // The yardstick as the bound was set: decision 0166's clip darkens the unreplaced glossy cube by 0.5% at frame
        // 200 (its first moving-cap frames, still decaying), which moved this score without changing either view's
        // error against a 1024-sample reference.
        unreplaced.specularHistoryClip = false;
        const std::vector<std::vector<uint8_t>> traced =
            captureDisplays(gpu, scenario, kExtent, unreplaced, std::array{kFrame});
        renderer::RealtimeSettings settings;
        settings.replaceMaxAlpha = 0.05F;
        const std::vector<std::vector<uint8_t>> filtered =
            captureDisplays(gpu, scenario, kExtent, settings, std::array{kFrame});
        const double error = displayDifference(filtered.front(), traced.front(), kExtent.width, kEdge);
        MESSAGE(std::format("the cube's edge band against the unreplaced view: {:.5f}", error));
        CHECK(error <= 0.0055);
    });
}

namespace {

// The share of a box's pixels (x0, y0, x1, y1) where the display's luma (RGBA8) has a 4-neighbor Laplacian above
// `threshold` levels: sharp edges, which the lobe filter's blur should have softened on a near-mirror.
double edgeShare(std::span<const uint8_t> display, uint32_t width, std::array<uint32_t, 4> box, double threshold) {
    const auto luma = [&](uint32_t x, uint32_t y) {
        const size_t i = (size_t{y} * width + x) * 4;
        return (0.299 * display[i]) + (0.587 * display[i + 1]) + (0.114 * display[i + 2]);
    };
    size_t edges = 0;
    size_t count = 0;
    for (uint32_t y = box[1] + 1; y + 1 < box[3]; ++y) {
        for (uint32_t x = box[0] + 1; x + 1 < box[2]; ++x) {
            const double laplacian =
                (4.0 * luma(x, y)) - luma(x - 1, y) - luma(x + 1, y) - luma(x, y - 1) - luma(x, y + 1);
            edges += std::abs(laplacian) > threshold ? 1 : 0;
            ++count;
        }
    }
    return count > 0 ? static_cast<double>(edges) / static_cast<double>(count) : 0.0;
}

} // namespace

// On the subdivided Suzanne the replaced reflections broke into triangle-shaped shards. The lobe filter's width came
// from each triangle's own curvature fit, constant over it and noisy from one to the next; mirrors now bend by
// per-vertex tensors blended at the hit, and the filter holds each lobe to a fold's reach, where a focus line's spike
// drew highlights into thin contours (decision 0158). Both leave sharp edges inside a reflection the reference shows as
// haze, so the score is the share of strong-edge pixels (|Laplacian| over 24 levels) over four of Suzanne's crops at
// the recorded camera, settled. The bound is relative to the same view with both switches off (the deliberate
// breakage), so a scene change moves both. Measured at 1080p (2026-11-30, repeatable to the digit): 0.1109 with both,
// 0.1390 with both off; the bound, 0.85 of the latter, sits between.
TEST_CASE("metal room: Suzanne's reflections blur smoothly across her triangles" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        static constexpr VkExtent2D kExtent{.width = 1920, .height = 1080};
        static constexpr uint32_t kFrame = 200;
        static constexpr double kThreshold = 24.0;
        // The brow, an eye, the snout and an ear at 1080p.
        static constexpr std::array<std::array<uint32_t, 4>, 4> kCrops{{
            {937, 112, 1297, 360},
            {637, 225, 997, 472},
            {660, 480, 1020, 727},
            {1275, 435, 1635, 682},
        }};
        Scenario scenario = stillView("Suzanne up close", {"backrooms"}, suzanneCamera(0.0F), 6.19F);
        scenario.frames = kFrame + 1;
        renderer::RealtimeSettings settings;
        settings.replaceMaxAlpha = 0.05F;
        renderer::RealtimeSettings perTriangle = settings;
        perTriangle.vertexCurvature = false;
        perTriangle.lobeFilterFoldBound = false;
        const std::vector<std::vector<uint8_t>> smooth =
            captureDisplays(gpu, scenario, kExtent, settings, std::array{kFrame});
        const std::vector<std::vector<uint8_t>> stepped =
            captureDisplays(gpu, scenario, kExtent, perTriangle, std::array{kFrame});
        double now = 0.0;
        double before = 0.0;
        for (const std::array<uint32_t, 4>& crop : kCrops) {
            now += edgeShare(smooth.front(), kExtent.width, crop, kThreshold) / kCrops.size();
            before += edgeShare(stepped.front(), kExtent.width, crop, kThreshold) / kCrops.size();
        }
        MESSAGE(std::format("strong-edge share over Suzanne's crops: {:.4f}, per-triangle {:.4f}", now, before));
        CHECK(now <= 0.85 * before);
    });
}

namespace {

// How strongly a display (RGBA8, sRGB-encoded) repeats at a 2-pixel period in its worst 64 x 64 tile: each pixel's
// excess over its 8 neighbors' median (bright isolated pixels), then that excess's autocorrelation at lag 2 against the
// mean of lags 1 and 3 (along x, y and the diagonal). A lattice of single bright pixels at a stride of 2 reads high;
// noise and edges read near 1. Tiles with almost no excess are skipped.
double worstLatticeTile(std::span<const uint8_t> display, VkExtent2D extent) {
    static constexpr uint32_t kTile = 64;
    static constexpr double kMinExcess = 0.3; // display levels, a tile's mean
    const uint32_t width = extent.width;
    const uint32_t height = extent.height;
    std::vector<double> luma(size_t{width} * height);
    for (size_t i = 0; i < luma.size(); ++i) {
        luma[i] = (0.299 * display[i * 4]) + (0.587 * display[(i * 4) + 1]) + (0.114 * display[(i * 4) + 2]);
    }
    std::vector<double> excess(luma.size(), 0.0);
    std::array<double, 8> around{};
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            size_t n = 0;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    if (dx == 0 && dy == 0) {
                        continue;
                    }
                    const uint32_t tx = static_cast<uint32_t>(std::clamp(static_cast<int>(x) + dx, 0, int(width) - 1));
                    const uint32_t ty = static_cast<uint32_t>(std::clamp(static_cast<int>(y) + dy, 0, int(height) - 1));
                    around[n++] = luma[(size_t{ty} * width) + tx];
                }
            }
            std::ranges::sort(around);
            const double median = 0.5 * (around[3] + around[4]);
            excess[(size_t{y} * width) + x] = std::max(luma[(size_t{y} * width) + x] - median, 0.0);
        }
    }
    double worst = 0.0;
    for (uint32_t ty = 0; ty + kTile <= height; ty += kTile) {
        for (uint32_t tx = 0; tx + kTile <= width; tx += kTile) {
            const auto at = [&](uint32_t x, uint32_t y) {
                return excess[(size_t{ty + y} * width) + tx + x];
            };
            double mean = 0.0;
            for (uint32_t y = 0; y < kTile; ++y) {
                for (uint32_t x = 0; x < kTile; ++x) {
                    mean += at(x, y);
                }
            }
            if (mean / (kTile * kTile) < kMinExcess) {
                continue;
            }
            const auto lag = [&](uint32_t step) {
                double sum = 0.0;
                for (uint32_t y = 0; y + step < kTile; ++y) {
                    for (uint32_t x = 0; x + step < kTile; ++x) {
                        sum += at(x, y) * (at(x + step, y) + at(x, y + step) + at(x + step, y + step));
                    }
                }
                return sum / (3.0 * (kTile - step) * (kTile - step));
            };
            worst = std::max(worst, lag(2) / ((0.5 * (lag(1) + lag(3))) + 1e-9));
        }
    }
    return worst;
}

} // namespace

// A dither-like grid showed on the metal when walking toward it, the same with post's dither on or off, and only on the
// metal. Owner: the history fix's gather (decision 0078). Through Suzanne, a convex mirror, the reflection is minified,
// so its 5 x 5 taps at a stride of several pixels reached far across the reflected walls, past the plane stop, and
// copied the reflected highlights into a lattice at the stride. The stride now shrinks by the pixel's footprint scale
// (decision 0138). The recorded approach (1.3 cm a frame), the score at its 9th moving frame at native 1440p
// (worstLatticeTile). Measured (2026-11-21): 2.086 and 2.087 with it, 3.310 with
// RealtimeSettings::historyFixMinification off (the deliberate breakage). The bound sits between.
TEST_CASE("metal room: no lattice on Suzanne when walking toward her" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        static constexpr VkExtent2D kExtent{.width = 2560, .height = 1440};
        static constexpr uint32_t kStill = 4;
        static constexpr uint32_t kMoving = 13;
        static constexpr uint32_t kFrame = kStill + 9;
        const Scenario approach{
            .name = "walking toward Suzanne",
            .packages = {"backrooms"},
            .frames = kFrame + 1,
            .camera =
                [](uint32_t frame) {
                    const float t = static_cast<float>(std::min(frame > kStill ? frame - kStill : 0U, kMoving)) /
                                    static_cast<float>(kMoving);
                    renderer::Camera camera =
                        view({-14.69F + (0.16F * t), 0.59F - (0.01F * t), 7.20F - (0.01F * t)}, 274.1F, -4.3F);
                    camera.verticalFov = 0.7175414F; // the scene camera's, as the app's --camera keeps it
                    return camera;
                },
            .ev100 = 7.06F,
        };
        const double score =
            worstLatticeTile(captureDisplays(gpu, approach, kExtent, {}, std::array{kFrame}).front(), kExtent);
        MESSAGE(std::format("the worst tile's lattice score: {:.3f}", score));
        CHECK(score <= 2.6);
    });
}

TEST_CASE("flicker on a still view stays within its measured bounds: sponza courtyard" * doctest::skip()) {
    checkFlicker(0);
}

TEST_CASE("flicker on a still view stays within its measured bounds: sponza gallery" * doctest::skip()) {
    checkFlicker(1);
}

TEST_CASE("flicker on a still view stays within its measured bounds: sponza roof" * doctest::skip()) {
    checkFlicker(2);
}

TEST_CASE("flicker on a still view stays within its measured bounds: cornell_box" * doctest::skip()) {
    checkFlicker(3);
}

TEST_CASE("flicker on a still view stays within its measured bounds: light_groups" * doctest::skip()) {
    checkFlicker(4);
}

TEST_CASE("flicker on a still view stays within its measured bounds: mirror_corridor" * doctest::skip()) {
    checkFlicker(5);
}

TEST_CASE("flicker on a still view stays within its measured bounds: glossy_floor" * doctest::skip()) {
    checkFlicker(6);
}

TEST_CASE("flicker on a still view stays within its measured bounds: thin_pole" * doctest::skip()) {
    checkFlicker(7);
}

// A measurement, not a check (run it by name, in release): the flicker test's views with the defaults (the jitter and
// the final resolve, on since M8 step 8c), the jitter without the resolve (what the resolve removes), and the pixel
// centers without it (before step 8). VCPT_DUMP_DIR writes each variant's flicker map and last frame.
TEST_CASE("flicker on still views by variant (measurement)" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        renderer::RealtimeSettings jittered;
        jittered.resolve = false;
        renderer::RealtimeSettings centers = jittered;
        centers.jitter = false;
        const std::array variants = {std::pair{renderer::RealtimeSettings{}, "defaults"},
                                     std::pair{jittered, "jitter, no resolve"},
                                     std::pair{centers, "pixel centers, no resolve"}};
        for (const Scenario& scenario : flickerViews()) {
            for (const auto& [settings, name] : variants) {
                const Flicker flicker =
                    measureFlicker(gpu, scenario, suiteExtent(), settings, kFlickerWarmup, 120, name);
                MESSAGE(std::format("{}, {}: flicker over 120 still frames: mean {:.5f}, p99 {:.4f}, max {:.3f}",
                                    scenario.name, name, flicker.mean, flicker.p99, flicker.max));
            }
        }
    });
}

// A measurement, not a check (run it by name, in release): what flickers at the recorded roof camera, where the
// defaults flickered more than the pixel centers without a resolve (decision 0094): the defaults after 30 and 200 still
// frames, and without the resolve's still-scene accumulation, its Karis weights, or the denoiser's still-scene
// accumulation.
TEST_CASE("flicker at the recorded roof camera (measurement)" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        const Scenario roof = flickerViews()[2];
        const auto with = [](auto change) {
            renderer::RealtimeSettings settings;
            change(settings);
            return settings;
        };
        const std::array variants = {
            std::tuple{with([](renderer::RealtimeSettings&) {}), 30U, "defaults"},
            std::tuple{with([](renderer::RealtimeSettings&) {}), 200U, "defaults after 200 frames"},
            std::tuple{with([](renderer::RealtimeSettings& s) { s.resolveStillAccumulation = false; }), 30U,
                       "no resolve still accumulation"},
            std::tuple{with([](renderer::RealtimeSettings& s) { s.resolveKarisWeights = false; }), 30U,
                       "no Karis weights"},
            std::tuple{with([](renderer::RealtimeSettings& s) { s.stillAccumulation = false; }), 30U,
                       "no denoiser still accumulation"},
            std::tuple{with([](renderer::RealtimeSettings& s) { s.resolve = false; }), 200U,
                       "jitter, no resolve, after 200 frames"},
            std::tuple{with([](renderer::RealtimeSettings& s) {
                           s.resolve = false;
                           s.jitter = false;
                       }),
                       200U, "pixel centers, no resolve, after 200 frames"}};
        for (const auto& [settings, warmup, name] : variants) {
            const Flicker flicker = measureFlicker(gpu, roof, suiteExtent(), settings, warmup, 120, name);
            MESSAGE(std::format("{}: flicker over 120 still frames: mean {:.5f}, p99 {:.4f}, max {:.3f}", name,
                                flicker.mean, flicker.p99, flicker.max));
        }
    });
}

TEST_CASE("the ghosting suite's measures: sampled frames, revealed ages and settling") {
    Scenario scenario{.name = "measures", .frames = 100};
    scenario.events.push_back({.frame = 40, .name = "event"});
    const std::vector<uint32_t> sampled = sampledFrames(scenario);
    const std::vector<uint32_t> expected = {0, 1, 2, 4, 8, 16, 30, 32, 38, 39, 40, 41, 42, 44, 48, 56, 60, 72, 90, 99};
    CHECK(sampled == expected);

    // A 4 x 1 image: pixel 0 rejected, pixel 1 from last frame's pixel 1, pixel 2 from pixel 3, pixel 3 from pixel 0.
    constexpr VkExtent2D kExtent{.width = 4, .height = 1};
    const auto packed = [](uint32_t x) {
        return 0x80000000U | x;
    };
    const std::vector<uint8_t> previous = {5, 7, 254, 255};
    const std::vector<uint8_t> ages =
        advanceAges(previous, std::vector<uint32_t>{0, packed(1), packed(3), packed(0)}, kExtent);
    CHECK(ages == std::vector<uint8_t>{0, 8, 255, 6});
    CHECK(advanceAges({}, std::vector<uint32_t>{packed(1), packed(1), 0, 0}, kExtent) ==
          std::vector<uint8_t>{0, 0, 0, 0}); // the first frame has no history

    // Settling: steady 0.05 before the event, back within 10% four frames after it.
    std::vector<FrameError> errors;
    errors.reserve(sampled.size());
    for (const uint32_t frame : sampled) {
        double mean = 0.05;
        if (frame >= 40 && frame < 44) {
            mean = 0.2;
        }
        errors.push_back({.frame = frame, .mean = mean});
    }
    const std::vector<Settling> settling = settlingTimes(scenario, errors);
    REQUIRE(settling.size() == 1);
    REQUIRE(settling.front().frames.has_value());
    CHECK(*settling.front().frames == 4);
    CHECK(!settling.front().interrupted);

    // A second event at 42, before the error is back: the first event's search stops there, interrupted.
    scenario.events.push_back({.frame = 42, .name = "second"});
    const std::vector<Settling> interrupted = settlingTimes(scenario, errors);
    REQUIRE(interrupted.size() == 2);
    CHECK(!interrupted.front().frames.has_value());
    CHECK(interrupted.front().interrupted);
}

TEST_CASE("the ghosting suite's measures: FLIP of a display against itself and against a changed one") {
    constexpr VkExtent2D kExtent{.width = 64, .height = 32};
    std::vector<uint8_t> display(size_t{kExtent.width} * kExtent.height * 4);
    for (size_t i = 0; i < display.size(); ++i) {
        display[i] = static_cast<uint8_t>((i * 37) % 251);
    }
    const std::vector<uint8_t> ages(size_t{kExtent.width} * kExtent.height, 40);
    const FrameError same = compareDisplays(display, display, ages, kExtent, 0);
    CHECK(same.mean == 0.0);
    CHECK(same.badShare == 0.0);
    CHECK(same.settledPixels == size_t{kExtent.width} * kExtent.height);

    // The left half revealed this frame and wrong (black); the right half settled and right.
    std::vector<uint8_t> test = display;
    std::vector<uint8_t> revealed = ages;
    for (uint32_t y = 0; y < kExtent.height; ++y) {
        for (uint32_t x = 0; x < kExtent.width / 2; ++x) {
            const size_t i = size_t{y} * kExtent.width + x;
            revealed[i] = 0;
            test[i * 4] = test[i * 4 + 1] = test[i * 4 + 2] = 0;
        }
    }
    const FrameError changed = compareDisplays(test, display, revealed, kExtent, 0);
    CHECK(changed.trailPixels[0] == size_t{kExtent.width} * kExtent.height / 2);
    CHECK(changed.trail[0] > 0.1);
    CHECK(changed.settled < changed.trail[0]);
}

TEST_CASE("the ghosting suite's measures: references round-trip through half-float EXR") {
    const std::filesystem::path path = std::filesystem::temp_directory_path() / "vcpt-ghosting-roundtrip.exr";
    std::vector<float4> pixels(size_t{16} * 8);
    for (size_t i = 0; i < pixels.size(); ++i) {
        pixels[i] = float4{static_cast<float>(i) * 0.25F, 0.001F * static_cast<float>(i), 1000.0F, 1.0F};
    }
    const std::array layers = {renderer::ExrLayer{.name = "", .pixels = pixels}};
    test::requireOk(renderer::writeExr(path, 16, 8, layers, renderer::ExrPrecision::Half));
    const renderer::ExrImage image = test::requireOk(renderer::readExr(path));
    std::filesystem::remove(path);
    REQUIRE(image.width == 16);
    REQUIRE(image.layers.size() == 1);
    for (size_t i = 0; i < pixels.size(); ++i) {
        for (int c = 0; c < 3; ++c) {
            // Half precision: 11 significant bits.
            CHECK(image.layers.front().pixels[i][c] == doctest::Approx(pixels[i][c]).epsilon(1e-3).scale(1e-4));
        }
    }
}

// A measurement, not a check (run it by name, in release; VCPT_DUMP_DIR writes the sampled frames): the footprint
// quality (core.Reprojection's footprintQuality) on and off, rising off a floor in corner_room and in lit Sponza's
// courtyard, and strafing past corner_room's corner.
TEST_CASE("ghosting: the footprint quality (measurement)" * doctest::skip()) {
    renderer::RealtimeSettings off;
    off.footprintQuality = false;
    const std::array variants = {std::pair{renderer::RealtimeSettings{}, "footprint quality"},
                                 std::pair{off, "no footprint quality"}};
    for (const Scenario& scenario : {floorRise(), sponzaFloorRise(), cornerStrafe()}) {
        for (const auto& [settings, name] : variants) {
            MESSAGE(std::string(name));
            runScenario(scenario, settings, name);
        }
    }
}

// A measurement, not a check (run it by name, in release; VCPT_DUMP_DIR writes the sampled frames): the gold trim's
// ghosting while strafing past the courtyard's banners, without the final resolve, with it, and with it but without
// clipping, without the denoiser's specular virtual motion, or without its accumulation; and the resolve's motion
// share, with and without edges keeping their history, on the courtyard pan and the thin pole (edges stayed a little
// aliased in motion).
TEST_CASE("ghosting: the gold trim and the resolve in motion (measurement)" * doctest::skip()) {
    const auto resolve = [](auto change) {
        renderer::RealtimeSettings settings;
        settings.jitter = true;
        settings.resolve = true;
        change(settings);
        return settings;
    };
    const std::array trimVariants = {
        std::pair{renderer::RealtimeSettings{}, "no resolve"},
        std::pair{resolve([](renderer::RealtimeSettings&) {}), "resolve"},
        std::pair{resolve([](renderer::RealtimeSettings& s) { s.resolveClip = false; }), "resolve without clipping"},
        std::pair{resolve([](renderer::RealtimeSettings& s) { s.specularVirtualMotion = false; }),
                  "resolve without specular virtual motion"},
        std::pair{resolve([](renderer::RealtimeSettings& s) { s.temporalAccumulation = false; }),
                  "resolve without denoiser accumulation"}};
    for (const auto& [settings, name] : trimVariants) {
        MESSAGE(std::string(name));
        runScenario(bannerStrafe(), settings, name);
    }
    const std::array shareVariants = {
        std::pair{resolve([](renderer::RealtimeSettings&) {}), "motion share 0.5, edges keep their history"},
        std::pair{resolve([](renderer::RealtimeSettings& s) { s.resolveEdgeHistory = false; }), "motion share 0.5"},
        std::pair{resolve([](renderer::RealtimeSettings& s) { s.resolveMotionShare = 0.25F; }), "motion share 0.25"},
        std::pair{resolve([](renderer::RealtimeSettings& s) { s.resolveMotionPixels = 0.0F; }), "no motion share"}};
    for (const Scenario& scenario : {courtyardPan(), thinPole()}) {
        for (const auto& [settings, name] : shareVariants) {
            MESSAGE(std::string(name));
            runScenario(scenario, settings, name);
        }
    }
}

// A measurement, not a check (run it by name, in release; VCPT_DUMP_DIR writes each variant's flicker map and last
// frame): the still shimmer at the recorded gallery view, by layer, over four cycles of the jitter.
TEST_CASE("ghosting: the shimmer at the recorded gallery view (measurement)" * doctest::skip()) {
    const auto with = [](auto change) {
        renderer::RealtimeSettings settings;
        settings.jitter = true;
        settings.resolve = true;
        change(settings);
        return settings;
    };
    const std::array variants = {
        std::pair{renderer::RealtimeSettings{}, "pixel centers, no resolve"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.resolve = false; }), "jitter, no resolve"},
        std::pair{with([](renderer::RealtimeSettings&) {}), "jitter and resolve"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.resolveStillAccumulation = false; }),
                  "resolve without still-scene accumulation"},
        std::pair{with([](renderer::RealtimeSettings& s) {
                      s.resolveStillAccumulation = false;
                      s.resolveHistoryCap = 32;
                  }),
                  "resolve capped at 32, without still-scene accumulation"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.resolveClip = false; }), "resolve without clipping"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.resolveKarisWeights = false; }),
                  "resolve without Karis weights"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.resolveCatmullRom = false; }), "resolve, bilinear"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.primaryTextureFiltering = false; }),
                  "resolve, no primary texture filtering"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.denoise = false; }), "resolve, no denoiser"}};
    runGpuTest([&](GpuContext& gpu) {
        for (const auto& [settings, name] : variants) {
            const Flicker flicker = measureFlicker(gpu, galleryView(), suiteExtent(), settings, 32, 64, name);
            MESSAGE(std::format("{}: flicker over 64 still frames: mean {:.5f}, p99 {:.4f}, max {:.3f}", name,
                                flicker.mean, flicker.p99, flicker.max));
        }
    });
}

namespace {

// The baseline settings (the jitter and the resolve), then each temporal layer off in turn: what the gallery
// measurements compare to find a motion artifact's owner.
auto temporalLayerVariants() {
    const auto with = [](auto change) {
        renderer::RealtimeSettings settings;
        settings.jitter = true;
        settings.resolve = true;
        change(settings);
        return settings;
    };
    return std::array{
        std::pair{with([](renderer::RealtimeSettings&) {}), "jitter and resolve"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.footprintQuality = false; }), "no footprint quality"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.resolve = false; }), "no resolve"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.temporalAccumulation = false; }),
                  "no denoiser accumulation"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.historyFixFrames = 0; }), "no history fix"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.spatialFilterIterations = 0; }), "no spatial filter"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.temporalReuse = false; }), "no ReSTIR DI temporal"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.restirGiTemporalReuse = false; }),
                  "no ReSTIR GI temporal"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.specularConfidenceCaps = false; }),
                  "no specular confidence caps"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.specularHistoryClip = false; }),
                  "no specular history clip"},
        std::pair{with([](renderer::RealtimeSettings& s) {
                      s.temporalAccumulation = false;
                      s.temporalReuse = false;
                      s.restirGiTemporalReuse = false;
                      s.resolve = false;
                  }),
                  "no temporal reuse"}};
}

} // namespace

// A measurement, not a check (run it by name, in release; VCPT_DUMP_DIR writes the sampled frames): the recorded strafe
// past the upper gallery's pillars with the baseline settings (the jitter and the resolve), then with each temporal
// layer off.
TEST_CASE("ghosting: the recorded strafe past the gallery's pillars (measurement)" * doctest::skip()) {
    const auto variants = temporalLayerVariants();
    for (const auto& [settings, name] : variants) {
        MESSAGE(std::string(name));
        runScenario(galleryStrafe(), settings, name);
    }
}

// A measurement, not a check (run it by name, in release; VCPT_DUMP_DIR writes the sampled frames): the recorded
// vertical moves through the gallery floor, up and down, with the baseline settings and with each temporal layer off.
TEST_CASE("ghosting: the recorded moves through the gallery floor (measurement)" * doctest::skip()) {
    const auto variants = temporalLayerVariants();
    for (const bool up : {true, false}) {
        for (const auto& [settings, name] : variants) {
            MESSAGE(std::string(name));
            runScenario(slabCrossing(up), settings, name);
        }
    }
}

namespace {

// The recorded vertical move between lit Sponza's upper gallery and the ground floor (2026-10-26: light stretched over
// surfaces), `--camera -10.21,4.42,3.18,-90.5,-1.1` to `-10.21,2.43,3.18,-90.5,-1.1` or back, at a constant
// `metersPerFrame` with an abrupt stop: 60 still frames to settle, the move, then 240 still frames. The app ran at
// about 20 frames a second, so 25 cm a frame is the app's 5 m/s there (the design notes).
constexpr float kDropLength = 1.99F;

uint32_t dropFrames(float metersPerFrame) {
    return static_cast<uint32_t>(std::ceil(kDropLength / metersPerFrame));
}

Scenario recordedDrop(bool down, float metersPerFrame) {
    constexpr uint32_t kSettle = 60;
    const uint32_t moving = dropFrames(metersPerFrame);
    const auto nothing = [](scene::GpuScene&) {
    };
    return {.name = std::format("the recorded {} between the gallery and the ground floor, {:.0f} cm a frame",
                                down ? "drop" : "rise", 100.0F * metersPerFrame),
            .packages = {"sponza", "sponza_lights"},
            .frames = kSettle + moving + 240,
            .camera =
                [down, metersPerFrame](uint32_t frame) {
                    const float travelled =
                        frame <= kSettle ? 0.0F
                                         : std::min(static_cast<float>(frame - kSettle) * metersPerFrame, kDropLength);
                    const float y = down ? 4.42F - travelled : 2.43F + travelled;
                    return view({-10.21F, y, 3.18F}, -90.5F, -1.1F);
                },
            // No change to the scene: they only sample the frames around the move's start and its stop.
            .events = {{.frame = kSettle, .name = "the move starts", .apply = nothing},
                       {.frame = kSettle + moving, .name = "the camera stops", .apply = nothing}},
            .ev100 = 3.5F, // between the two ends' auto-exposure (3.57 above, 3.38 below)
            .referenceSamples = 1024};
}

// The share of 8 x 8 blocks whose mean displayed luma (8-bit, sRGB-encoded) is more than 8 levels above the same
// block's in `settled` (decision 0088's measure of what a move leaves behind), and the mean excess over all blocks.
struct Lingering {
    double share = 0.0;
    double excess = 0.0;
};

Lingering lingering(std::span<const uint8_t> display, std::span<const uint8_t> settled, VkExtent2D extent) {
    const uint32_t bx = extent.width / 8;
    const uint32_t by = extent.height / 8;
    uint64_t brighter = 0;
    double excess = 0.0;
    for (uint32_t y = 0; y < by; ++y) {
        for (uint32_t x = 0; x < bx; ++x) {
            double a = 0.0;
            double b = 0.0;
            for (uint32_t j = 0; j < 8; ++j) {
                for (uint32_t i = 0; i < 8; ++i) {
                    const size_t p = ((size_t{(y * 8) + j} * extent.width) + size_t{(x * 8) + i}) * 4;
                    a += (0.2126 * display[p]) + (0.7152 * display[p + 1]) + (0.0722 * display[p + 2]);
                    b += (0.2126 * settled[p]) + (0.7152 * settled[p + 1]) + (0.0722 * settled[p + 2]);
                }
            }
            const double d = (a - b) / 64.0;
            brighter += d > 8.0 ? 1 : 0;
            excess += std::max(d, 0.0);
        }
    }
    const auto blocks = static_cast<double>(uint64_t{bx} * by);
    return {.share = static_cast<double>(brighter) / blocks, .excess = excess / blocks};
}

} // namespace

namespace {

// The recorded strafe past the upper gallery's near pillar (2026-10-26: the pillar's revealed side face smooth and
// blotchy with dark smears within a second of being revealed), at 14 frames a second and 4.64 m/s: 33 cm a frame along
// +z for 1 m to `--camera -9.98,5.18,1.70,270.2,-1.4`, after 60 settled frames, then still.
Scenario recordedPillarStrafe() {
    constexpr uint32_t kSettle = 60;
    constexpr uint32_t kMoving = 3;
    const auto nothing = [](scene::GpuScene&) {
    };
    return {.name = "the recorded strafe revealing the gallery pillar's face",
            .packages = {"sponza", "sponza_lights"},
            .frames = kSettle + kMoving + 60,
            .camera =
                [](uint32_t frame) {
                    const float t = frame <= kSettle ? 0.0F : std::min(static_cast<float>(frame - kSettle), 3.0F);
                    return view({-9.98F, 5.18F, 0.70F + (t / 3.0F)}, 270.2F, -1.4F);
                },
            .events = {{.frame = kSettle, .name = "the strafe starts", .apply = nothing},
                       {.frame = kSettle + kMoving, .name = "the camera stops", .apply = nothing}},
            .ev100 = 4.15F, // the gallery's auto-exposure (galleryView)
            .referenceSamples = 1024};
}

} // namespace

namespace {

// A camera path recorded in the app (decision 0095: the UI's "record camera path", F8 and F9), replayed frame by frame
// against references: its marked frames are events, so the suite samples 2 frames before each and 0 to 32 after. At one
// fixed exposure, the path's mean.
Scenario recordedPath(const std::filesystem::path& file) {
    const renderer::CameraPath path = test::requireOk(renderer::readCameraPath(file));
    REQUIRE(!path.frames.empty());
    double ev100 = 0.0;
    std::vector<Event> events;
    for (size_t i = 0; i < path.frames.size(); ++i) {
        ev100 += path.frames[i].ev100 / static_cast<double>(path.frames.size());
        if (path.frames[i].marked) {
            events.push_back({.frame = static_cast<uint32_t>(i),
                              .name = std::format("marked frame {}", i),
                              .apply = [](scene::GpuScene&) {
                              }});
        }
    }
    return {.name = std::format("the recorded path {}", file.stem().string()),
            .packages = path.packages,
            .frames = static_cast<uint32_t>(path.frames.size()),
            .camera = [frames = path.frames](
                          uint32_t frame) { return frames[std::min<size_t>(frame, frames.size() - 1)].camera; },
            .events = std::move(events),
            .ev100 = static_cast<float>(ev100),
            .referenceSamples = 1024};
}

} // namespace

// A measurement, not a check (run it by name, in release, with VCPT_CAMERA_PATH naming a recorded path; VCPT_DUMP_DIR
// writes the sampled frames; VCPT_DROP_VARIANT runs one variant by name): the path with the defaults and each temporal
// layer off.
TEST_CASE("ghosting: a recorded camera path (measurement)" * doctest::skip()) {
    const std::optional<std::string> file = environmentVariable("VCPT_CAMERA_PATH");
    REQUIRE_MESSAGE(file.has_value(), "VCPT_CAMERA_PATH names the recorded path (out/recordings/camera-path-*.txt)");
    const Scenario scenario = recordedPath(*file);
    const std::string only = environmentVariable("VCPT_DROP_VARIANT").value_or("");
    for (const auto& [settings, name] : temporalLayerVariants()) {
        if (!only.empty() && name != only) {
            continue;
        }
        MESSAGE(std::string(name));
        runScenario(scenario, settings, name);
    }
}

// A measurement, not a check (run it by name, in release, with VCPT_CAMERA_PATH naming a recorded path; VCPT_DUMP_DIR
// writes the sampled frames; VCPT_DROP_VARIANT runs one variant by name): the path split by component, each with and
// without the spatial filter, so the raw input's sparsity shows (the design notes, approach 5).
TEST_CASE("ghosting: a recorded camera path by component (measurement)" * doctest::skip()) {
    const std::optional<std::string> file = environmentVariable("VCPT_CAMERA_PATH");
    REQUIRE_MESSAGE(file.has_value(), "VCPT_CAMERA_PATH names the recorded path (out/recordings/camera-path-*.txt)");
    const Scenario scenario = recordedPath(*file);
    const std::string only = environmentVariable("VCPT_DROP_VARIANT").value_or("");
    const auto with = [](auto change) {
        renderer::RealtimeSettings settings;
        change(settings);
        return settings;
    };
    const std::array variants = {
        std::pair{with([](renderer::RealtimeSettings&) {}), "defaults"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.spatialFilterIterations = 0; }), "no spatial filter"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.indirectBounces = 0; }), "direct light only"},
        std::pair{with([](renderer::RealtimeSettings& s) {
                      s.indirectBounces = 0;
                      s.spatialFilterIterations = 0;
                  }),
                  "direct light only, no spatial filter"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.restirGi = false; }), "no ReSTIR GI"},
        std::pair{with([](renderer::RealtimeSettings& s) {
                      s.restirGi = false;
                      s.spatialFilterIterations = 0;
                  }),
                  "no ReSTIR GI, no spatial filter"},
        // ReSTIR DI's existing knobs on the direct light's sparsity (each also with the spatial filter off).
        std::pair{with([](renderer::RealtimeSettings& s) { s.lightCandidates = 16; }), "16 light candidates"},
        std::pair{with([](renderer::RealtimeSettings& s) {
                      s.lightCandidates = 16;
                      s.indirectBounces = 0;
                      s.spatialFilterIterations = 0;
                  }),
                  "16 light candidates, direct light only, no spatial filter"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.lightCandidates = 32; }), "32 light candidates"},
        std::pair{with([](renderer::RealtimeSettings& s) {
                      s.lightCandidates = 32;
                      s.indirectBounces = 0;
                      s.spatialFilterIterations = 0;
                  }),
                  "32 light candidates, direct light only, no spatial filter"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.lightGuideShare = 0.9F; }), "light guide share 0.9"},
        std::pair{with([](renderer::RealtimeSettings& s) {
                      s.lightGuideShare = 0.9F;
                      s.indirectBounces = 0;
                      s.spatialFilterIterations = 0;
                  }),
                  "light guide share 0.9, direct light only, no spatial filter"}};
    for (const auto& [settings, name] : variants) {
        if (!only.empty() && name != only) {
            continue;
        }
        MESSAGE(std::string(name));
        runScenario(scenario, settings, name);
    }
}

namespace {

// A camera at `eye` looking at `target`, through view()'s yaw and pitch (yaw 0 looks down -z, pitch up positive).
renderer::Camera lookingFrom(float3 eye, float3 target) {
    const float3 d{target.x - eye.x, target.y - eye.y, target.z - eye.z};
    const float length = std::sqrt((d.x * d.x) + (d.y * d.y) + (d.z * d.z));
    return view(eye, std::atan2(-d.x, -d.z) / kRadiansPerDegree, std::asin(d.y / length) / kRadiansPerDegree);
}

// mirror_room (M8 step 9): the motion heatmap test's pan at a third of its speed (2 cm a frame), the camera looking at
// the far mirror, which shows the room once and, through the side mirror, twice; then still.
Scenario mirrorRoomPan() {
    static constexpr uint32_t kMoving = 60;
    return {.name = "panning past mirror_room's mirrors",
            .packages = {"mirror_room"},
            .frames = kMoving + 61,
            .camera =
                [](uint32_t frame) {
                    const float t = static_cast<float>(std::min(frame, kMoving)) / static_cast<float>(kMoving);
                    return lookingFrom({1.8F - (1.2F * t), 1.6F, -2.2F + (0.4F * t)}, {-0.3F + (0.6F * t), 1.4F, 3.0F});
                },
            .ev100 = 5.4F, // the scene's auto-exposure at the defaults
            .referenceSamples = 1024};
}

// glass_room (M10 step 2): the motion heatmap test's strafe past the glass sphere and cube (1.2 m over 60 frames, 2 cm
// a frame), seen through primary surface replacement's refracted chains, then still.
Scenario glassRoomPan() {
    static constexpr uint32_t kMoving = 60;
    return {.name = "panning past glass_room's glass",
            .packages = {"glass_room"},
            .frames = kMoving + 61,
            .camera =
                [](uint32_t frame) {
                    const float t = static_cast<float>(std::min(frame, kMoving)) / static_cast<float>(kMoving);
                    return lookingFrom({-0.6F + (1.2F * t), 1.4F, -2.2F + (0.3F * t)}, {-0.1F, 1.0F, 1.0F});
                },
            .ev100 = 5.48F, // the scene's auto-exposure at the defaults
            .referenceSamples = 1024};
}

// A still view held for `frames` frames.
Scenario heldStill(Scenario scenario, uint32_t frames) {
    scenario.frames = frames;
    return scenario;
}

} // namespace

// Primary surface replacement's reflections in motion (design note M8, testing: GPU 6, second half): mirror_room's pan
// past its mirrors, against the reference.
TEST_CASE("ghosting: panning past mirrors" * doctest::skip()) {
    checkScenario(mirrorRoomPan());
}

// Smooth glass replaced through in motion (M10 step 2, stage 3's gate): glass_room's strafe, against the reference.
TEST_CASE("ghosting: panning past glass" * doctest::skip()) {
    checkScenario(glassRoomPan());
}

// A measurement, not a check (run it by name, in release; VCPT_DUMP_DIR writes the sampled frames): primary surface
// replacement (M8 step 9c) against the reference, off and on: mirror_room's still view and its pan (GPU 6, second
// half: the reflections' trails), and mirror_corridor's still view (a near-mirror facing a glossy wall).
TEST_CASE("ghosting: primary surface replacement against the reference (measurement)" * doctest::skip()) {
    const auto with = [](auto change) {
        renderer::RealtimeSettings settings;
        settings.primarySurfaceReplacement = true;
        change(settings);
        return settings;
    };
    const std::array scenarios = {
        heldStill(stillView("mirror_room, still", {"mirror_room"}, mirrorRoomPan().camera(0), 5.4F), 121),
        mirrorRoomPan(), heldStill(packageView("mirror_corridor", 6.83F), 121)};
    // VCPT_DROP_VARIANT runs one variant by name, VCPT_SCENARIO the scenarios whose name contains it.
    const std::string only = environmentVariable("VCPT_DROP_VARIANT").value_or("");
    const std::string scenarioFilter = environmentVariable("VCPT_SCENARIO").value_or("");
    const std::array variants = {
        std::pair{with([](renderer::RealtimeSettings& s) { s.primarySurfaceReplacement = false; }), "replacement off"},
        std::pair{with([](renderer::RealtimeSettings&) {}), "replacement on"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.restirGi = false; }), "replacement on, no ReSTIR GI"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.denoise = false; }), "replacement on, no denoiser"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.cacheTermination = false; }),
                  "replacement on, no cache termination"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.fireflyClamp = false; }),
                  "replacement on, no firefly clamp"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.spatialFilterIterations = 0; }),
                  "replacement on, no spatial filter"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.temporalAccumulation = false; }),
                  "replacement on, no denoiser accumulation"}};
    for (const Scenario& scenario : scenarios) {
        if (!scenarioFilter.empty() && scenario.name.find(scenarioFilter) == std::string::npos) {
            continue;
        }
        for (const auto& [settings, name] : variants) {
            if (only.empty() ? std::string_view(name).find(',') != std::string_view::npos : name != only) {
                continue; // the split variants run by name only
            }
            MESSAGE(std::format("{}, {}", scenario.name, name));
            runScenario(scenario, settings, name);
        }
    }
}

// A measurement, not a check (run it by name, in release; VCPT_DUMP_DIR writes the sampled frames): the door opening
// onto a lit room (M8 step 11) with the defaults and each layer that keeps light across frames off (VCPT_DROP_VARIANT
// runs one by name): which of them holds the dark room's light back while the door opens.
TEST_CASE("ghosting: a door opening onto a lit room, layer by layer (measurement)" * doctest::skip()) {
    const auto with = [](auto change) {
        renderer::RealtimeSettings settings;
        change(settings);
        return settings;
    };
    const std::string only = environmentVariable("VCPT_DROP_VARIANT").value_or("");
    const std::array variants = {
        std::pair{with([](renderer::RealtimeSettings&) {}), "defaults"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.cacheTermination = false; }), "no cache termination"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.restirGi = false; }), "no ReSTIR GI"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.temporalReuse = false; }), "no ReSTIR DI temporal"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.temporalAccumulation = false; }),
                  "no denoiser accumulation"},
        std::pair{with([](renderer::RealtimeSettings& s) {
                      s.temporalAccumulation = false;
                      s.temporalReuse = false;
                      s.restirGiTemporalReuse = false;
                      s.resolve = false;
                      s.cacheTermination = false;
                  }),
                  "nothing temporal"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.fireflyClamp = false; }), "no firefly clamp"},
        std::pair{with([](renderer::RealtimeSettings& s) {
                      s.temporalAccumulation = false;
                      s.temporalReuse = false;
                      s.restirGiTemporalReuse = false;
                      s.resolve = false;
                      s.cacheTermination = false;
                      s.fireflyClamp = false;
                  }),
                  "nothing temporal, no firefly clamp"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.occluderInfluence = 0.0F; }), "no occluder records"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.denoiseOccluderHistory = 1; }),
                  "denoiser occluder history 1"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.denoiseOccluderHistory = 2; }),
                  "denoiser occluder history 2"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.resolve = false; }), "no resolve"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.cacheOccluderHistory = 0; }), "cache occluder history 0"},
        std::pair{with([](renderer::RealtimeSettings&) {}), "defaults, slammed"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.occluderFrames = 1; }), "occluder frames 1, slammed"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.occluderFrames = 8; }), "occluder frames 8, slammed"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.occluderFrames = 8; }),
                  "occluder frames 8, part open, held"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.restirGiOccluderHistory = 1000; }),
                  "no ReSTIR GI occluder cap, slammed"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.restirGi = false; }), "no ReSTIR GI, slammed"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.occluderInfluence = 0.0F; }),
                  "no occluder records, slammed"},
        std::pair{with([](renderer::RealtimeSettings&) {}), "defaults, part open"},
        std::pair{with([](renderer::RealtimeSettings&) {}), "defaults, part open, held"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.fireflyClamp = false; }),
                  "no firefly clamp, part open, held"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.occluderInfluence = 0.0F; }),
                  "no occluder records, part open"},
        std::pair{with([](renderer::RealtimeSettings&) {}), "defaults, held"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.antiLagSigmas = 2.0F; }), "anti-lag 2, held"}};
    for (const auto& [settings, name] : variants) {
        if (!only.empty() && name != only) {
            continue;
        }
        MESSAGE(std::string(name));
        Scenario scenario = doorRooms();
        if (std::string_view(name).ends_with("held")) {
            scenario.frames = 301; // the door open from frame 90, held to 300
        }
        if (std::string_view(name).ends_with("slammed")) {
            scenario = doorSlammed();
        }
        if (std::string_view(name).find("part open") != std::string_view::npos) {
            // The door stops a third of the way, at frame 30, and holds there: lag fades, a bias stays. The
            // references' key has the scenario's name, not its animation, so the name differs.
            scenario.name = "a door stopping part open";
            scenario.animate = [](scene::GpuScene& scene, uint32_t frame) {
                scene.setAnimation(scene.packages().front(),
                                   {.clip = 0, .time = std::min(static_cast<float>(frame) / 60.0F, 0.5F)});
            };
        }
        runScenario(scenario, settings, name);
    }
}

// A measurement, not a check (run it by name, in release): what occluder records (decision 0097) cost in noise. The
// fan's blades repeat every 15 frames and the figure's wave every 30, so a frame and the one a period later show the
// same pose: their mean absolute difference in displayed luminance (linear) is noise, plus the jitter's phase, the
// same in every variant. Without the records, and with the denoiser's cap near moving geometry at 4 and at 1 frame.
TEST_CASE("ghosting: occluder records' noise (measurement)" * doctest::skip()) {
    const auto with = [](auto change) {
        renderer::RealtimeSettings settings;
        change(settings);
        return settings;
    };
    const std::array variants = {
        std::pair{with([](renderer::RealtimeSettings& s) { s.occluderInfluence = 0.0F; }), "no occluder records"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.denoiseOccluderHistory = 4; }), "denoiser cap 4"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.denoiseOccluderHistory = 1; }), "denoiser cap 1"}};
    const auto luminance = [](std::span<const uint8_t> display, size_t pixel) {
        const auto linear = [](uint8_t code) {
            const double c = code / 255.0;
            return c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
        };
        return (0.2126 * linear(display[pixel * 4])) + (0.7152 * linear(display[(pixel * 4) + 1])) +
               (0.0722 * linear(display[(pixel * 4) + 2]));
    };
    runGpuTest([&](GpuContext& gpu) {
        for (const auto& [scenario, period] : {std::pair{spinningFan(), 15U}, std::pair{wavingFigure(), 30U}}) {
            std::vector<uint32_t> frames;
            for (uint32_t frame = 60; frame < scenario.frames; frame += period) {
                frames.push_back(frame);
            }
            for (const auto& [settings, name] : variants) {
                const std::vector<std::vector<uint8_t>> displays =
                    captureDisplays(gpu, scenario, suiteExtent(), settings, frames);
                double sum = 0.0;
                size_t count = 0;
                for (size_t i = 1; i < displays.size(); ++i) {
                    for (size_t pixel = 0; pixel < displays[i].size() / 4; ++pixel) {
                        sum += std::abs(luminance(displays[i], pixel) - luminance(displays[i - 1], pixel));
                        ++count;
                    }
                }
                MESSAGE(std::format("{}, {}: mean |difference| a period apart {:.5f}", scenario.name, name,
                                    count > 0 ? sum / static_cast<double>(count) : 0.0));
            }
        }
    });
}

// A measurement, not a check (run it by name, in release; VCPT_DUMP_DIR writes the sampled frames): decision 0046's
// carried-in question, whether stochastic history selection's scattered copies show as clumps once denoised, on the
// recorded strafe along the upper gallery with stochastic (the default) and nearest selection.
TEST_CASE("ghosting: stochastic history selection after the denoiser (measurement)" * doctest::skip()) {
    renderer::RealtimeSettings nearest;
    nearest.historySelection = renderer::HistorySelection::Nearest;
    for (const auto& [settings, name] :
         std::array{std::pair{renderer::RealtimeSettings{}, "stochastic"}, std::pair{nearest, "nearest"}}) {
        MESSAGE(std::string(name));
        runScenario(galleryStrafe(), settings, name);
    }
}

// A measurement, not a check (run it by name, in release; VCPT_DUMP_DIR writes the sampled frames): the recorded strafe
// revealing the gallery pillar's face, with the defaults and each temporal layer off.
TEST_CASE("ghosting: the recorded strafe revealing the gallery pillar (measurement)" * doctest::skip()) {
    for (const auto& [settings, name] : temporalLayerVariants()) {
        MESSAGE(std::string(name));
        runScenario(recordedPillarStrafe(), settings, name);
    }
}

// A measurement, not a check (run it by name, in release; VCPT_DUMP_DIR writes the sampled frames): the recorded drop
// and rise between the gallery and the ground floor at the recorded speed (25 cm a frame at 20 frames a second),
// against references, with the defaults, anti-lag at 2 (as recorded), each temporal layer off, and the denoiser's
// still-scene accumulation off (VCPT_DROP_VARIANT runs one by name).
TEST_CASE("ghosting: the recorded drop between the gallery and the ground floor (measurement)" * doctest::skip()) {
    const auto with = [](auto change) {
        renderer::RealtimeSettings settings;
        change(settings);
        return settings;
    };
    const std::array variants = {
        std::pair{with([](renderer::RealtimeSettings&) {}), "defaults"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.antiLagSigmas = 2.0F; }), "anti-lag 2"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.temporalAccumulation = false; }),
                  "no denoiser accumulation"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.temporalReuse = false; }), "no ReSTIR DI temporal"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.restirGiTemporalReuse = false; }),
                  "no ReSTIR GI temporal"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.resolve = false; }), "no resolve"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.stillAccumulation = false; }),
                  "no denoiser still accumulation"}};
    const std::string only = environmentVariable("VCPT_DROP_VARIANT").value_or("");
    for (const bool down : {true, false}) {
        for (const auto& [settings, name] : variants) {
            if (!only.empty() && name != only) {
                continue;
            }
            MESSAGE(std::string(name));
            runScenario(recordedDrop(down, 0.25F), settings, name);
        }
    }
}

namespace {

// For each speed, direction and variant (VCPT_DROP_VARIANT runs one by name), the recorded drop or rise's frames after
// the stop against the run's frame 200 after it (lingering()), at 0, 0.25, 0.5, 1, 2 and 3 seconds at 20 frames a
// second.
template <size_t Speeds, size_t Variants>
void printLingering(GpuContext& gpu, const std::array<float, Speeds>& speeds,
                    const std::array<std::pair<renderer::RealtimeSettings, const char*>, Variants>& variants) {
    constexpr std::array kAfter = {0U, 5U, 10U, 20U, 40U, 60U};
    const std::string only = environmentVariable("VCPT_DROP_VARIANT").value_or("");
    for (const float speed : speeds) {
        for (const bool down : {true, false}) {
            const Scenario scenario = recordedDrop(down, speed);
            const uint32_t stop = 60 + dropFrames(speed);
            std::vector<uint32_t> frames;
            frames.reserve(kAfter.size() + 1);
            for (const uint32_t after : kAfter) {
                frames.push_back(stop + after);
            }
            frames.push_back(stop + 200);
            for (const auto& [settings, name] : variants) {
                if (!only.empty() && name != only) {
                    continue;
                }
                const std::vector<std::vector<uint8_t>> displays =
                    captureDisplays(gpu, scenario, suiteExtent(), settings, frames);
                std::string line = std::format("{}, {}:", scenario.name, name);
                for (size_t i = 0; i < kAfter.size(); ++i) {
                    const Lingering l = lingering(displays[i], displays.back(), suiteExtent());
                    line += std::format(" {:.2f} s {:.2f}% ({:.2f})", static_cast<float>(kAfter[i]) / 20.0F,
                                        100.0 * l.share, l.excess);
                }
                MESSAGE(line);
            }
        }
    }
}

} // namespace

// A measurement, not a check (run it by name, in release): what the recorded drop and rise leave behind once the camera
// stops, by speed (8, 16, 25 and 40 cm a frame) and by component, without references: each frame after the stop against
// the same run's frame 200 after it (lingering()), at 0, 0.25, 0.5, 1, 2 and 3 seconds at 20 frames a second.
TEST_CASE("ghosting: what the recorded drop leaves behind by speed and component (measurement)" * doctest::skip()) {
    const auto with = [](auto change) {
        renderer::RealtimeSettings settings;
        change(settings);
        return settings;
    };
    const std::array variants = {
        std::pair{with([](renderer::RealtimeSettings&) {}), "defaults"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.antiLagSigmas = 2.0F; }), "anti-lag 2"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.indirectBounces = 0; }), "direct light only"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.restirGi = false; }), "no ReSTIR GI"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.temporalReuse = false; }), "no ReSTIR DI temporal"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.restirGiTemporalReuse = false; }),
                  "no ReSTIR GI temporal"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.temporalAccumulation = false; }),
                  "no denoiser accumulation"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.stillAccumulation = false; }),
                  "no denoiser still accumulation"}};
    runGpuTest([&](GpuContext& gpu) { printLingering(gpu, std::array{0.08F, 0.16F, 0.25F, 0.40F}, variants); });
}

// A measurement, not a check (run it by name, in release): why the denoiser's accumulation leaves the recorded
// scenarios further from the reference even 32 still frames after a move (2026-10-23: not lag). The adaptive firefly
// clamp cuts each new sample against the reprojected history's luminance, so a converged history cuts the rare bright
// samples sparse light is made of. Against the baseline settings: the fixed clamp, no clamp, and no accumulation; with
// the brightness column for the bias.
TEST_CASE("ghosting: the firefly clamp under the denoiser's accumulation (measurement)" * doctest::skip()) {
    const auto with = [](auto change) {
        renderer::RealtimeSettings settings;
        settings.jitter = true;
        settings.resolve = true;
        change(settings);
        return settings;
    };
    const std::array variants = {
        std::pair{with([](renderer::RealtimeSettings&) {}), "the baseline settings"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.adaptiveFireflyScale = 0.0F; }),
                  "the fixed firefly clamp"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.fireflyClamp = false; }), "no firefly clamp"},
        std::pair{with([](renderer::RealtimeSettings& s) { s.temporalAccumulation = false; }),
                  "no denoiser accumulation"}};
    for (const Scenario& scenario : {galleryStrafe(), slabCrossing(false), courtyardPan()}) {
        for (const auto& [settings, name] : variants) {
            MESSAGE(std::string(name));
            runScenario(scenario, settings, name);
        }
    }
}

namespace {

// The Backrooms with the troffers its diamond bay's tests were measured on, before decision 0253: each lens a white
// panel, and the light-only quad below it shining from both faces, so the panel is a bright receive-only surface that a
// light sample alone can find. The lens now shows its own light instead, where the faults these tests bring back on
// purpose don't appear.
void litLenses(scene::Package& package) {
    uint32_t quads = 0;
    uint32_t lenses = 0;
    for (scene::Material& material : package.materials) {
        if ((material.flags & VCPT_MATERIAL_LIGHT_ONLY) != 0) {
            CHECK_MESSAGE(material.doubleSided == 0, "an area light's quad shines one way: ", material.name);
            material.doubleSided = 1;
            ++quads;
        }
        if (material.name == "TrofferLightTransparentPlastic") {
            CHECK((material.flags & VCPT_MATERIAL_DISPLAY_ONLY) != 0);
            CHECK((material.flags & VCPT_MATERIAL_RECEIVE_ONLY) != 0);
            material.flags &= ~VCPT_MATERIAL_DISPLAY_ONLY;
            material.emissiveFactor = float3{};
            material.emissionTexture = scene::kNone;
            material.baseColorTexture = scene::kNone;
            material.baseColorFactor = float4{0.9F, 0.9F, 0.9F, 1.0F};
            ++lenses;
        }
    }
    REQUIRE(quads > 0);
    REQUIRE(lenses == 1);
}

} // namespace

// The Backrooms' diamond bay (its glass converged about 20% dark). A cut gem's reflections of lights are sparse and
// bright, shown on a pixel in some frames and not others, and the glass layer's firefly guard cut them both ways: its
// history side, the history at most 8 times this frame's light, cut them on every frame that missed them. It now acts
// only while the history is short (RealtimeSettings::glassLayerFireflyHistoryFrames, decision 0219). The score is the
// diamond's mean display luminance on a settled still view against the guard off, with the guard as it is and with its
// history side always on (the deliberate breakage). Measured at 720p (2026-12-10): 0.9890 on short histories, 0.9750
// always (the region's display luminance, clipped pixels left out; a second run 0.9889 and 0.9743). The bound sits
// between: 0.982 then, 0.9885 since decision 0238 read the layer's history from the pixel's center, which keeps more of
// the light either way (2026-12-19: 0.9922 and 0.9847; with the old read, 0.9889 and 0.9749 again). The gymnasium's new
// layout (2026-12-23) moved the lamps the old view's facets showed, and the two read alike there (0.9996 and 0.9990),
// so the camera looks down at the gem from 1.3 m, where they read 0.9932 and 0.9826. The bound is the same.
TEST_CASE("diamond bay: the glass layer's firefly guard keeps the gem's sparse reflections" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        static constexpr VkExtent2D kExtent{.width = 1280, .height = 720};
        // The cut light is in rare samples: at 120 frames the two read alike (0.9945 and 0.9941 in the app), so the
        // view settles for 600, as glass_levels.py's.
        static constexpr uint32_t kSettled = 600;
        static constexpr std::array<uint32_t, 4> kDiamond{275, 68, 1004, 651};
        renderer::Camera camera = view({-6.3F, 2.1F, 43.1F}, -92.005F, -24.373F);
        camera.verticalFov = 0.7175414F; // the scene camera's, as the app's --camera keeps it
        Scenario settled = stillView("the diamond bay", {"backrooms"}, camera, 7.0F);
        settled.frames = kSettled + 1;
        settled.edit = litLenses;
        const auto capture = [&](float scale, uint32_t historyFrames) {
            renderer::RealtimeSettings settings;
            // The guard alone: decision 0220's light samples at the troffers add bright samples of their own, which
            // the guard's other side cuts (with them: 0.9712 against 0.9652), measured by the sphere's test below.
            settings.glassTreeReceiveOnly = false;
            // And the history these bounds were measured under: by facet (decision 0241) the guard cuts less either
            // way, 0.9961 and 0.9928 (2026-12-19), too close to tell the breakage apart.
            settings.glassLayerFacetKeys = false;
            settings.glassLayerFireflyScale = scale;
            settings.glassLayerFireflyHistoryFrames = historyFrames;
            return captureDisplays(gpu, settled, kExtent, settings, std::array{kSettled}).front();
        };
        const std::vector<uint8_t> unguarded = capture(0.0F, 0);
        std::array<double, 256> decoded{};
        for (uint32_t code = 0; code < 256; ++code) {
            const double encoded = code / 255.0;
            decoded.at(code) = encoded <= 0.04045 ? encoded / 12.92 : std::pow((encoded + 0.055) / 1.055, 2.4);
        }
        const auto luminance = [&](std::span<const uint8_t> display, size_t pixel) {
            return (0.2126 * decoded.at(display[pixel])) + (0.7152 * decoded.at(display[pixel + 1])) +
                   (0.0722 * decoded.at(display[pixel + 2]));
        };
        const auto kept = [&](const std::vector<uint8_t>& guarded) {
            double free = 0.0;
            double sum = 0.0;
            for (uint32_t y = kDiamond[1]; y < kDiamond[3]; ++y) {
                for (uint32_t x = kDiamond[0]; x < kDiamond[2]; ++x) {
                    const size_t pixel = 4 * ((size_t{y} * kExtent.width) + x);
                    if (std::max({unguarded[pixel], unguarded[pixel + 1], unguarded[pixel + 2]}) >= 250) {
                        continue; // clipped: the display can't show what the guard cut there
                    }
                    free += luminance(unguarded, pixel);
                    sum += luminance(guarded, pixel);
                }
            }
            return free > 0.0 ? sum / free : 0.0;
        };
        const renderer::RealtimeSettings defaults;
        const double gated = kept(capture(defaults.glassLayerFireflyScale, defaults.glassLayerFireflyHistoryFrames));
        const double always = kept(capture(defaults.glassLayerFireflyScale, 17)); // past the history's 16 frames
        MESSAGE(std::format("the diamond's light against the guard off: {:.4f} with its history side on short "
                            "histories, {:.4f} always",
                            gated, always));
        CHECK(gated >= 0.9885);
        CHECK(always < 0.9885); // the check tells the two apart
    });
}

// The Backrooms' diamond bay's glass sphere (decision 0220): the ceiling's troffers mirrored in it are receive-only
// models, lit by their light-only quads, so only a light sample at the model brings their light. The glass's leftover
// light read the radiance cache there, which holds none of it: the reflections came back dim or black, the sphere at
// 0.818 of the reference. The score is the sphere's upper half (where the troffers show) on a settled still view, its
// display luminance with the glass replaced against the path through the glass without replacement or the firefly
// clamp (0.946 of the reference there), with the light sample and without it (the deliberate breakage). Measured at
// 720p (2026-12-10): 0.9386 with it, 0.8495 from the cache. The bound sits between.
TEST_CASE("diamond bay: the troffers mirrored in the glass sphere keep their light" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        static constexpr VkExtent2D kExtent{.width = 1280, .height = 720};
        static constexpr uint32_t kSettled = 600;
        renderer::Camera camera = view({-9.0887F, 1.4947F, 41.3291F}, -91.709F, -5.570F);
        camera.verticalFov = 0.7175414F; // the scene camera's, as the app's --camera keeps it
        Scenario settled = stillView("the diamond bay", {"backrooms"}, camera, 7.0F);
        settled.frames = kSettled + 1;
        settled.edit = litLenses;
        const auto capture = [&](const renderer::RealtimeSettings& settings) {
            return captureDisplays(gpu, settled, kExtent, settings, std::array{kSettled}).front();
        };
        renderer::RealtimeSettings unreplaced;
        unreplaced.glassReplacement = false;
        unreplaced.fireflyClamp = false;
        const std::vector<uint8_t> path = capture(unreplaced);
        std::array<double, 256> decoded{};
        for (uint32_t code = 0; code < 256; ++code) {
            const double encoded = code / 255.0;
            decoded.at(code) = encoded <= 0.04045 ? encoded / 12.92 : std::pow((encoded + 0.055) / 1.055, 2.4);
        }
        const auto luminance = [&](std::span<const uint8_t> display, size_t pixel) {
            return (0.2126 * decoded.at(display[pixel])) + (0.7152 * decoded.at(display[pixel + 1])) +
                   (0.0722 * decoded.at(display[pixel + 2]));
        };
        const auto kept = [&](const std::vector<uint8_t>& replaced) {
            double free = 0.0;
            double sum = 0.0;
            for (uint32_t y = 180; y < 275; ++y) {
                for (uint32_t x = 580; x < 770; ++x) {
                    const int dx = static_cast<int>(x) - 675;
                    const int dy = static_cast<int>(y) - 275;
                    if ((dx * dx) + (dy * dy) >= 92 * 92) {
                        continue; // the sphere's upper half, inside its rim
                    }
                    const size_t pixel = 4 * ((size_t{y} * kExtent.width) + x);
                    free += luminance(path, pixel);
                    sum += luminance(replaced, pixel);
                }
            }
            return free > 0.0 ? sum / free : 0.0;
        };
        renderer::RealtimeSettings without;
        without.glassTreeReceiveOnly = false;
        const double sampled = kept(capture({}));
        const double cached = kept(capture(without));
        MESSAGE(std::format("the sphere's upper half against the path without replacement: {:.4f} with the troffers "
                            "light-sampled, {:.4f} from the cache",
                            sampled, cached));
        CHECK(sampled >= 0.90);
        CHECK(cached < 0.90); // the check tells the two apart
    });
}

// The troffers seen inside the bay's glass ball (decision 0221; the camera where they flickered and took seconds to
// settle): the light sample at a fixture's lens picked among all the emitters, and mostly not the lens's own quad, so
// each frame's lens was an all-or-nothing grain only the final resolve's still accumulation averaged. Resampled from 8
// candidates by their unshadowed light, one shadow ray. The score is the share of dark pixels in a box inside the lens,
// one frame before the resolve, with 8 candidates against 1 (the single sample, the deliberate breakage). Measured at
// 720p (2026-12-10): 0.004 with 8, 0.188 with 1 (at 1440p 0.000 and 0.154). The bound sits between.
TEST_CASE("diamond bay: the troffers seen in the glass ball fill in each frame" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        static constexpr VkExtent2D kExtent{.width = 1280, .height = 720};
        static constexpr uint32_t kFrame = 40;
        static constexpr std::array<uint32_t, 4> kLens{537, 214, 557, 226};
        renderer::Camera camera = view({-6.2523F, 1.6503F, 41.6290F}, -87.976F, -7.462F);
        camera.verticalFov = 0.7175414F; // the scene camera's, as the app's --camera keeps it
        Scenario still = stillView("the bay's glass ball", {"backrooms"}, camera, 6.6F);
        still.frames = kFrame + 1;
        still.edit = litLenses;
        const auto darkShare = [&](uint32_t candidates) {
            renderer::RealtimeSettings settings;
            settings.resolve = false;
            settings.glassTreeCandidates = candidates;
            const std::vector<uint8_t> display =
                captureDisplays(gpu, still, kExtent, settings, std::array{kFrame}).front();
            size_t dark = 0;
            size_t pixels = 0;
            double sum = 0.0;
            for (uint32_t y = kLens[1]; y < kLens[3]; ++y) {
                for (uint32_t x = kLens[0]; x < kLens[2]; ++x) {
                    const size_t pixel = 4 * ((size_t{y} * kExtent.width) + x);
                    const uint32_t level = std::max({display[pixel], display[pixel + 1], display[pixel + 2]});
                    dark += level < 150 ? 1 : 0;
                    sum += level;
                    ++pixels;
                }
            }
            MESSAGE(std::format("{} candidates: mean level {:.1f}", candidates, sum / static_cast<double>(pixels)));
            return static_cast<double>(dark) / static_cast<double>(pixels);
        };
        const double resampled = darkShare(8);
        const double single = darkShare(1);
        MESSAGE(
            std::format("the lens's dark pixels one frame before the resolve: {:.3f} from 8 candidates, {:.3f} from "
                        "one sample",
                        resampled, single));
        CHECK(resampled < 0.05);
        CHECK(single >= 0.05); // the check tells the two apart
    });
}
