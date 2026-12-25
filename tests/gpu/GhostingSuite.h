#pragma once

// The ghosting suite's frame (plan: Testing › Ghosting suite, Ghosting references; the design notes, "The ghosting suite"; M8 step 3): scripted, deterministic scenarios with timed events, run in the real-time
// mode and compared frame by frame, as displayed, with converged references of the same frozen frames; the references
// cached outside Git; and the plan's four metrics, with per-pixel figures beside the means (averages hide what a single
// 1440p frame shows).
//
// - Frame error: FLIP between the two displays (GT7 at the scenario's fixed exposure, no dither, both through
//   renderer::Post), its mean, 99th percentile and share of pixels past 0.5.
// - Settling time: sampled frames after an event until the frame error is back near its level before the event.
// - Trail error: the frame error inside pixels revealed 1, 2, 4 and 8 frames ago (by the shared reprojection, ages
//   followed on the host), against pixels with 32 frames of history or more.
// - Flicker: each pixel's temporal standard deviation of displayed luminance over still frames.

#include "GpuContext.h"
#include "core/Math.h"
#include "renderer/RealtimeFrame.h"
#include "renderer/SceneViews.h"
#include "scene/GpuScene.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace vcpt::test::ghosting {

// Something that happens at a frame (a light group switched, a package loaded): applied to the real-time scene and the
// reference's alike, before that frame renders. Events set absolute state, so replaying them in frame order reaches
// the same scene.
struct Event {
    uint32_t frame = 0;
    std::string name;
    std::function<void(scene::GpuScene&)> apply;
};

struct Scenario {
    std::string name;
    std::vector<std::string> packages; // cooked scenes, loaded in order
    uint32_t frames = 0;
    std::function<renderer::Camera(uint32_t frame)> camera;
    std::vector<Event> events; // in frame order
    // State that changes every frame (an animation's time), set before each frame on both sides; may be empty.
    std::function<void(scene::GpuScene&, uint32_t frame)> animate;
    float ev100 = renderer::kNeutralEv100; // the fixed manual exposure both sides are shown at
    uint32_t referenceSamples = 1024;
    // Changes the first package between its file and the GPU, for the real-time frame alone; may be empty. Not for a
    // scenario with stored references: their key doesn't see it.
    std::function<void(scene::Package&)> edit;
};

// The frames a scenario compares with references: the start (0, 1, 2, 4, 8, 16 and 32: frame 0 has no history
// anywhere), around each event (2 before, then 0, 1, 2, 4, 8, 16 and 32 after), every 30th frame, and the last.
std::vector<uint32_t> sampledFrames(const Scenario& scenario);

// Revealed ages: how many frames each pixel's surface has had history, following the shared reprojection
// (core.Reprojection's packed results). A pixel the reprojection rejects is 0; a valid one is its previous pixel's age
// plus 1, up to 255.
std::vector<uint8_t> advanceAges(std::span<const uint8_t> previous, std::span<const uint32_t> reprojection,
                                 VkExtent2D extent);

// One sampled frame's comparison.
struct FrameError {
    uint32_t frame = 0;
    double mean = 0.0;     // mean FLIP
    double p99 = 0.0;      // 99th percentile of the pixels' FLIP
    double badShare = 0.0; // share of pixels with FLIP above 0.5
    // Mean FLIP in pixels revealed 1, 2, 4 and 8 frames ago (age 0, 1, 3 and 7), and their counts.
    std::array<double, 4> trail{};
    std::array<uint64_t, 4> trailPixels{};
    double settled = 0.0; // mean FLIP where the age is 32 or more
    uint64_t settledPixels = 0;
    // The display's mean linear luminance against the reference's, less 1: a bias FLIP doesn't sign.
    double brightness = 0.0;
};

// FLIP between two displays (RGBA8, sRGB-encoded) and the per-pixel figures, with the trail error by `ages`.
// Source: Andersson, Nilsson, Akenine-Möller, Oskarsson, Åström and Fairchild, "FLIP: A Difference Evaluator for
// Alternating Images", HPG 2020 (LDR-FLIP); NVlabs/flip, FLIP::evaluate.
FrameError compareDisplays(std::span<const uint8_t> test, std::span<const uint8_t> reference,
                           std::span<const uint8_t> ages, VkExtent2D extent, uint32_t frame);

// Per event, sampled frames until the frame error comes back within 10% (and 0.005) of its median over the sampled
// frames in the 30 before the event (frame 32 on: the start has no history); nullopt if it never does within the
// scenario, or if no sampled frame gives the level (an event before frame 33). The search stops at the next event;
// `interrupted` says it came before the error settled.
struct Settling {
    std::string event;
    std::optional<uint32_t> frames;
    bool interrupted = false;
};
std::vector<Settling> settlingTimes(const Scenario& scenario, std::span<const FrameError> errors);

struct Report {
    std::vector<FrameError> frames;
    std::vector<Settling> settling;
    uint32_t referencesRendered = 0; // the rest came from the cache
};

// An environment variable's value, if it is set and not empty (GpuContext.h).
using test::environmentVariable;

// Where references are cached: VCPT_GHOSTING_CACHE if set, else out/ghosting-cache under the source tree.
std::filesystem::path cacheDirectory();

// Runs `scenario` at `extent` with `settings` (the view is set to lit), against its references, rendering and caching
// the ones the cache lacks. With VCPT_DUMP_DIR set and a `dumpLabel`, each sampled frame's display is written as
// <dir>/<scenario>/<label>-<frame>.ppm, beside its reference's (reference-<frame>.ppm).
Report run(GpuContext& gpu, const Scenario& scenario, VkExtent2D extent, renderer::RealtimeSettings settings,
           std::string_view dumpLabel = {});

struct Flicker {
    double mean = 0.0; // the mean over pixels of each pixel's temporal standard deviation of displayed luminance
    double p99 = 0.0;
    double max = 0.0;
};

// Each pixel's temporal standard deviation of displayed luminance (linear, in [0, 1]) over `frames` still frames of
// `scenario`'s first pose after `warmup` frames, no reference needed. With VCPT_DUMP_DIR set and a `dumpLabel`, the
// deviations are written as <dir>/<scenario>/<label>-flicker.ppm (gray, 1 at a deviation of 0.05) beside the last
// frame's display (<label>-last.ppm).
Flicker measureFlicker(GpuContext& gpu, const Scenario& scenario, VkExtent2D extent,
                       renderer::RealtimeSettings settings, uint32_t warmup, uint32_t frames,
                       std::string_view dumpLabel = {});

// measureFlicker's figures over `displays` (RGBA8, sRGB-encoded) of one still pose, as captureDisplays reads them: for
// still frames after a move.
Flicker displayFlicker(std::span<const std::vector<uint8_t>> displays);

// The displays (RGBA8, sRGB-encoded) of `scenario`'s `frames` (ascending), run at `extent` with `settings` and without
// references: for measures against the run's own frames (a move's aftermath against its settled image).
std::vector<std::vector<uint8_t>> captureDisplays(GpuContext& gpu, const Scenario& scenario, VkExtent2D extent,
                                                  renderer::RealtimeSettings settings,
                                                  std::span<const uint32_t> frames);

// Prints a report, one line a sampled frame and one an event.
void print(const Scenario& scenario, const Report& report);

} // namespace vcpt::test::ghosting
