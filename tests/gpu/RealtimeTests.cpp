// The real-time frame (the design notes, step 2): the shared reprojection pass (plan: pass 6; invariant
// 7), the one per-pixel result every temporal pass reads. Still camera, history resets, a moving object's
// disocclusions, and packages coming and going (decision 0033).

#include "GpuContext.h"
#include "core/Math.h"
#include "graph/RenderGraph.h"
#include "renderer/RealtimeFrame.h"
#include "renderer/SceneViews.h"
#include "rhi/CommandList.h"
#include "rhi/FrameScheduler.h"
#include "rhi/ResourceManager.h"
#include "scene/GpuScene.h"
#include "scene/Package.h"
#include "shared/ReprojectionConstants.h"

#include <doctest/doctest.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <numbers>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace vcpt;
using graph::Usage;
using vcpt::test::GpuContext;
using vcpt::test::requireOk;
using vcpt::test::runFrame;
using vcpt::test::runGpuTest;

namespace {

scene::Package loadCooked(const std::string& name) {
    return requireOk(scene::readPackageFile(std::filesystem::path(VCPT_COOKED_DIR) / (name + ".vcscene")));
}

renderer::Camera lookingAt(const float3& eye, const float3& target) {
    return {.viewToWorld = lookAt(eye, target, {0.0F, 1.0F, 0.0F}),
            .verticalFov = 60.0F * std::numbers::pi_v<float> / 180.0F};
}

// A hit record's instance, or kMiss (decision 0011: x is 0xFFFFFFFF for a miss, else the instance in its low 24 bits).
constexpr uint32_t kMiss = 0xFFFFFFFFU;
uint32_t instanceOf(const uint4& record) {
    return record.x == kMiss ? kMiss : (record.x & 0xFFFFFFU);
}

// core.Reprojection's packing.
struct Reprojected {
    bool valid = false;
    uint32_t x = 0;
    uint32_t y = 0;
    float quality = 1.0F; // the footprint quality, 1 where not valid
};
Reprojected unpack(uint32_t packed) {
    const bool valid = (packed & VCPT_REPROJECTION_VALID) != 0;
    const uint32_t steps = (packed >> VCPT_REPROJECTION_QUALITY_SHIFT) & VCPT_REPROJECTION_QUALITY_MASK;
    return {.valid = valid,
            .x = packed & VCPT_REPROJECTION_COORDINATE_MASK,
            .y = (packed >> VCPT_REPROJECTION_Y_SHIFT) & VCPT_REPROJECTION_COORDINATE_MASK,
            .quality = valid ? static_cast<float>(steps) / static_cast<float>(VCPT_REPROJECTION_QUALITY_MASK) : 1.0F};
}

struct FrameReadback {
    std::vector<uint4> hits;
    std::vector<Reprojected> reprojection;
    std::optional<scene::IndexRemap> remap; // the frame's scene bindings'
};

// Real-time frames on one graph, so the hit history carries from frame to frame, each read back.
class RealtimeRunner {
public:
    RealtimeRunner(GpuContext& gpu, scene::GpuScene& scene, VkExtent2D extent)
        : m_gpu(gpu)
        , m_scene(scene)
        , m_extent(extent)
        , m_graph(*gpu.resources, *gpu.pipelines, *gpu.bindless)
        , m_views(requireOk(renderer::SceneViews::create(*gpu.pipelines)))
        , m_realtime(requireOk(renderer::RealtimeFrame::create(*gpu.pipelines))) {
        m_graph.setSyncMode(graph::SyncMode::Precise);
        const auto readback = [&](const std::string& name, uint64_t size) {
            return requireOk(gpu.resources->createBuffer({.name = name,
                                                          .size = size,
                                                          .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                                          .memory = rhi::MemoryUsage::Readback}));
        };
        m_hitsReadback = readback("test hits readback", pixels() * sizeof(uint4));
        m_reprojectionReadback = readback("test reprojection readback", pixels() * sizeof(uint32_t));
        m_output = requireOk(gpu.resources->createImage({.name = "test output",
                                                         .format = VK_FORMAT_R8G8B8A8_UNORM,
                                                         .extent = extent,
                                                         .usage = VK_IMAGE_USAGE_STORAGE_BIT}));
    }
    RealtimeRunner(const RealtimeRunner&) = delete;
    RealtimeRunner& operator=(const RealtimeRunner&) = delete;
    RealtimeRunner(RealtimeRunner&&) = delete;
    RealtimeRunner& operator=(RealtimeRunner&&) = delete;
    ~RealtimeRunner() {
        m_gpu.resources->destroy(m_hitsReadback);
        m_gpu.resources->destroy(m_reprojectionReadback);
        m_gpu.resources->destroy(m_output);
    }

    uint64_t pixels() const { return uint64_t{m_extent.width} * m_extent.height; }

    FrameReadback render(const renderer::Camera& camera, const renderer::Camera& previousCamera, bool historyValid,
                         bool footprintQuality = true) {
        FrameReadback result;
        runFrame(m_gpu, [&](const rhi::Frame& frame) {
            const scene::SceneBindings bindings = requireOk(m_scene.declareFrame(m_graph, *frame.transient));
            result.remap = bindings.remap;
            const renderer::SceneFrame sceneFrame{.camera = camera,
                                                  .previousCamera = previousCamera,
                                                  .extent = m_extent,
                                                  .frameIndex = m_frameIndex++,
                                                  .historyValid = historyValid};
            const renderer::RealtimeFrameResources resources = m_realtime.declareFrame(
                m_graph, m_views, bindings, sceneFrame,
                {.view = renderer::RealtimeView::Reprojection, .footprintQuality = footprintQuality}, {},
                m_graph.importImage(m_output));
            const auto copy = [&](graph::BufferRef source, rhi::BufferHandle handle, uint64_t bytes) {
                const graph::BufferRef target = m_graph.importBuffer(handle);
                m_graph.addPass("copy out", {use(source, Usage::TransferSrc), use(target, Usage::TransferDst)},
                                [source, target, bytes](graph::PassContext& context) {
                                    context.commands().copyBuffer(context.buffer(source), context.buffer(target),
                                                                  bytes);
                                    return Result<>{};
                                });
                m_graph.addPass("read back", {use(target, Usage::HostRead)},
                                [](graph::PassContext&) { return Result<>{}; });
            };
            copy(resources.hits.current, m_hitsReadback, pixels() * sizeof(uint4));
            copy(resources.reprojection, m_reprojectionReadback, pixels() * sizeof(uint32_t));
            requireOk(m_graph.execute(frame));
        });
        requireOk(m_gpu.frames->waitIdle());

        result.hits.resize(pixels());
        const rhi::Buffer& hits = m_gpu.resources->buffer(m_hitsReadback);
        requireOk(m_gpu.resources->invalidate(hits));
        std::memcpy(result.hits.data(), hits.mapped, result.hits.size() * sizeof(uint4));
        std::vector<uint32_t> packed(pixels());
        const rhi::Buffer& reprojection = m_gpu.resources->buffer(m_reprojectionReadback);
        requireOk(m_gpu.resources->invalidate(reprojection));
        std::memcpy(packed.data(), reprojection.mapped, packed.size() * sizeof(uint32_t));
        for (const uint32_t value : packed) {
            result.reprojection.push_back(unpack(value));
        }
        return result;
    }

private:
    GpuContext& m_gpu;
    scene::GpuScene& m_scene;
    VkExtent2D m_extent;
    graph::RenderGraph m_graph;
    renderer::SceneViews m_views;
    renderer::RealtimeFrame m_realtime;
    uint32_t m_frameIndex = 0;
    rhi::BufferHandle m_hitsReadback;
    rhi::BufferHandle m_reprojectionReadback;
    rhi::ImageHandle m_output;
};

} // namespace

// A still camera over a still scene: once there is history, every pixel's surface is where it was, and valid. A
// history reset (SceneFrame::historyValid false: the first frame, another scene or package set, a camera cut, a frame
// without hits) invalidates every pixel, misses included.
TEST_CASE("the shared reprojection keeps a still view in place and starts over on a history reset") {
    runGpuTest([](GpuContext& gpu) {
        const auto gpuScene = requireOk(scene::GpuScene::create(gpu.device, *gpu.resources, *gpu.frames, *gpu.pipelines,
                                                                loadCooked("cornell_box")));
        constexpr VkExtent2D kExtent{.width = 64, .height = 48};
        RealtimeRunner runner(gpu, *gpuScene, kExtent);
        const renderer::Camera camera = lookingAt({0.278F, 0.27F, -0.8F}, {0.278F, 0.27F, 0.28F});
        const auto countValid = [](const FrameReadback& frame) {
            size_t valid = 0;
            for (const Reprojected& r : frame.reprojection) {
                valid += r.valid ? 1 : 0;
            }
            return valid;
        };

        CHECK(countValid(runner.render(camera, camera, false)) == 0);
        const FrameReadback still = runner.render(camera, camera, true);
        size_t misses = 0;
        for (uint32_t y = 0; y < kExtent.height; ++y) {
            for (uint32_t x = 0; x < kExtent.width; ++x) {
                const size_t index = (size_t{y} * kExtent.width) + x;
                CAPTURE(x);
                CAPTURE(y);
                const Reprojected& r = still.reprojection[index];
                CHECK(r.valid);
                CHECK(r.x == x);
                CHECK(r.y == y);
                misses += instanceOf(still.hits[index]) == kMiss ? 1 : 0;
            }
        }
        CHECK(misses > 0); // the camera sees past the open front: misses carry over too
        CHECK(countValid(runner.render(camera, camera, false)) == 0);
        CHECK(countValid(runner.render(camera, camera, true)) == still.reprojection.size());
    });
}

// The instancing fixture's moving cube rises past a still camera. Every valid pixel's previous pixel showed the same
// instance (or a miss for a miss); a pixel that showed the moving cube last frame and shows the still scene now is a
// disocclusion and invalid; a pixel that shows the still cube in both frames stays valid.
TEST_CASE("the shared reprojection invalidates what a moving object uncovers, and nothing else") {
    runGpuTest([](GpuContext& gpu) {
        const auto gpuScene = requireOk(
            scene::GpuScene::create(gpu.device, *gpu.resources, *gpu.frames, *gpu.pipelines, loadCooked("instancing")));
        constexpr VkExtent2D kExtent{.width = 160, .height = 120};
        RealtimeRunner runner(gpu, *gpuScene, kExtent);
        const renderer::Camera camera = lookingAt({0.0F, 1.5F, 6.0F}, {0.0F, 0.8F, 0.0F});
        const scene::PackageId id = gpuScene->packages().front();
        constexpr uint32_t kStill = 0; // collectMeshInstances' order: the still cube, then the moving one
        constexpr uint32_t kMoving = 1;

        gpuScene->setAnimation(id, {.clip = 0, .time = 0.30F});
        const FrameReadback before = runner.render(camera, camera, false);
        gpuScene->setAnimation(id, {.clip = 0, .time = 0.36F});
        const FrameReadback after = runner.render(camera, camera, true);

        size_t uncovered = 0;
        size_t stillKept = 0;
        size_t movingTracked = 0;
        for (uint32_t y = 0; y < kExtent.height; ++y) {
            for (uint32_t x = 0; x < kExtent.width; ++x) {
                const size_t index = (size_t{y} * kExtent.width) + x;
                CAPTURE(x);
                CAPTURE(y);
                const uint32_t now = instanceOf(after.hits[index]);
                const uint32_t then = instanceOf(before.hits[index]);
                const Reprojected& r = after.reprojection[index];
                if (r.valid) {
                    REQUIRE(r.x < kExtent.width);
                    REQUIRE(r.y < kExtent.height);
                    CHECK(instanceOf(before.hits[(size_t{r.y} * kExtent.width) + r.x]) == now);
                    movingTracked += now == kMoving ? 1 : 0;
                }
                if (then == kMoving && now != kMoving) {
                    CHECK_FALSE(r.valid);
                    ++uncovered;
                }
                if (then == kStill && now == kStill) {
                    CHECK(r.valid);
                    ++stillKept;
                }
            }
        }
        CHECK(uncovered > 20);
        CHECK(stillKept > 100);
        CHECK(movingTracked > 100); // the moving cube's own pixels follow it, by its motion vectors
    });
}

// Packages streaming in and out (decision 0033): the instancing fixture twice, A then B. When A leaves, B's instances
// move down the table, and when A comes back it joins after B. Through both changes, every pixel that shows B in
// consecutive frames keeps its history in place, as with a still scene; a pixel A uncovered, and a pixel of A's
// return, has none. Without the remap, B's pixels would all fail the instance test on the frames after a change.
TEST_CASE("the shared reprojection keeps the history of the packages that stay while others come and go") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package cubes = loadCooked("instancing");
        const auto gpuScene =
            requireOk(scene::GpuScene::create(gpu.device, *gpu.resources, *gpu.frames, *gpu.pipelines));
        // Cubes at x = -2.5 and -0.5 (A), and further back at x = 2 and 4 (B).
        scene::PackageId first =
            requireOk(gpuScene->addPackage(cubes, {.name = "A", .placement = makeTranslation({-1.5F, 0.0F, 0.0F})}));
        requireOk(gpuScene->addPackage(cubes, {.name = "B", .placement = makeTranslation({3.0F, 0.0F, -2.0F})}));
        constexpr VkExtent2D kExtent{.width = 160, .height = 120};
        RealtimeRunner runner(gpu, *gpuScene, kExtent);
        const renderer::Camera camera = lookingAt({0.5F, 1.5F, 6.0F}, {0.5F, 0.5F, -1.0F});
        constexpr uint32_t kRemoved = VCPT_REMOVED_INDEX;

        // Every pixel showing one of B's instances in both frames (`then` and `now` give B's instance indices in each)
        // keeps its pixel; every pixel that shows another instance now than then is invalid. Returns B's pixels.
        const auto checkFrame = [&](const FrameReadback& before, const FrameReadback& after, uint32_t bThen,
                                    uint32_t bNow) {
            size_t kept = 0;
            size_t changed = 0;
            for (uint32_t y = 0; y < kExtent.height; ++y) {
                for (uint32_t x = 0; x < kExtent.width; ++x) {
                    const size_t index = (size_t{y} * kExtent.width) + x;
                    CAPTURE(x);
                    CAPTURE(y);
                    const uint32_t then = instanceOf(before.hits[index]);
                    const uint32_t now = instanceOf(after.hits[index]);
                    const Reprojected& r = after.reprojection[index];
                    const bool bBefore = then != kMiss && then >= bThen && then < bThen + 2;
                    const bool bAfter = now != kMiss && now >= bNow && now < bNow + 2;
                    if (bBefore && bAfter && then - bThen == now - bNow) {
                        CHECK(r.valid);
                        CHECK(r.x == x);
                        CHECK(r.y == y);
                        ++kept;
                    } else if ((then == kMiss) != (now == kMiss) || (bBefore != bAfter)) {
                        CHECK_FALSE(r.valid);
                        ++changed;
                    }
                }
            }
            CHECK(kept > 300);
            CHECK(changed > 300);
        };

        runner.render(camera, camera, false);
        const FrameReadback both = runner.render(camera, camera, true);
        CHECK_FALSE(both.remap.has_value()); // no change, no remap

        CHECK(gpuScene->removePackage(first));
        const FrameReadback withoutA = runner.render(camera, camera, true);
        REQUIRE(withoutA.remap.has_value());
        CHECK(withoutA.remap->instances == std::vector<uint32_t>{kRemoved, kRemoved, 0, 1});
        CHECK(withoutA.remap->emitters.empty());
        checkFrame(both, withoutA, 2, 0);

        first = requireOk(
            gpuScene->addPackage(cubes, {.name = "A again", .placement = makeTranslation({-1.5F, 0.0F, 0.0F})}));
        const FrameReadback again = runner.render(camera, camera, true);
        REQUIRE(again.remap.has_value());
        CHECK(again.remap->instances == std::vector<uint32_t>{0, 1});
        checkFrame(withoutA, again, 0, 0);
        CHECK_FALSE(runner.render(camera, camera, true).remap.has_value());
    });
}

// The footprint quality (core.Reprojection's footprintQuality): the camera rises from 2 to 6 cm above corner_room's
// floor, looking ahead. The floor's N·V grows about threefold, so its pixels' quality is about (1/3)² (0.1 + 0.9 / 9,
// 0.2); the far walls' barely change and keep about 1. Sinking to 4 cm, the floor shrinks into fewer pixels and keeps
// 1; a still camera keeps exactly 1 everywhere, as does the switch off. Without it, one pixel's history is spread over
// several on the floor (samples stretched across newly exposed faces at grazing angles).
TEST_CASE("the shared reprojection's footprint quality falls where a surface spreads over more pixels") {
    runGpuTest([](GpuContext& gpu) {
        const auto gpuScene = requireOk(scene::GpuScene::create(gpu.device, *gpu.resources, *gpu.frames, *gpu.pipelines,
                                                                loadCooked("corner_room")));
        constexpr VkExtent2D kExtent{.width = 160, .height = 90};
        RealtimeRunner runner(gpu, *gpuScene, kExtent);
        const auto at = [](float height) {
            return renderer::Camera{
                .viewToWorld = mulAffine(makeTranslation({3.0F, height, 4.5F}),
                                         makeRotation({1.0F, 0.0F, 0.0F}, -5.0F * std::numbers::pi_v<float> / 180.0F)),
                .verticalFov = 60.0F * std::numbers::pi_v<float> / 180.0F};
        };
        // The mean quality of the valid pixels in rows [y0, y1), and how many there are.
        const auto meanQuality = [&](const FrameReadback& frame, uint32_t y0, uint32_t y1) {
            double sum = 0.0;
            size_t count = 0;
            for (uint32_t y = y0; y < y1; ++y) {
                for (uint32_t x = 0; x < kExtent.width; ++x) {
                    const Reprojected& r = frame.reprojection[(size_t{y} * kExtent.width) + x];
                    if (r.valid) {
                        sum += r.quality;
                        ++count;
                    }
                }
            }
            REQUIRE(count > 0);
            return std::pair{sum / static_cast<double>(count), count};
        };
        constexpr uint32_t kFloor = kExtent.height * 7 / 10; // the bottom 30% of rows show the floor
        constexpr uint32_t kWalls = kExtent.height / 3;      // the top third, the far walls

        runner.render(at(0.02F), at(0.02F), false);
        const FrameReadback still = runner.render(at(0.02F), at(0.02F), true);
        for (const Reprojected& r : still.reprojection) {
            CHECK(r.quality == 1.0F);
        }
        const FrameReadback rising = runner.render(at(0.06F), at(0.02F), true);
        const auto [floorRising, floorPixels] = meanQuality(rising, kFloor, kExtent.height);
        const auto [wallsRising, wallPixels] = meanQuality(rising, 0, kWalls);
        // To 4 cm, not back to 2: from 6 cm down to 2 every floor point's angle below the horizon triples, and last
        // frame showed them all past the image's bottom edge.
        const FrameReadback sinking = runner.render(at(0.04F), at(0.06F), true);
        const auto [floorSinking, floorSinkingPixels] = meanQuality(sinking, kFloor, kExtent.height);
        runner.render(at(0.02F), at(0.02F), true);
        const FrameReadback off = runner.render(at(0.06F), at(0.02F), true, false);
        MESSAGE(std::format("mean footprint quality rising: floor {:.3f} ({} pixels), walls {:.3f} ({}); sinking: "
                            "floor {:.3f} ({})",
                            floorRising, floorPixels, wallsRising, wallPixels, floorSinking, floorSinkingPixels));
        CHECK(floorPixels > kExtent.width * (kExtent.height - kFloor) / 2);
        CHECK(floorRising > 0.12);
        CHECK(floorRising < 0.35);
        CHECK(wallsRising > 0.95);
        CHECK(floorSinking > 0.95);
        for (const Reprojected& r : off.reprojection) {
            CHECK(r.quality == 1.0F);
        }
    });
}
