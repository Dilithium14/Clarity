// Motion vectors, the shared validity function and the heatmap (the design notes,
// "Motion vectors and the heatmap"): analytic motion against the CPU's projection on a rigid moving fixture, and the
// heatmap acceptance metric along two scripted paths, a camera pan through Sponza and the Fox's walk.

#include "GpuContext.h"
#include "core/Math.h"
#include "graph/RenderGraph.h"
#include "renderer/SceneViews.h"
#include "rhi/CommandList.h"
#include "rhi/FrameScheduler.h"
#include "rhi/ResourceManager.h"
#include "scene/Animation.h"
#include "scene/GpuScene.h"
#include "scene/Package.h"
#include "scene/SceneGraph.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <map>
#include <numbers>
#include <sstream>
#include <string>
#include <vector>

using namespace vcpt;
using graph::Usage;
using renderer::DebugView;
using vcpt::test::GpuContext;
using vcpt::test::requireOk;
using vcpt::test::runFrame;
using vcpt::test::runGpuTest;

namespace {

constexpr float kRadiansPerDegree = std::numbers::pi_v<float> / 180.0F;

scene::Package loadCooked(const std::string& name) {
    return requireOk(scene::readPackageFile(std::filesystem::path(VCPT_COOKED_DIR) / (name + ".vcscene")));
}

// IEEE 754 binary16 to float: RG16F motion vectors as read back.
float halfToFloat(uint16_t bits) {
    const uint32_t sign = (bits & 0x8000U) << 16U;
    const uint32_t exponent = (bits >> 10U) & 0x1FU;
    const uint32_t mantissa = bits & 0x3FFU;
    if (exponent == 0) {
        const float magnitude = std::ldexp(static_cast<float>(mantissa), -24);
        return sign != 0 ? -magnitude : magnitude;
    }
    if (exponent == 31) {
        return std::bit_cast<float>(sign | 0x7F800000U | (mantissa << 13U));
    }
    return std::bit_cast<float>(sign | ((exponent + 112U) << 23U) | (mantissa << 13U));
}

struct HitRecord {
    bool hit = false;
    uint32_t instance = 0;
    float distance = 0.0F;
    bool replaced = false; // seen through mirrors (core.Scene's markReplaced: the distance's sign bit)
};

HitRecord decode(const uint4& record) {
    const bool hit = record.x != 0xFFFFFFFFU;
    return {.hit = hit,
            .instance = record.x & 0xFFFFFFU,
            .distance = std::bit_cast<float>(record.w & 0x7FFFFFFFU),
            .replaced = hit && (record.w & 0x80000000U) != 0};
}

// One frame, read back: the hit records, the motion vectors, the requested view and the albedo view.
struct FrameReadback {
    std::vector<HitRecord> hits;
    std::vector<float2> motion;
    std::vector<float4> output;
    std::vector<float4> albedo;
};

// Renders frames through SceneViews::declareFrame on one graph, so its history carries from frame to frame as in the
// renderer, and reads each frame back.
class FrameRunner {
public:
    FrameRunner(GpuContext& gpu, scene::GpuScene& scene, VkExtent2D extent)
        : m_gpu(gpu)
        , m_scene(scene)
        , m_extent(extent)
        , m_graph(*gpu.resources, *gpu.pipelines, *gpu.bindless)
        , m_views(requireOk(renderer::SceneViews::create(*gpu.pipelines))) {
        m_graph.setSyncMode(graph::SyncMode::Precise);
        const uint64_t pixels = this->pixels();
        const auto readback = [&](const std::string& name, uint64_t size) {
            return requireOk(gpu.resources->createBuffer({.name = name,
                                                          .size = size,
                                                          .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                                          .memory = rhi::MemoryUsage::Readback}));
        };
        const auto image = [&](const std::string& name) {
            return requireOk(gpu.resources->createImage({
                .name = name,
                .format = VK_FORMAT_R32G32B32A32_SFLOAT,
                .extent = extent,
                .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            }));
        };
        m_hitsReadback = readback("test hits readback", pixels * sizeof(uint4));
        m_motionReadback = readback("test motion readback", pixels * 4 * sizeof(uint16_t));
        m_outputReadback = readback("test output readback", pixels * sizeof(float4));
        m_albedoReadback = readback("test albedo readback", pixels * sizeof(float4));
        m_output = image("test output");
        m_albedo = image("test albedo");
    }
    FrameRunner(const FrameRunner&) = delete;
    FrameRunner& operator=(const FrameRunner&) = delete;
    FrameRunner(FrameRunner&&) = delete;
    FrameRunner& operator=(FrameRunner&&) = delete;
    ~FrameRunner() {
        for (const rhi::BufferHandle buffer : {m_hitsReadback, m_motionReadback, m_outputReadback, m_albedoReadback}) {
            m_gpu.resources->destroy(buffer);
        }
        m_gpu.resources->destroy(m_output);
        m_gpu.resources->destroy(m_albedo);
    }

    uint64_t pixels() const { return uint64_t{m_extent.width} * m_extent.height; }

    // One frame of `camera` (last frame's was `previousCamera`), showing `view`.
    FrameReadback render(const renderer::Camera& camera, const renderer::Camera& previousCamera, DebugView view) {
        return render(camera, previousCamera, {.view = view});
    }

    FrameReadback render(const renderer::Camera& camera, const renderer::Camera& previousCamera,
                         const renderer::DebugViewSettings& settings) {
        runFrame(m_gpu, [&](const rhi::Frame& frame) {
            const scene::SceneBindings bindings = requireOk(m_scene.declareFrame(m_graph, *frame.transient));
            const renderer::SceneFrame sceneFrame{
                .camera = camera, .previousCamera = previousCamera, .extent = m_extent, .frameIndex = m_frameIndex++};
            const graph::ImageRef output = m_graph.importImage(m_output);
            const renderer::SceneFrameResources resources =
                m_views.declareFrame(m_graph, bindings, sceneFrame, settings, output);
            const graph::ImageRef albedo = m_graph.importImage(m_albedo);
            m_views.declareDebugView(m_graph, bindings, camera, m_extent, resources.hits.current, resources.motion,
                                     albedo, {.view = DebugView::Albedo});

            const graph::BufferRef hitsReadback = m_graph.importBuffer(m_hitsReadback);
            const uint64_t hitBytes = pixels() * sizeof(uint4);
            m_graph.addPass(
                "copy hits", {use(resources.hits.current, Usage::TransferSrc), use(hitsReadback, Usage::TransferDst)},
                [hits = resources.hits.current, hitsReadback, hitBytes](graph::PassContext& context) {
                    context.commands().copyBuffer(context.buffer(hits), context.buffer(hitsReadback), hitBytes);
                    return Result<>{};
                });
            const auto copyImage = [&](graph::ImageRef source, rhi::BufferHandle handle) {
                const graph::BufferRef destination = m_graph.importBuffer(handle);
                m_graph.addPass("copy image", {use(source, Usage::TransferSrc), use(destination, Usage::TransferDst)},
                                [source, destination](graph::PassContext& context) {
                                    context.commands().copyImageToBuffer(context.image(source),
                                                                         context.buffer(destination));
                                    return Result<>{};
                                });
                m_graph.addPass("read back", {use(destination, Usage::HostRead)},
                                [](graph::PassContext&) { return Result<>{}; });
            };
            copyImage(resources.motion, m_motionReadback);
            copyImage(output, m_outputReadback);
            copyImage(albedo, m_albedoReadback);
            m_graph.addPass("read hits", {use(hitsReadback, Usage::HostRead)},
                            [](graph::PassContext&) { return Result<>{}; });
            requireOk(m_graph.execute(frame));
        });
        requireOk(m_gpu.frames->waitIdle());

        const auto mapped = [&](rhi::BufferHandle handle) {
            const rhi::Buffer& buffer = m_gpu.resources->buffer(handle);
            requireOk(m_gpu.resources->invalidate(buffer));
            return static_cast<const std::byte*>(buffer.mapped);
        };
        FrameReadback readback;
        std::vector<uint4> records(pixels());
        std::memcpy(records.data(), mapped(m_hitsReadback), records.size() * sizeof(uint4));
        std::vector<uint16_t> halves(pixels() * 4);
        std::memcpy(halves.data(), mapped(m_motionReadback), halves.size() * sizeof(uint16_t));
        readback.output.resize(pixels());
        std::memcpy(readback.output.data(), mapped(m_outputReadback), readback.output.size() * sizeof(float4));
        readback.albedo.resize(pixels());
        std::memcpy(readback.albedo.data(), mapped(m_albedoReadback), readback.albedo.size() * sizeof(float4));
        for (size_t i = 0; i < pixels(); ++i) {
            readback.hits.push_back(decode(records[i]));
            readback.motion.push_back({.x = halfToFloat(halves[i * 4]), .y = halfToFloat(halves[(i * 4) + 1])});
        }
        return readback;
    }

private:
    GpuContext& m_gpu;
    scene::GpuScene& m_scene;
    VkExtent2D m_extent;
    graph::RenderGraph m_graph;
    renderer::SceneViews m_views;
    uint32_t m_frameIndex = 0;
    rhi::BufferHandle m_hitsReadback;
    rhi::BufferHandle m_motionReadback;
    rhi::BufferHandle m_outputReadback;
    rhi::BufferHandle m_albedoReadback;
    rhi::ImageHandle m_output;
    rhi::ImageHandle m_albedo;
};

renderer::Camera lookingAt(const float3& eye, const float3& target) {
    return {.viewToWorld = lookAt(eye, target, {0.0F, 1.0F, 0.0F}), .verticalFov = 60.0F * kRadiansPerDegree};
}

// Every node's world transform with a clip sampled at `time`.
std::vector<float3x4> posedWorld(const scene::Package& package, uint32_t clip, float time) {
    std::vector<scene::NodePose> pose = scene::restPose(package);
    if (clip != scene::kNone) {
        scene::sampleAnimation(package.animations[clip], time, pose);
    }
    return scene::computeWorldTransforms(package, pose);
}

// The heatmap metric over a run of frames: the mean warped difference over pixels that hit the scene and pass the
// validity function, against the mean unwarped difference over the same pixels, which is what a heatmap with zero
// motion vectors would show.
struct HeatmapStats {
    double warpedSum = 0.0;
    double unwarpedSum = 0.0;
    uint64_t valid = 0;
    uint64_t hits = 0;

    // With `replacedOnly`, only pixels seen through mirrors (primary surface replacement) count.
    void add(const FrameReadback& previous, const FrameReadback& current, bool replacedOnly = false) {
        for (size_t i = 0; i < current.hits.size(); ++i) {
            if (!current.hits[i].hit || (replacedOnly && !current.hits[i].replaced)) {
                continue;
            }
            ++hits;
            const float difference = current.output[i].w;
            if (difference < 0.0F) {
                continue; // rejected by the validity function
            }
            ++valid;
            warpedSum += difference;
            const float4 a = previous.albedo[i];
            const float4 b = current.albedo[i];
            unwarpedSum += (std::abs(a.x - b.x) + std::abs(a.y - b.y) + std::abs(a.z - b.z)) / 3.0;
        }
    }
    double warpedMean() const { return valid > 0 ? warpedSum / static_cast<double>(valid) : 0.0; }
    double unwarpedMean() const { return valid > 0 ? unwarpedSum / static_cast<double>(valid) : 0.0; }
    double validFraction() const { return hits > 0 ? static_cast<double>(valid) / static_cast<double>(hits) : 0.0; }
};

// Pixels whose history the validity function accepted (the heatmap's w at least 0) across a mirror's edge: seen
// directly this frame and through a mirror (primary surface replacement) at the reprojected pixel last frame, or the
// reverse. The two are different signals, so there must be none (decision 0135: a floor revealed behind Suzanne took
// the history of her mirror image of the same floor, a dark trail).
uint64_t crossedReplacement(const FrameReadback& previous, const FrameReadback& current, VkExtent2D extent) {
    uint64_t crossed = 0;
    for (uint32_t y = 0; y < extent.height; ++y) {
        for (uint32_t x = 0; x < extent.width; ++x) {
            const size_t index = (size_t{y} * extent.width) + x;
            if (!current.hits[index].hit || current.output[index].w < 0.0F) {
                continue;
            }
            const float2 at =
                float2{static_cast<float>(x) + 0.5F, static_cast<float>(y) + 0.5F} + current.motion[index];
            if (at.x < 0.0F || at.y < 0.0F || at.x >= static_cast<float>(extent.width) ||
                at.y >= static_cast<float>(extent.height)) {
                continue;
            }
            const size_t before = (static_cast<size_t>(at.y) * extent.width) + static_cast<size_t>(at.x);
            crossed += previous.hits[before].replaced != current.hits[index].replaced ? 1 : 0;
        }
    }
    return crossed;
}

// tests/baselines/motion_heatmap.txt: "name value" lines; '#' starts a comment. Each threshold's reason is there.
std::map<std::string, double> readThresholds() {
    const std::filesystem::path path = std::filesystem::path(VCPT_BASELINE_DIR) / "motion_heatmap.txt";
    std::ifstream file(path);
    REQUIRE_MESSAGE(file.is_open(), "can't open ", path.string());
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

void checkAgainstThresholds(const HeatmapStats& stats, const std::string& path) {
    const std::map<std::string, double> thresholds = readThresholds();
    const auto threshold = [&](const std::string& name) {
        const auto found = thresholds.find(path + "." + name);
        REQUIRE_MESSAGE(found != thresholds.end(), "motion_heatmap.txt has no ", path, ".", name);
        return found->second;
    };
    MESSAGE(path, ": warped mean ", stats.warpedMean(), ", unwarped mean ", stats.unwarpedMean(), ", ratio ",
            stats.warpedMean() / std::max(stats.unwarpedMean(), 1e-12), ", valid ", stats.validFraction(), " of ",
            stats.hits, " hit pixels");
    CHECK(stats.warpedMean() <= threshold("mean_max"));
    CHECK(stats.warpedMean() <= threshold("ratio_max") * stats.unwarpedMean());
    CHECK(stats.validFraction() >= threshold("valid_min"));
}

} // namespace

TEST_CASE("analytic motion vectors match the CPU's projection, and the validity function rejects resets") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("instancing");
        const auto gpuScene =
            requireOk(scene::GpuScene::create(gpu.device, *gpu.resources, *gpu.frames, *gpu.pipelines, package));
        constexpr VkExtent2D kExtent{.width = 160, .height = 120};
        FrameRunner runner(gpu, *gpuScene, kExtent);
        const uint2 size{kExtent.width, kExtent.height};
        const std::vector<scene::MeshInstance> placed = scene::collectMeshInstances(package);
        REQUIRE(placed.size() == 2); // the still cube, then the moving one
        constexpr uint32_t kStill = 0;
        constexpr uint32_t kMoving = 1;

        // Four frames: two with a still camera while the cube moves, one with both moving, then a cut back to the
        // rest pose, which resets the moving cube's motion.
        struct Step {
            uint32_t clip = scene::kNone;
            float time = 0.0F;
            renderer::Camera camera;
        };
        const renderer::Camera cameraA = lookingAt({0.0F, 1.5F, 6.0F}, {0.0F, 0.8F, 0.0F});
        const renderer::Camera cameraB = lookingAt({0.6F, 2.0F, 5.5F}, {0.2F, 1.0F, 0.0F});
        const std::array steps = {Step{.clip = 0, .time = 0.2F, .camera = cameraA},
                                  Step{.clip = 0, .time = 0.3F, .camera = cameraA},
                                  Step{.clip = 0, .time = 0.4F, .camera = cameraB},
                                  Step{.clip = scene::kNone, .time = 0.0F, .camera = cameraB}};

        renderer::Camera previousCamera = steps[0].camera;
        std::vector<float3x4> previousWorld;
        for (size_t frame = 0; frame < steps.size(); ++frame) {
            CAPTURE(frame);
            const Step& step = steps[frame];
            gpuScene->setAnimation(gpuScene->packages().front(), {.clip = step.clip, .time = step.time});
            const FrameReadback readback = runner.render(step.camera, previousCamera, DebugView::MotionHeatmap);
            const std::vector<float3x4> world = posedWorld(package, step.clip, step.time);
            const float4x4 previousViewProjection = renderer::viewProjection(previousCamera, kExtent);

            size_t compared = 0;
            std::array<size_t, 2> validCount{};
            std::array<size_t, 2> hitCount{};
            float largestError = 0.0F;
            float largestMotion = 0.0F;
            for (uint32_t y = 0; y < size.y; ++y) {
                for (uint32_t x = 0; x < size.x; ++x) {
                    const size_t index = (size_t{y} * size.x) + x;
                    const float2 center{static_cast<float>(x) + 0.5F, static_cast<float>(y) + 0.5F};
                    const HitRecord& hit = readback.hits[index];
                    const bool valid = readback.output[index].w >= 0.0F;
                    if (frame == 0) {
                        CHECK_FALSE(valid); // no history yet
                    }
                    if (!hit.hit) {
                        continue;
                    }
                    REQUIRE(hit.instance < 2);
                    ++hitCount[hit.instance];
                    validCount[hit.instance] += valid ? 1 : 0;
                    if (frame == 0) {
                        continue;
                    }
                    // Where this point was: back to object space through this frame's transform, out through last
                    // frame's, then projected with last frame's camera. A reset instance (the clip cut in the last
                    // frame) reports no motion of its own: its previous transform is its current one.
                    const Ray ray = cameraRay(step.camera.viewToWorld, step.camera.verticalFov, size, center);
                    const float3 point = ray.origin + ray.direction * hit.distance;
                    const uint32_t node = placed[hit.instance].node;
                    const bool reset = frame == 3 && hit.instance == kMoving;
                    const float3 object = transformPoint(*inverseAffine(world[node]), point);
                    const float3 before = transformPoint(reset ? world[node] : previousWorld[node], object);
                    const std::optional<float2> previousPixel = projectToPixel(previousViewProjection, size, before);
                    REQUIRE(previousPixel.has_value());
                    const float2 expected = *previousPixel - center;
                    const float2 motion = readback.motion[index];
                    const float error = length(motion - expected);
                    largestError = std::max(largestError, error);
                    largestMotion = std::max(largestMotion, length(expected));
                    // Half precision keeps 11 significant bits; the rest is float rounding in both projections.
                    CHECK(error <= 0.02F + (length(expected) * 1e-3F));
                    ++compared;
                }
            }
            INFO("compared ", compared, " pixels, largest motion ", largestMotion, " px, largest error ", largestError,
                 " px; valid still ", validCount[kStill], "/", hitCount[kStill], ", moving ", validCount[kMoving], "/",
                 hitCount[kMoving]);
            CHECK(hitCount[kStill] > 200);
            CHECK(hitCount[kMoving] > 200);
            if (frame == 1) {
                // The camera is still and only the moving cube moves: the still cube keeps its pixels exactly.
                CHECK(largestMotion > 2.0F);
                CHECK(validCount[kStill] == hitCount[kStill]);
                CHECK(validCount[kMoving] > hitCount[kMoving] / 2);
                for (size_t i = 0; i < readback.hits.size(); ++i) {
                    if (!readback.hits[i].hit || readback.hits[i].instance == kStill) {
                        CHECK(length(readback.motion[i]) < 1e-3F);
                    }
                }
            }
            if (frame == 2) {
                CHECK(validCount[kStill] > hitCount[kStill] / 2);
                CHECK(validCount[kMoving] > hitCount[kMoving] / 2);
            }
            if (frame == 3) {
                // The clip changed: the animated cube's history is rejected, the still cube's kept.
                CHECK(validCount[kMoving] == 0);
                CHECK(validCount[kStill] > hitCount[kStill] / 2);
            }
            previousCamera = step.camera;
            previousWorld = world;
        }
    });
}

// The heatmap along a 60-frame pan through Sponza's atrium: the camera turns 40 degrees and strafes 2 m, so columns
// and arches sweep across each other. Static lighting (the albedo view), so the warped image should match the new one
// apart from resampling and disocclusions. Skipped in the regular GPU run; ctest's "gpu_sponza" entry runs it.
TEST_CASE("Sponza: the motion heatmap stays dark along a 60-frame camera pan" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("sponza");
        const auto gpuScene =
            requireOk(scene::GpuScene::create(gpu.device, *gpu.resources, *gpu.frames, *gpu.pipelines, package));
        constexpr VkExtent2D kExtent{.width = 640, .height = 360};
        FrameRunner runner(gpu, *gpuScene, kExtent);

        constexpr uint32_t kFrames = 60;
        const auto cameraAt = [](uint32_t frame) {
            const float t = static_cast<float>(frame) / static_cast<float>(kFrames - 1);
            const float yaw = (-110.0F + (40.0F * t)) * kRadiansPerDegree; // 0 looks down -z, -90 down +x
            const float3 eye{-9.0F, 1.8F, -1.0F + (2.0F * t)};
            const float3 forward{-std::sin(yaw), 0.0F, -std::cos(yaw)};
            return lookingAt(eye, eye + forward);
        };
        HeatmapStats stats;
        FrameReadback previous;
        for (uint32_t frame = 0; frame < kFrames; ++frame) {
            const renderer::Camera camera = cameraAt(frame);
            FrameReadback current =
                runner.render(camera, cameraAt(frame == 0 ? 0 : frame - 1), DebugView::MotionHeatmap);
            if (frame > 0) {
                stats.add(previous, current);
            }
            previous = std::move(current);
        }
        checkAgainstThresholds(stats, "sponza_pan");
    });
}

// Primary surface replacement's motion vectors (M8 step 9; design note M8, testing: GPU 6, first half): a 60-frame pan
// in mirror_room, the camera strafing 1.2 m and turning while it looks at the far mirror, which shows the patterned
// room once and, through the side mirror, twice. Static lighting (the albedo view of the replaced surfaces), so the
// warped image matches the new one through the mirrors only if each replaced pixel's motion follows its reflection
// (core.Replacement's unfolding). The share of hit pixels replaced is checked too, so the pan keeps the mirrors in
// view.
TEST_CASE("the motion heatmap stays dark through mirrors under primary surface replacement") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("mirror_room");
        const auto gpuScene =
            requireOk(scene::GpuScene::create(gpu.device, *gpu.resources, *gpu.frames, *gpu.pipelines, package));
        constexpr VkExtent2D kExtent{.width = 640, .height = 360};
        FrameRunner runner(gpu, *gpuScene, kExtent);

        constexpr uint32_t kFrames = 60;
        const auto cameraAt = [](uint32_t frame) {
            const float t = static_cast<float>(frame) / static_cast<float>(kFrames - 1);
            const float3 eye{1.8F - (1.2F * t), 1.6F, -2.2F + (0.4F * t)};
            return lookingAt(eye, {-0.3F + (0.6F * t), 1.4F, 3.0F});
        };
        HeatmapStats stats;
        HeatmapStats mirrors;
        uint64_t hits = 0;
        uint64_t replaced = 0;
        uint64_t crossed = 0;
        FrameReadback previous;
        for (uint32_t frame = 0; frame < kFrames; ++frame) {
            FrameReadback current =
                runner.render(cameraAt(frame), cameraAt(frame == 0 ? 0 : frame - 1),
                              {.view = DebugView::MotionHeatmap, .primarySurfaceReplacement = true});
            for (const HitRecord& hit : current.hits) {
                hits += hit.hit ? 1 : 0;
                replaced += hit.replaced ? 1 : 0;
            }
            if (frame > 0) {
                stats.add(previous, current);
                mirrors.add(previous, current, true);
                crossed += crossedReplacement(previous, current, kExtent);
            }
            previous = std::move(current);
        }
        const double replacedShare = static_cast<double>(replaced) / static_cast<double>(std::max<uint64_t>(hits, 1));
        MESSAGE("mirror_room_pan: ", replacedShare, " of hit pixels replaced");
        CHECK(replacedShare >= 0.08);
        MESSAGE("mirror_room_pan: ", crossed, " pixels kept a history across a mirror's edge");
        CHECK(crossed == 0);
        checkAgainstThresholds(stats, "mirror_room_pan");
        checkAgainstThresholds(mirrors, "mirror_room_pan_mirrors");
    });
}

// The same through curved mirrors (the metal plan's stage 4): a 60-frame strafe in curved_mirror_room past its two
// mirror spheres (0.8 m and 0.3 m), scored over the replaced pixels alone, with the motion from the curved mirrors'
// virtual image (passes.PrimaryRays, virtualImageDistance) and, as the deliberate breakage, as if each mirror were
// flat. A flat unfolding puts the reflected point at the path's length, too far behind a convex mirror, so its
// parallax is too small and the history read slides along the reflected walls.
TEST_CASE("the motion heatmap stays dark through curved mirrors under primary surface replacement") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("curved_mirror_room");
        const auto gpuScene =
            requireOk(scene::GpuScene::create(gpu.device, *gpu.resources, *gpu.frames, *gpu.pipelines, package));
        constexpr VkExtent2D kExtent{.width = 640, .height = 360};

        constexpr uint32_t kFrames = 60;
        const auto cameraAt = [](uint32_t frame) {
            const float t = static_cast<float>(frame) / static_cast<float>(kFrames - 1);
            const float3 eye{1.8F - (1.6F * t), 1.6F, -2.2F + (0.4F * t)};
            return lookingAt(eye, {-0.2F + (0.4F * t), 1.2F, 1.0F});
        };
        // One runner for both pans (the scene's first-frame builds belong to its graph); each pan's first frame
        // follows the other's last and isn't scored.
        FrameRunner runner(gpu, *gpuScene, kExtent);
        const auto pan = [&](bool curved) {
            HeatmapStats mirrors;
            uint64_t hits = 0;
            uint64_t replaced = 0;
            uint64_t crossed = 0;
            FrameReadback previous;
            for (uint32_t frame = 0; frame < kFrames; ++frame) {
                FrameReadback current = runner.render(cameraAt(frame), cameraAt(frame == 0 ? 0 : frame - 1),
                                                      {.view = DebugView::MotionHeatmap,
                                                       .primarySurfaceReplacement = true,
                                                       .curvedMirrorMotion = curved});
                for (const HitRecord& hit : current.hits) {
                    hits += hit.hit ? 1 : 0;
                    replaced += hit.replaced ? 1 : 0;
                }
                if (frame > 0) {
                    mirrors.add(previous, current, true);
                    crossed += crossedReplacement(previous, current, kExtent);
                }
                previous = std::move(current);
            }
            const double replacedShare =
                static_cast<double>(replaced) / static_cast<double>(std::max<uint64_t>(hits, 1));
            MESSAGE("curved_mirror_room_pan, curved motion ", curved, ": ", replacedShare, " of hit pixels replaced");
            CHECK(replacedShare >= 0.05);
            MESSAGE("curved_mirror_room_pan, curved motion ", curved, ": ", crossed,
                    " pixels kept a history across a mirror's edge");
            CHECK(crossed == 0);
            return mirrors;
        };
        const HeatmapStats flat = pan(false);
        MESSAGE("flat unfolding (the breakage): warped mean ", flat.warpedMean(), ", ratio ",
                flat.warpedMean() / std::max(flat.unwarpedMean(), 1e-12), ", valid ", flat.validFraction());
        checkAgainstThresholds(pan(true), "curved_mirror_room_pan_mirrors");
    });
}

// The same strafe in curved_mirror_back, whose mirror spheres face inward and are double-sided, so the camera sees
// each from behind: convex there, though concave toward their normals. The curvature's sign follows the side seen
// (passes.PrimaryRays): read from the normals alone (until 5060e15's follow-up), the spheres' virtual image sat on the
// wrong side and their motion was worse than the flat unfolding's. The curved motion's warped mean against the flat
// unfolding's, as from the front (curved_mirror_room: 0.035 against 0.070).
TEST_CASE("the motion through a curved double-sided mirror seen from behind follows its virtual image") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("curved_mirror_back");
        const auto gpuScene =
            requireOk(scene::GpuScene::create(gpu.device, *gpu.resources, *gpu.frames, *gpu.pipelines, package));
        constexpr VkExtent2D kExtent{.width = 640, .height = 360};
        constexpr uint32_t kFrames = 60;
        const auto cameraAt = [](uint32_t frame) {
            const float t = static_cast<float>(frame) / static_cast<float>(kFrames - 1);
            const float3 eye{1.8F - (1.6F * t), 1.6F, -2.2F + (0.4F * t)};
            return lookingAt(eye, {-0.2F + (0.4F * t), 1.2F, 1.0F});
        };
        FrameRunner runner(gpu, *gpuScene, kExtent);
        const auto pan = [&](bool curved) {
            HeatmapStats mirrors;
            uint64_t replaced = 0;
            FrameReadback previous;
            for (uint32_t frame = 0; frame < kFrames; ++frame) {
                FrameReadback current = runner.render(cameraAt(frame), cameraAt(frame == 0 ? 0 : frame - 1),
                                                      {.view = DebugView::MotionHeatmap,
                                                       .primarySurfaceReplacement = true,
                                                       .curvedMirrorMotion = curved});
                for (const HitRecord& hit : current.hits) {
                    replaced += hit.replaced ? 1 : 0;
                }
                if (frame > 0) {
                    mirrors.add(previous, current, true);
                }
                previous = std::move(current);
            }
            CHECK(replaced > 0);
            return mirrors;
        };
        const HeatmapStats flat = pan(false);
        const HeatmapStats curved = pan(true);
        MESSAGE(std::format("curved_mirror_back's strafe: warped mean {:.4f} with the curved motion, {:.4f} flat "
                            "(ratio {:.2f}); valid {:.3f}",
                            curved.warpedMean(), flat.warpedMean(), curved.warpedMean() / flat.warpedMean(),
                            curved.validFraction()));
        CHECK(curved.warpedMean() < 0.75 * flat.warpedMean());
    });
}

// The same through smooth glass (M10 step 2, stage 3 part 3): a 60-frame strafe in glass_room past its glass sphere
// (smooth-shaded) and cube, scored over the replaced pixels alone, with the motion from the refracting chain's paraxial
// image (passes.PrimaryRays, imageRefract) and, as the comparison, the flat unfolding (the virtual point at the path's
// length along the camera ray, RTX Remix's virtual hit). The share of hit pixels replaced is checked, so the test can't
// pass with the glass left as the hit.
TEST_CASE("the motion heatmap stays dark through glass under primary surface replacement") {
    runGpuTest([](GpuContext& gpu) {
        for (const char* scene : {"glass_room"}) {
            CAPTURE(scene);
            const scene::Package package = loadCooked(scene);
            const auto gpuScene =
                requireOk(scene::GpuScene::create(gpu.device, *gpu.resources, *gpu.frames, *gpu.pipelines, package));
            constexpr VkExtent2D kExtent{.width = 640, .height = 360};

            constexpr uint32_t kFrames = 60;
            const auto cameraAt = [](uint32_t frame) {
                const float t = static_cast<float>(frame) / static_cast<float>(kFrames - 1);
                const float3 eye{-0.6F + (1.2F * t), 1.4F, -2.2F + (0.3F * t)};
                return lookingAt(eye, {-0.1F, 1.0F, 1.0F});
            };
            FrameRunner runner(gpu, *gpuScene, kExtent);
            const auto pan = [&](bool curved) {
                HeatmapStats glass;
                uint64_t hits = 0;
                uint64_t replaced = 0;
                uint64_t crossed = 0;
                FrameReadback previous;
                for (uint32_t frame = 0; frame < kFrames; ++frame) {
                    FrameReadback current = runner.render(cameraAt(frame), cameraAt(frame == 0 ? 0 : frame - 1),
                                                          {.view = DebugView::MotionHeatmap,
                                                           .primarySurfaceReplacement = true,
                                                           .curvedMirrorMotion = curved});
                    for (const HitRecord& hit : current.hits) {
                        hits += hit.hit ? 1 : 0;
                        replaced += hit.replaced ? 1 : 0;
                    }
                    if (frame > 0) {
                        glass.add(previous, current, true);
                        crossed += crossedReplacement(previous, current, kExtent);
                    }
                    previous = std::move(current);
                }
                const double replacedShare =
                    static_cast<double>(replaced) / static_cast<double>(std::max<uint64_t>(hits, 1));
                MESSAGE(scene, ", paraxial refraction ", curved, ": ", replacedShare, " of hit pixels replaced, ",
                        crossed, " pixels kept a history across the glass's edge");
                CHECK(replacedShare >= 0.05);
                CHECK(crossed == 0);
                return glass;
            };
            const HeatmapStats flat = pan(false);
            MESSAGE(scene, ", flat unfolding: warped mean ", flat.warpedMean(), ", ratio ",
                    flat.warpedMean() / std::max(flat.unwarpedMean(), 1e-12), ", valid ", flat.validFraction());
            checkAgainstThresholds(pan(true), std::string(scene) + "_pan_glass");
        }
    });
}

// The same through a thin pane, which bends nothing: glass_seams' slab made two thin panes before its
// patterned room, in a 60-frame strafe, the paraxial image's motion against the flat unfolding's, which is exact there.
// With no plane of incidence set by a pane seen first, the paraxial motion was projected onto a zero axis, and
// everything seen through a window had none.
TEST_CASE("the motion through a thin pane seen first is the scene's own") {
    runGpuTest([](GpuContext& gpu) {
        scene::Package package = loadCooked("glass_seams");
        const auto glass = std::ranges::find(package.materials, "slab glass", &scene::Material::name);
        REQUIRE(glass != package.materials.end());
        glass->flags = (glass->flags & ~VCPT_MATERIAL_GLASS) | VCPT_MATERIAL_THIN_GLASS;
        const auto gpuScene =
            requireOk(scene::GpuScene::create(gpu.device, *gpu.resources, *gpu.frames, *gpu.pipelines, package));
        constexpr VkExtent2D kExtent{.width = 640, .height = 360};
        constexpr uint32_t kFrames = 60;
        const auto cameraAt = [](uint32_t frame) {
            const float t = static_cast<float>(frame) / static_cast<float>(kFrames - 1);
            const float3 eye{-0.2F + (0.6F * t), 0.6F, -0.2F};
            return lookingAt(eye, {0.0F, 0.45F, 1.05F});
        };
        FrameRunner runner(gpu, *gpuScene, kExtent);
        const auto pan = [&](bool curved) {
            HeatmapStats pane;
            uint64_t replaced = 0;
            FrameReadback previous;
            for (uint32_t frame = 0; frame < kFrames; ++frame) {
                FrameReadback current = runner.render(cameraAt(frame), cameraAt(frame == 0 ? 0 : frame - 1),
                                                      {.view = DebugView::MotionHeatmap,
                                                       .primarySurfaceReplacement = true,
                                                       .curvedMirrorMotion = curved});
                for (const HitRecord& hit : current.hits) {
                    replaced += hit.replaced ? 1 : 0;
                }
                if (frame > 0) {
                    pane.add(previous, current, true);
                }
                previous = std::move(current);
            }
            CHECK(replaced > 0);
            return pane;
        };
        const HeatmapStats flat = pan(false);
        const HeatmapStats paraxial = pan(true);
        MESSAGE(std::format("a strafe past a thin pane: warped mean {:.5f} with the paraxial motion, {:.5f} "
                            "flat; valid {:.3f} and {:.3f}",
                            paraxial.warpedMean(), flat.warpedMean(), paraxial.validFraction(), flat.validFraction()));
        CHECK(paraxial.warpedMean() <= 1.02 * flat.warpedMean());
        CHECK(paraxial.validFraction() >= 0.99 * flat.validFraction());
    });
}

// The heatmap on the Fox's walk with a still camera, side on: the legs swing past each other and the body, so this
// checks skinned motion from the previous frame's skinned positions. The Fox is authored in centimeters (about 155 m
// long here); the validity function's depth test is relative and the metric is per pixel, so the scale doesn't
// matter. Skipped in the regular GPU run; ctest's "gpu_fox" entry runs it.
TEST_CASE("the motion heatmap stays dark on the Fox's walk" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("fox");
        const auto gpuScene =
            requireOk(scene::GpuScene::create(gpu.device, *gpu.resources, *gpu.frames, *gpu.pipelines, package));
        constexpr VkExtent2D kExtent{.width = 640, .height = 360};
        FrameRunner runner(gpu, *gpuScene, kExtent);

        uint32_t walk = scene::kNone;
        for (uint32_t clip = 0; clip < package.animations.size(); ++clip) {
            if (package.animations[clip].name == "Walk") {
                walk = clip;
            }
        }
        REQUIRE(walk != scene::kNone);
        const float duration = scene::animationDuration(package.animations[walk]);
        REQUIRE(duration > 0.0F);

        const renderer::Camera camera = lookingAt({220.0F, 40.0F, -10.0F}, {0.0F, 40.0F, -10.0F});
        constexpr uint32_t kFrames = 60;
        constexpr float kFrameSeconds = 1.0F / 60.0F;
        HeatmapStats stats;
        FrameReadback previous;
        for (uint32_t frame = 0; frame < kFrames; ++frame) {
            gpuScene->setAnimation(
                gpuScene->packages().front(),
                {.clip = walk, .time = std::fmod(static_cast<float>(frame) * kFrameSeconds, duration)});
            FrameReadback current = runner.render(camera, camera, DebugView::MotionHeatmap);
            if (frame > 0) {
                stats.add(previous, current);
            }
            previous = std::move(current);
        }
        checkAgainstThresholds(stats, "fox_walk");
    });
}
