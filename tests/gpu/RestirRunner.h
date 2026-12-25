#pragma once

// ReSTIR DI's and the indirect path's comparisons with the reference (the design notes, steps 4 to 6;
// the design notes, "Testing"): real-time frames on one graph, averaged over each run's
// frames on the GPU, and the block-by-block comparison of K independent runs on both sides. Each side renders K runs
// (their own seeds), each the mean of F frames; per block and channel, Welch's t compares the two sets of run means,
// Šidák-corrected over the configuration's tests, as the Mitsuba comparison does. Temporal reuse correlates a run's
// frames, but each run starts without history, so the runs stay independent and their spread is an honest standard
// error. The real-time side jitters its primary rays uniformly per frame, so its mean over frames is the reference's
// box filter.

#include "GpuContext.h"
#include "GpuKernels.h"
#include "ReferenceRunner.h"
#include "common/Statistics.h"
#include "core/Math.h"
#include "core/Reservoir.h"
#include "graph/RenderGraph.h"
#include "renderer/BlueNoise.h"
#include "renderer/BsdfTables.h"
#include "renderer/FiniteCheck.h"
#include "renderer/RealtimeFrame.h"
#include "renderer/Reference.h"
#include "renderer/SceneViews.h"
#include "rhi/CommandList.h"
#include "rhi/FrameScheduler.h"
#include "rhi/ResourceManager.h"
#include "scene/GpuScene.h"
#include "scene/Package.h"
#include "shared/TestStructs.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <functional>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace vcpt::test {

using graph::Usage;

inline constexpr VkExtent2D kExtent{.width = 80, .height = 60};
inline constexpr uint32_t kBlock = 10; // 8 x 6 blocks of 10 x 10 pixels
inline constexpr uint32_t kRuns = 16;
inline constexpr uint32_t kFramesPerRun = 32; // real-time frames, and reference samples, per run
// The two sides store their points differently (the hit record's and the reservoir's barycentrics as unorm16, about
// 1e-5 of a triangle's size) and accumulate in float32: beyond the statistical bound, 1e-4 of the reference's block
// mean.
inline constexpr double kRelativePrecision = 1e-4;
// Per configuration, the chance that an unbiased renderer fails some block.
inline constexpr double kFamilyLevel = 1e-4;

// The last frame's light images and reservoirs, read back.
struct LightImages {
    std::vector<float4> diffuse;
    std::vector<float4> specular;
    std::vector<float4> direct;
    std::vector<Reservoir> candidates; // 7a's
    std::vector<Reservoir> reservoirs; // after temporal reuse and the shading's visibility
    // With RestirRunner::readGi on and ReSTIR GI at full resolution: the frame's GI reservoirs after reuse, two uint4
    // a pixel (passes.RestirCommon's GiReservoir: x_s's position bits and normal, then light, flags, W, M and age).
    std::vector<uint4> giReservoirs;
    // With RestirRunner::readDispersion on and dispersion's bands running: the frame's band words, one uint4 a pixel
    // (passes.PrimaryRays' bandLandings: three bands' landings, then the chain's key and flags).
    std::vector<uint4> dispersionWords;
    // With RealtimeSettings::historyConfidence: the last frame's history confidence per pixel, diffuse and specular.
    std::vector<float2> confidence;
    uint32_t gridCells = 0; // the light grid's cells with a pool (0 without the grid)
    // With the indirect path on: the mean of the frames' remodulated indirect light (alpha as render's), and the last
    // frame's demodulated images at the indirect resolution.
    std::vector<float4> indirectMean;
    std::vector<float4> indirectDiffuse;
    std::vector<float4> indirectSpecular;
    // With the radiance cache running and RestirRunner::readCache on: its entries after the last frame's resolve
    // (renderer::kCacheCapacity each: fingerprints, resolved light and weight, moments) and the frame's statistics
    // (VCPT_CACHE_STAT_*).
    std::vector<uint32_t> cacheFingerprints;
    std::vector<float4> cacheResolved;
    std::vector<uint2> cacheMoments;
    std::vector<uint32_t> cacheStats;
    // In the lit view: the mean of the frames' lit radiance (RealtimeFrameResources::radiance: with the denoiser, its
    // output) and the last frame's.
    std::vector<float4> litMean;
    // With the final resolve (RealtimeSettings::resolve): the mean of the frames' remodulated radiance, its input.
    std::vector<float4> remodulatedMean;
    std::vector<float4> radiance;
    // With the denoiser: the mean of its inputs (10a's demodulated diffuse and specular) over the frames, and its slow
    // histories after the last frame (rgb, history length in alpha).
    std::array<std::vector<float4>, 2> denoiseInputMean;
    std::array<std::vector<float4>, 2> history;
    // With the light guide running and RestirRunner::readGuide on: its table after the last frame (folded at that
    // frame's start): VCPT_GUIDE_CAPACITY fingerprints, and per key VCPT_GUIDE_ENTRIES emitters (plus 1) and histories,
    // and the history of the emitters it doesn't list.
    std::vector<uint32_t> guideFingerprints;
    std::vector<uint32_t> guideEmitters;
    std::vector<float2> guideHistory;
    std::vector<float2> guideUnlistedHistory;
};

// Real-time frames on one graph, the direct light averaged over each run's frames on the GPU.
class RestirRunner {
public:
    RestirRunner(GpuContext& gpu, const scene::Package& package, VkExtent2D extent = kExtent,
                 const scene::PackageDesc& desc = {.name = "scene"})
        : m_gpu(gpu)
        , m_extent(extent)
        , m_scene(createScene(gpu, package, desc))
        , m_graph(*gpu.resources, *gpu.pipelines, *gpu.bindless)
        , m_views(requireOk(renderer::SceneViews::create(*gpu.pipelines)))
        , m_realtime(requireOk(renderer::RealtimeFrame::create(*gpu.pipelines)))
        , m_tables(
              requireOk(renderer::readBsdfTables(std::filesystem::path(VCPT_DATA_DIR) / "luts" / "bsdf_tables.bin")))
        , m_tableBuffer(test::uploadBuffer(gpu, std::span<const float>(m_tables.gpuValues()), "bsdf tables"))
        , m_blueNoiseBuffer(test::uploadBuffer(
              gpu,
              std::span<const uint32_t>(
                  requireOk(renderer::readBlueNoise(std::filesystem::path(VCPT_DATA_DIR) / "noise" / "fast_noise.bin"))
                      .texels),
              "blue noise"))
        , m_accumulate(test::createKernel(gpu, "tests.AccumulateImage"))
        , m_finiteCheck(requireOk(renderer::FiniteCheck::create(*gpu.resources, *gpu.pipelines))) {
        m_graph.setSyncMode(graph::SyncMode::Precise);
        // The means accumulate in device memory, and only the final frame copies them out: read and written in
        // readback memory, across the bus every frame, they took about 340 ms a frame each at 1440p (10 times the
        // frame's own passes).
        const auto deviceMean = [&](const char* name) {
            return requireOk(gpu.resources->createBuffer(
                {.name = name, .size = pixels() * sizeof(float4), .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT}));
        };
        m_mean = deviceMean("restir mean");
        m_indirectMean = deviceMean("indirect mean");
        const auto readbackMean = [&](const char* name) {
            return requireOk(gpu.resources->createBuffer({.name = name,
                                                          .size = pixels() * sizeof(float4),
                                                          .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                                          .memory = rhi::MemoryUsage::Readback}));
        };
        m_meanReadback = readbackMean("restir mean readback");
        m_indirectMeanReadback = readbackMean("indirect mean readback");
        m_litMean = deviceMean("lit mean");
        m_litMeanReadback = readbackMean("lit mean readback");
        m_remodulatedMean = deviceMean("remodulated mean");
        m_remodulatedMeanReadback = readbackMean("remodulated mean readback");
        m_radianceReadback = readbackMean("radiance readback");
        for (size_t s = 0; s < 2; ++s) {
            m_inputMean[s] = deviceMean("denoise input mean");
            m_inputMeanReadback[s] = readbackMean("denoise input mean readback");
            m_historyReadback[s] = readbackMean("history readback");
        }
        for (rhi::BufferHandle& readback : m_readbacks) {
            readback = requireOk(gpu.resources->createBuffer({.name = "restir readback",
                                                              .size = pixels() * sizeof(float4),
                                                              .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                                              .memory = rhi::MemoryUsage::Readback}));
        }
        m_gridCells = requireOk(gpu.resources->createBuffer({.name = "grid cells readback",
                                                             .size = sizeof(uint32_t),
                                                             .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                                             .memory = rhi::MemoryUsage::Readback}));
        m_output = requireOk(gpu.resources->createImage({.name = "test output",
                                                         .format = VK_FORMAT_R8G8B8A8_UNORM,
                                                         .extent = m_extent,
                                                         .usage = VK_IMAGE_USAGE_STORAGE_BIT}));
    }
    RestirRunner(const RestirRunner&) = delete;
    RestirRunner& operator=(const RestirRunner&) = delete;
    RestirRunner(RestirRunner&&) = delete;
    RestirRunner& operator=(RestirRunner&&) = delete;
    ~RestirRunner() {
        requireOk(m_gpu.frames->waitIdle());
        m_gpu.resources->destroy(m_output);
        m_gpu.resources->destroy(m_gridCells);
        for (const rhi::BufferHandle readback : m_readbacks) {
            m_gpu.resources->destroy(readback);
        }
        m_gpu.resources->destroy(m_mean);
        m_gpu.resources->destroy(m_indirectMean);
        m_gpu.resources->destroy(m_meanReadback);
        m_gpu.resources->destroy(m_indirectMeanReadback);
        m_gpu.resources->destroy(m_litMean);
        m_gpu.resources->destroy(m_litMeanReadback);
        m_gpu.resources->destroy(m_remodulatedMean);
        m_gpu.resources->destroy(m_remodulatedMeanReadback);
        m_gpu.resources->destroy(m_radianceReadback);
        for (size_t s = 0; s < 2; ++s) {
            m_gpu.resources->destroy(m_inputMean[s]);
            m_gpu.resources->destroy(m_inputMeanReadback[s]);
            m_gpu.resources->destroy(m_historyReadback[s]);
        }
        m_gpu.resources->destroy(m_tableBuffer);
        m_gpu.resources->destroy(m_blueNoiseBuffer);
        for (const rhi::BufferHandle readback : m_cacheReadbacks) {
            if (!readback.isNull()) {
                m_gpu.resources->destroy(readback);
            }
        }
        if (!m_giReadback.isNull()) {
            m_gpu.resources->destroy(m_giReadback);
        }
        if (!m_dispersionReadback.isNull()) {
            m_gpu.resources->destroy(m_dispersionReadback);
        }
        if (!m_confidenceReadback.isNull()) {
            m_gpu.resources->destroy(m_confidenceReadback);
        }
        for (const rhi::BufferHandle readback : m_guideReadbacks) {
            if (!readback.isNull()) {
                m_gpu.resources->destroy(readback);
            }
        }
    }

    uint64_t pixels() const { return uint64_t{m_extent.width} * m_extent.height; }
    scene::GpuScene& scene() { return *m_scene; }
    // Whether render reads the radiance cache back into LightImages (off by default: about 56 MiB a call, which made
    // tests rendering one frame a call several times slower once the cache was on by default).
    void readCache(bool on) { m_readCache = on; }
    // Whether render reads the light guide's table back into LightImages (off by default: about 13 MiB a call).
    void readGuide(bool on) { m_readGuide = on; }
    // Whether render reads ReSTIR GI's reservoirs back into LightImages (off by default: 32 bytes a pixel).
    void readGi(bool on) { m_readGi = on; }
    // Whether render reads dispersion's band words back into LightImages (off by default: 16 bytes a pixel).
    void readDispersion(bool on) { m_readDispersion = on; }
    // Whether render reads anything back at all (on by default). Off, a call leaves `last` empty and returns nothing:
    // each call's readbacks and their unpacking take about 0.6 s at 1440p, so a measurement rendering one frame a call
    // reads back only the frames it checks.
    void readImages(bool on) { m_readImages = on; }
    // Whether frames with RealtimeSettings::jitter go through the app's Halton points by frame index (off by default).
    // Off, the runner's own jitter (render's `jitter`: uniform per frame, or the pixel centers) decides, whatever the
    // settings say: since M8 step 8c the jitter is on by default, and the estimators' tests integrate the pixel
    // uniformly, as the reference does, or compare pixel centers.
    void appJitter(bool on) { m_appJitter = on; }
    // Whether render first runs each frame's declarations through a sizing graph (the video memory check, decision
    // 0231) and keeps what they project against the graph's resources before the frame: lastProjection().
    void sizeFrames(bool on) { m_sizeFrames = on; }
    // The graph's barriers (precise by default).
    void syncMode(graph::SyncMode mode) { m_graph.setSyncMode(mode); }
    // Resources that hold nothing this frame filled with NaN before their first use (decision 0229).
    void poison(bool on) { m_graph.setPoison(on); }
    const graph::MemoryProjection& lastProjection() const { return m_lastProjection; }

    // The mean direct light of `frames` frames with `settings`, each frame's primary rays through one uniform jitter
    // drawn from `random` (or the pixel centers with `jitter` false; or, with appJitter and RealtimeSettings::jitter,
    // the app's Halton points by frame index), the mean squared luminance in alpha. The last
    // frame's light images land in `last`. The first frame has no history (SceneFrame::historyValid), so a call's
    // frames reuse nothing from an earlier call's, unless `continueHistory`: then they carry on from the last call,
    // whose camera is the first frame's previous one (a moving camera, one call per frame).
    std::vector<float4> render(const renderer::Camera& camera, const renderer::RealtimeSettings& settings,
                               uint32_t frames, std::mt19937& random, LightImages& last, bool jitter = true,
                               bool continueHistory = false) {
        std::uniform_real_distribution<float> uniform(0.0F, 1.0F);
        const uint32_t firstFrame = continueHistory ? m_nextFrame : 0;
        const renderer::Camera previousCamera = continueHistory ? m_lastCamera : camera;
        m_lastCamera = camera;
        m_nextFrame = firstFrame + frames;
        for (uint32_t i = 0; i < frames; ++i) {
            const bool final = i + 1 == frames && m_readImages; // the frame read back
            float2 offset = jitter
                                ? float2{std::min(uniform(random), 0.99999994F), std::min(uniform(random), 0.99999994F)}
                                : float2{0.5F, 0.5F};
            if (m_appJitter && settings.jitter) {
                offset = renderer::haltonJitter(firstFrame + i);
            }
            runFrame(m_gpu, [&](const rhi::Frame& frame) {
                if (std::optional<renderer::FiniteReport> report = m_finiteCheck.beginFrame(m_graph, frame)) {
                    m_finiteReports.push_back(std::move(*report));
                }
                const scene::SceneBindings bindings = requireOk(m_scene->declareFrame(m_graph, *frame.transient));
                renderer::SceneFrame sceneFrame{
                    .camera = camera,
                    .previousCamera = i == 0 ? previousCamera : camera,
                    .extent = m_extent,
                    .frameIndex = firstFrame + i,
                    .historyValid = i > 0 || continueHistory,
                    .jitter = offset,
                    .stillFrames = (i > 0 || continueHistory) &&
                                           renderer::sameCamera(camera, i == 0 ? previousCamera : camera) &&
                                           m_scene->version() == m_lastSceneVersion
                                       ? m_stillFrames + 1
                                       : 0,
                    .framesSinceCameraMoved = renderer::framesSinceCameraMoved(
                        camera, i == 0 ? previousCamera : camera, i > 0 || continueHistory, m_framesSinceCameraMoved),
                    .unchangedSceneFrames = renderer::unchangedSceneFrames(
                        i > 0 || continueHistory, m_scene->version() == m_lastSceneVersion, m_unchangedSceneFrames)};
                sceneFrame.indirectResolutionChanged =
                    (i > 0 || continueHistory) &&
                    renderer::RealtimeFrame::effectiveSettings(settings, sceneFrame).indirectResolution !=
                        m_indirectResolution;
                m_lastSceneVersion = m_scene->version();
                m_stillFrames = sceneFrame.stillFrames;
                m_unchangedSceneFrames = sceneFrame.unchangedSceneFrames;
                m_framesSinceCameraMoved = sceneFrame.framesSinceCameraMoved;
                const renderer::BsdfTablesBinding tables{
                    .tables = m_tables.describe(m_gpu.resources->buffer(m_tableBuffer).address),
                    .buffer = m_graph.importBuffer(m_tableBuffer)};
                if (m_sizeFrames) {
                    graph::RenderGraph sizing(*m_gpu.resources, *m_gpu.pipelines, *m_gpu.bindless,
                                              graph::GraphMode::Sizing);
                    sizing.setRenderExtent(m_extent);
                    static_cast<void>(m_realtime.declareFrame(sizing, m_views, bindings, sceneFrame, settings,
                                                              {.tables = tables.tables}, sizing.importImage(m_output)));
                    m_lastProjection = graph::projectMemory(m_graph.footprint(), requireOk(sizing.takeSizing()));
                }
                const renderer::RealtimeFrameResources resources = m_realtime.declareFrame(
                    m_graph, m_views, bindings, sceneFrame, settings, tables, m_graph.importImage(m_output),
                    {.address = m_gpu.resources->buffer(m_blueNoiseBuffer).address,
                     .buffer = m_graph.importBuffer(m_blueNoiseBuffer)});
                m_finiteCheck.declareCheck(m_graph, resources.direct, m_extent, "direct");
                m_finiteCheck.declareCheck(m_graph, resources.diffuse, m_extent, "diffuse");
                m_finiteCheck.declareCheck(m_graph, resources.specular, m_extent, "specular");
                const bool indirect = settings.indirectBounces > 0;
                const VkExtent2D indirectExtent = renderer::RealtimeFrame::indirectExtent(
                    m_extent, renderer::RealtimeFrame::effectiveSettings(settings, sceneFrame).indirectResolution);
                m_indirectResolution =
                    renderer::RealtimeFrame::effectiveSettings(settings, sceneFrame).indirectResolution;
                if (indirect) {
                    m_finiteCheck.declareCheck(m_graph, resources.indirect, m_extent, "indirect");
                    m_finiteCheck.declareCheck(m_graph, resources.indirectDiffuse, indirectExtent, "indirect diffuse");
                    m_finiteCheck.declareCheck(m_graph, resources.indirectSpecular, indirectExtent,
                                               "indirect specular");
                }
                m_finiteCheck.endFrame(m_graph);

                const auto accumulate = [&](graph::ImageRef image, rhi::BufferHandle handle,
                                            rhi::BufferHandle readback) {
                    const graph::BufferRef mean = m_graph.importBuffer(handle);
                    m_graph.addPass("accumulate",
                                    {use(image, Usage::ComputeRead),
                                     use(mean, i == 0 ? Usage::ComputeWrite : Usage::ComputeReadWrite)},
                                    [this, image, mean, i](graph::PassContext& context) -> Result<> {
                                        const shared::AccumulateImageParams params{
                                            .mean = context.buffer(mean).address,
                                            .size = {m_extent.width, m_extent.height},
                                            .image = context.image(image).storageSlot,
                                            .sampleIndex = i,
                                        };
                                        return context.commands().dispatch(
                                            m_accumulate, params, (m_extent.width + 7) / 8, (m_extent.height + 7) / 8);
                                    });
                    if (final) {
                        const graph::BufferRef destination = m_graph.importBuffer(readback);
                        m_graph.addPass(
                            "copy mean", {use(mean, Usage::TransferSrc), use(destination, Usage::TransferDst)},
                            [mean, destination, bytes = pixels() * sizeof(float4)](graph::PassContext& context) {
                                context.commands().copyBuffer(context.buffer(mean), context.buffer(destination), bytes);
                                return Result<>{};
                            });
                        m_graph.addPass("read back", {use(destination, Usage::HostRead)},
                                        [](graph::PassContext&) { return Result<>{}; });
                    }
                };
                accumulate(resources.direct, m_mean, m_meanReadback);
                if (indirect) {
                    accumulate(resources.indirect, m_indirectMean, m_indirectMeanReadback);
                }
                m_denoiseCopied = resources.denoise;
                if (m_denoiseCopied) {
                    const std::array inputs = {resources.denoiseDiffuse, resources.denoiseSpecular};
                    const std::array histories = {resources.historyDiffuse.current, resources.historySpecular.current};
                    for (size_t s = 0; s < 2; ++s) {
                        accumulate(inputs[s], m_inputMean[s], m_inputMeanReadback[s]);
                        if (final) {
                            const graph::BufferRef destination = m_graph.importBuffer(m_historyReadback[s]);
                            m_graph.addPass(
                                "copy history",
                                {use(histories[s], Usage::TransferSrc), use(destination, Usage::TransferDst)},
                                [source = histories[s], destination](graph::PassContext& context) {
                                    context.commands().copyImageToBuffer(context.image(source),
                                                                         context.buffer(destination));
                                    return Result<>{};
                                });
                            m_graph.addPass("read back", {use(destination, Usage::HostRead)},
                                            [](graph::PassContext&) { return Result<>{}; });
                        }
                    }
                }
                m_litCopied = settings.view == renderer::RealtimeView::Lit;
                if (m_litCopied) {
                    accumulate(resources.radiance, m_litMean, m_litMeanReadback);
                    m_remodulatedCopied = resources.resolve;
                    if (m_remodulatedCopied) {
                        accumulate(resources.remodulated, m_remodulatedMean, m_remodulatedMeanReadback);
                    }
                    if (final) {
                        const graph::BufferRef destination = m_graph.importBuffer(m_radianceReadback);
                        m_graph.addPass(
                            "copy radiance",
                            {use(resources.radiance, Usage::TransferSrc), use(destination, Usage::TransferDst)},
                            [source = resources.radiance, destination](graph::PassContext& context) {
                                context.commands().copyImageToBuffer(context.image(source),
                                                                     context.buffer(destination));
                                return Result<>{};
                            });
                        m_graph.addPass("read back", {use(destination, Usage::HostRead)},
                                        [](graph::PassContext&) { return Result<>{}; });
                    }
                }
                if (final) {
                    m_gridCellsCopied = settings.lightGrid && resources.lightGridCells.index != UINT32_MAX;
                    if (m_gridCellsCopied) {
                        const graph::BufferRef destination = m_graph.importBuffer(m_gridCells);
                        m_graph.addPass(
                            "copy grid cells",
                            {use(resources.lightGridCells, Usage::TransferSrc), use(destination, Usage::TransferDst)},
                            [source = resources.lightGridCells, destination](graph::PassContext& context) {
                                context.commands().copyBuffer(context.buffer(source), context.buffer(destination),
                                                              sizeof(uint32_t));
                                return Result<>{};
                            });
                        m_graph.addPass("read back", {use(destination, Usage::HostRead)},
                                        [](graph::PassContext&) { return Result<>{}; });
                    }
                    const std::array buffers = {resources.candidates, resources.reservoirs.current};
                    for (size_t c = 0; c < buffers.size(); ++c) {
                        const graph::BufferRef destination = m_graph.importBuffer(m_readbacks[3 + c]);
                        m_graph.addPass("copy reservoirs",
                                        {use(buffers[c], Usage::TransferSrc), use(destination, Usage::TransferDst)},
                                        [source = buffers[c], destination,
                                         bytes = pixels() * sizeof(uint4)](graph::PassContext& context) {
                                            context.commands().copyBuffer(context.buffer(source),
                                                                          context.buffer(destination), bytes);
                                            return Result<>{};
                                        });
                        m_graph.addPass("read back", {use(destination, Usage::HostRead)},
                                        [](graph::PassContext&) { return Result<>{}; });
                    }
                    m_cacheCopied = m_readCache && resources.cache;
                    m_giCopied =
                        m_readGi && resources.gi && settings.indirectResolution == renderer::IndirectResolution::Full;
                    if (m_giCopied) {
                        copyGi(resources);
                    }
                    m_dispersionCopied = m_readDispersion && resources.dispersion.index != graph::BufferRef{}.index;
                    if (m_dispersionCopied) {
                        copyDispersion(resources);
                    }
                    m_confidenceCopied = resources.historyConfidence;
                    if (m_confidenceCopied) {
                        copyConfidence(resources);
                    }
                    m_guideCopied = m_readGuide && resources.guide;
                    if (m_guideCopied) {
                        copyGuide(resources);
                    }
                    if (m_cacheCopied) {
                        copyCache(resources);
                    }
                    std::vector<graph::ImageRef> sources = {resources.diffuse, resources.specular, resources.direct};
                    if (indirect) {
                        sources.push_back(resources.indirectDiffuse);
                        sources.push_back(resources.indirectSpecular);
                    }
                    for (size_t c = 0; c < sources.size(); ++c) {
                        const graph::BufferRef destination = m_graph.importBuffer(m_readbacks[c < 3 ? c : c + 2]);
                        // Halved by the checkerboard, the indirect light keeps its images' size and fills the top-left
                        // quarter.
                        const VkExtent2D copied = c < 3 ? m_extent : indirectExtent;
                        m_graph.addPass("copy light",
                                        {use(sources[c], Usage::TransferSrc), use(destination, Usage::TransferDst)},
                                        [source = sources[c], destination, copied](graph::PassContext& context) {
                                            context.commands().copyImageToBuffer(context.image(source),
                                                                                 context.buffer(destination), copied);
                                            return Result<>{};
                                        });
                        m_graph.addPass("read back", {use(destination, Usage::HostRead)},
                                        [](graph::PassContext&) { return Result<>{}; });
                    }
                }
                requireOk(m_graph.execute(frame));
            });
        }
        requireOk(m_gpu.frames->waitIdle());
        if (!m_readImages) {
            last = LightImages{};
            return {};
        }
        last.diffuse = halfImage(m_readbacks[0]);
        last.specular = halfImage(m_readbacks[1]);
        last.direct = test::readBuffer<float4>(m_gpu, m_readbacks[2], pixels());
        last.candidates.clear();
        last.reservoirs.clear();
        for (const uint4& packed : test::readBuffer<uint4>(m_gpu, m_readbacks[3], pixels())) {
            last.candidates.push_back(unpackReservoir(packed));
        }
        for (const uint4& packed : test::readBuffer<uint4>(m_gpu, m_readbacks[4], pixels())) {
            last.reservoirs.push_back(unpackReservoir(packed));
        }
        last.gridCells = m_gridCellsCopied ? test::readBuffer<uint32_t>(m_gpu, m_gridCells, 1).front() : 0;
        last.litMean.clear();
        last.radiance.clear();
        last.remodulatedMean.clear();
        for (size_t s = 0; s < 2; ++s) {
            last.denoiseInputMean[s].clear();
            last.history[s].clear();
            if (m_denoiseCopied) {
                last.denoiseInputMean[s] = test::readBuffer<float4>(m_gpu, m_inputMeanReadback[s], pixels());
                last.history[s] = test::readBuffer<float4>(m_gpu, m_historyReadback[s], pixels());
            }
        }
        if (m_litCopied) {
            last.litMean = test::readBuffer<float4>(m_gpu, m_litMeanReadback, pixels());
            last.radiance = test::readBuffer<float4>(m_gpu, m_radianceReadback, pixels());
            if (m_remodulatedCopied) {
                last.remodulatedMean = test::readBuffer<float4>(m_gpu, m_remodulatedMeanReadback, pixels());
            }
        }
        last.indirectMean.clear();
        last.indirectDiffuse.clear();
        last.indirectSpecular.clear();
        last.cacheFingerprints.clear();
        last.cacheResolved.clear();
        last.cacheMoments.clear();
        last.cacheStats.clear();
        if (m_cacheCopied) {
            last.cacheFingerprints = test::readBuffer<uint32_t>(m_gpu, m_cacheReadbacks[0], renderer::kCacheCapacity);
            last.cacheResolved = test::readBuffer<float4>(m_gpu, m_cacheReadbacks[1], renderer::kCacheCapacity);
            last.cacheMoments = test::readBuffer<uint2>(m_gpu, m_cacheReadbacks[2], renderer::kCacheCapacity);
            last.cacheStats = test::readBuffer<uint32_t>(m_gpu, m_cacheReadbacks[3], VCPT_CACHE_STAT_WORDS);
        }
        last.giReservoirs.clear();
        if (m_giCopied) {
            last.giReservoirs = test::readBuffer<uint4>(m_gpu, m_giReadback, pixels() * kGiReservoirWords);
        }
        last.dispersionWords.clear();
        if (m_dispersionCopied) {
            last.dispersionWords = test::readBuffer<uint4>(m_gpu, m_dispersionReadback, pixels());
        }
        last.confidence.clear();
        if (m_confidenceCopied) {
            for (const uint32_t packed : test::readBuffer<uint32_t>(m_gpu, m_confidenceReadback, pixels())) {
                last.confidence.push_back(float2{halfToFloat(static_cast<uint16_t>(packed & 0xFFFFU)),
                                                 halfToFloat(static_cast<uint16_t>(packed >> 16U))});
            }
        }
        last.guideFingerprints.clear();
        last.guideEmitters.clear();
        last.guideHistory.clear();
        last.guideUnlistedHistory.clear();
        if (m_guideCopied) {
            last.guideUnlistedHistory = test::readBuffer<float2>(m_gpu, m_guideReadbacks[3], VCPT_GUIDE_CAPACITY);
            last.guideFingerprints = test::readBuffer<uint32_t>(m_gpu, m_guideReadbacks[0], VCPT_GUIDE_CAPACITY);
            last.guideEmitters = test::readBuffer<uint32_t>(m_gpu, m_guideReadbacks[1],
                                                            size_t{VCPT_GUIDE_CAPACITY} * VCPT_GUIDE_ENTRIES);
            last.guideHistory =
                test::readBuffer<float2>(m_gpu, m_guideReadbacks[2], size_t{VCPT_GUIDE_CAPACITY} * VCPT_GUIDE_ENTRIES);
        }
        if (settings.indirectBounces > 0) {
            const VkExtent2D indirect = renderer::RealtimeFrame::indirectExtent(m_extent, m_indirectResolution);
            const uint64_t count = uint64_t{indirect.width} * indirect.height;
            last.indirectMean = test::readBuffer<float4>(m_gpu, m_indirectMeanReadback, pixels());
            last.indirectDiffuse = halfImage(m_readbacks[5], count);
            last.indirectSpecular = halfImage(m_readbacks[6], count);
        }
        return test::readBuffer<float4>(m_gpu, m_meanReadback, pixels());
    }

    // Every NaN and Inf report so far, the frames still in flight included.
    std::vector<renderer::FiniteReport> finiteReports() {
        requireOk(m_gpu.frames->waitIdle());
        std::vector<renderer::FiniteReport> reports = m_finiteReports;
        for (renderer::FiniteReport& report : m_finiteCheck.drain()) {
            reports.push_back(std::move(report));
        }
        return reports;
    }

private:
    // Copies the light guide's table into host-visible buffers, made on first use.
    void copyGuide(const renderer::RealtimeFrameResources& resources) {
        const std::array<graph::BufferRef, 4> sources = {resources.guideFingerprints, resources.guideEmitters,
                                                         resources.guideHistory, resources.guideUnlistedHistory};
        const std::array<uint64_t, 4> sizes = {uint64_t{VCPT_GUIDE_CAPACITY} * sizeof(uint32_t),
                                               uint64_t{VCPT_GUIDE_CAPACITY} * VCPT_GUIDE_ENTRIES * sizeof(uint32_t),
                                               uint64_t{VCPT_GUIDE_CAPACITY} * VCPT_GUIDE_ENTRIES * sizeof(float2),
                                               uint64_t{VCPT_GUIDE_CAPACITY} * sizeof(float2)};
        for (size_t g = 0; g < sources.size(); ++g) {
            if (m_guideReadbacks[g].isNull()) {
                m_guideReadbacks[g] =
                    requireOk(m_gpu.resources->createBuffer({.name = "guide readback",
                                                             .size = sizes[g],
                                                             .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                                             .memory = rhi::MemoryUsage::Readback}));
            }
            const graph::BufferRef destination = m_graph.importBuffer(m_guideReadbacks[g]);
            m_graph.addPass("copy guide", {use(sources[g], Usage::TransferSrc), use(destination, Usage::TransferDst)},
                            [source = sources[g], destination, bytes = sizes[g]](graph::PassContext& context) {
                                context.commands().copyBuffer(context.buffer(source), context.buffer(destination),
                                                              bytes);
                                return Result<>{};
                            });
            m_graph.addPass("read back", {use(destination, Usage::HostRead)},
                            [](graph::PassContext&) { return Result<>{}; });
        }
    }

    // Copies the radiance cache's entries and statistics into host-visible buffers, made on first use.
    void copyGi(const renderer::RealtimeFrameResources& resources) {
        const uint64_t bytes = pixels() * kGiReservoirWords * sizeof(uint4);
        if (m_giReadback.isNull()) {
            m_giReadback = requireOk(m_gpu.resources->createBuffer({.name = "gi readback",
                                                                    .size = bytes,
                                                                    .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                                                    .memory = rhi::MemoryUsage::Readback}));
        }
        const graph::BufferRef destination = m_graph.importBuffer(m_giReadback);
        m_graph.addPass("copy gi reservoirs",
                        {use(resources.giReservoirs.current, Usage::TransferSrc), use(destination, Usage::TransferDst)},
                        [source = resources.giReservoirs.current, destination, bytes](graph::PassContext& context) {
                            context.commands().copyBuffer(context.buffer(source), context.buffer(destination), bytes);
                            return Result<>{};
                        });
        m_graph.addPass("read back", {use(destination, Usage::HostRead)},
                        [](graph::PassContext&) { return Result<>{}; });
    }

    // Copies dispersion's band words (the buffer's first uint4 a pixel; the tiles' stamps follow) into a host-visible
    // buffer, made on first use.
    void copyDispersion(const renderer::RealtimeFrameResources& resources) {
        const uint64_t bytes = pixels() * sizeof(uint4);
        if (m_dispersionReadback.isNull()) {
            m_dispersionReadback = requireOk(m_gpu.resources->createBuffer({.name = "dispersion readback",
                                                                            .size = bytes,
                                                                            .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                                                            .memory = rhi::MemoryUsage::Readback}));
        }
        const graph::BufferRef destination = m_graph.importBuffer(m_dispersionReadback);
        m_graph.addPass("copy dispersion",
                        {use(resources.dispersion, Usage::TransferSrc), use(destination, Usage::TransferDst)},
                        [source = resources.dispersion, destination, bytes](graph::PassContext& context) {
                            context.commands().copyBuffer(context.buffer(source), context.buffer(destination), bytes);
                            return Result<>{};
                        });
        m_graph.addPass("read back", {use(destination, Usage::HostRead)},
                        [](graph::PassContext&) { return Result<>{}; });
    }

    // Copies the history confidence into a host-visible buffer, made on first use.
    void copyConfidence(const renderer::RealtimeFrameResources& resources) {
        const uint64_t bytes = pixels() * sizeof(uint32_t);
        if (m_confidenceReadback.isNull()) {
            m_confidenceReadback = requireOk(m_gpu.resources->createBuffer({.name = "confidence readback",
                                                                            .size = bytes,
                                                                            .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                                                            .memory = rhi::MemoryUsage::Readback}));
        }
        const graph::BufferRef destination = m_graph.importBuffer(m_confidenceReadback);
        m_graph.addPass("copy confidence",
                        {use(resources.confidence.current, Usage::TransferSrc), use(destination, Usage::TransferDst)},
                        [source = resources.confidence.current, destination, bytes](graph::PassContext& context) {
                            context.commands().copyBuffer(context.buffer(source), context.buffer(destination), bytes);
                            return Result<>{};
                        });
        m_graph.addPass("read back", {use(destination, Usage::HostRead)},
                        [](graph::PassContext&) { return Result<>{}; });
    }

    void copyCache(const renderer::RealtimeFrameResources& resources) {
        const std::array<graph::BufferRef, 4> sources = {resources.cacheFingerprints, resources.cacheResolved,
                                                         resources.cacheMoments, resources.cacheStats};
        const std::array<uint64_t, 4> sizes = {
            uint64_t{renderer::kCacheCapacity} * sizeof(uint32_t), uint64_t{renderer::kCacheCapacity} * sizeof(float4),
            uint64_t{renderer::kCacheCapacity} * sizeof(uint2), VCPT_CACHE_STAT_WORDS * sizeof(uint32_t)};
        for (size_t c = 0; c < sources.size(); ++c) {
            if (m_cacheReadbacks[c].isNull()) {
                m_cacheReadbacks[c] =
                    requireOk(m_gpu.resources->createBuffer({.name = "cache readback",
                                                             .size = sizes[c],
                                                             .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                                             .memory = rhi::MemoryUsage::Readback}));
            }
            const graph::BufferRef destination = m_graph.importBuffer(m_cacheReadbacks[c]);
            m_graph.addPass("copy cache", {use(sources[c], Usage::TransferSrc), use(destination, Usage::TransferDst)},
                            [source = sources[c], destination, bytes = sizes[c]](graph::PassContext& context) {
                                context.commands().copyBuffer(context.buffer(source), context.buffer(destination),
                                                              bytes);
                                return Result<>{};
                            });
            m_graph.addPass("read back", {use(destination, Usage::HostRead)},
                            [](graph::PassContext&) { return Result<>{}; });
        }
    }

    // An RGBA16F image of `count` pixels (the frame's by default) copied into a buffer, as floats.
    std::vector<float4> halfImage(rhi::BufferHandle handle, uint64_t count = 0) {
        count = count != 0 ? count : pixels();
        const std::vector<uint16_t> halves = test::readBuffer<uint16_t>(m_gpu, handle, count * 4);
        std::vector<float4> values(count);
        for (size_t i = 0; i < values.size(); ++i) {
            for (size_t k = 0; k < 4; ++k) {
                values[i][k] = halfToFloat(halves[(i * 4) + k]);
            }
        }
        return values;
    }

    static float halfToFloat(uint16_t half) {
        const uint32_t sign = (half >> 15U) & 1U;
        const uint32_t exponent = (half >> 10U) & 0x1FU;
        const uint32_t mantissa = half & 0x3FFU;
        float magnitude = 0.0F;
        if (exponent == 0) {
            magnitude = std::ldexp(static_cast<float>(mantissa), -24);
        } else if (exponent == 31) {
            magnitude = mantissa == 0 ? INFINITY : NAN;
        } else {
            magnitude = std::ldexp(static_cast<float>(mantissa | 0x400U), static_cast<int>(exponent) - 25);
        }
        return sign != 0 ? -magnitude : magnitude;
    }

    GpuContext& m_gpu;
    VkExtent2D m_extent;
    std::unique_ptr<scene::GpuScene> m_scene;
    graph::RenderGraph m_graph;
    renderer::SceneViews m_views;
    renderer::RealtimeFrame m_realtime;
    renderer::BsdfTables m_tables;
    rhi::BufferHandle m_tableBuffer;
    rhi::BufferHandle m_blueNoiseBuffer;
    rhi::PipelineHandle m_accumulate;
    renderer::FiniteCheck m_finiteCheck;
    std::vector<renderer::FiniteReport> m_finiteReports;
    rhi::BufferHandle m_mean;
    rhi::BufferHandle m_indirectMean;
    rhi::BufferHandle m_meanReadback;
    rhi::BufferHandle m_indirectMeanReadback;
    rhi::BufferHandle m_litMean;
    rhi::BufferHandle m_litMeanReadback;
    rhi::BufferHandle m_radianceReadback;
    bool m_litCopied = false;
    rhi::BufferHandle m_remodulatedMean;
    rhi::BufferHandle m_remodulatedMeanReadback;
    bool m_remodulatedCopied = false;
    std::array<rhi::BufferHandle, 2> m_inputMean{};
    std::array<rhi::BufferHandle, 2> m_inputMeanReadback{};
    std::array<rhi::BufferHandle, 2> m_historyReadback{};
    bool m_denoiseCopied = false;
    renderer::IndirectResolution m_indirectResolution = renderer::IndirectResolution::Full; // the last frame's
    // diffuse, specular, direct, candidates, reservoirs, indirect diffuse, indirect specular
    std::array<rhi::BufferHandle, 7> m_readbacks{};
    std::array<rhi::BufferHandle, 4> m_cacheReadbacks{};
    bool m_readCache = false;
    bool m_readImages = true;
    bool m_appJitter = false;
    bool m_sizeFrames = false;
    graph::MemoryProjection m_lastProjection;
    bool m_readGuide = false;
    bool m_guideCopied = false;
    std::array<rhi::BufferHandle, 4> m_guideReadbacks{};
    bool m_cacheCopied = false;
    // passes.RestirCommon's kGiReservoirWords.
    static constexpr uint64_t kGiReservoirWords = 2;
    bool m_readGi = false;
    bool m_giCopied = false;
    rhi::BufferHandle m_giReadback;
    bool m_readDispersion = false;
    bool m_dispersionCopied = false;
    rhi::BufferHandle m_dispersionReadback;
    bool m_confidenceCopied = false;
    rhi::BufferHandle m_confidenceReadback;
    uint32_t m_nextFrame = 0;
    renderer::Camera m_lastCamera{};
    uint64_t m_lastSceneVersion = ~uint64_t{0}; // for SceneFrame::stillFrames
    uint32_t m_stillFrames = 0;
    uint32_t m_framesSinceCameraMoved = renderer::kCameraNeverMoved;
    uint32_t m_unchangedSceneFrames = 0; // SceneFrame::unchangedSceneFrames
    rhi::BufferHandle m_gridCells;
    bool m_gridCellsCopied = false;
    rhi::ImageHandle m_output;
};

// Per run, block and channel: [run][block][channel].
using BlockMeans = std::vector<std::vector<std::array<double, 3>>>;

inline void addBlockMeans(BlockMeans& means, const std::vector<float4>& image) {
    constexpr uint32_t kBlocksX = kExtent.width / kBlock;
    std::vector<std::array<double, 3>>& blocks =
        means.emplace_back(size_t{kBlocksX} * (kExtent.height / kBlock), std::array<double, 3>{});
    for (uint32_t y = 0; y < kExtent.height; ++y) {
        for (uint32_t x = 0; x < kExtent.width; ++x) {
            const float4& value = image[(size_t{y} * kExtent.width) + x];
            std::array<double, 3>& block = blocks[((y / kBlock) * kBlocksX) + (x / kBlock)];
            for (size_t k = 0; k < 3; ++k) {
                block[k] += value[k] / static_cast<double>(kBlock * kBlock);
            }
        }
    }
}

struct Spread {
    double mean = 0.0;
    double variance = 0.0;
};

inline Spread spread(const std::vector<double>& values) {
    Spread result;
    for (const double value : values) {
        result.mean += value;
    }
    result.mean /= static_cast<double>(values.size());
    for (const double value : values) {
        result.variance += (value - result.mean) * (value - result.mean);
    }
    result.variance /= static_cast<double>(values.size() - 1);
    return result;
}

inline double luminance(const std::array<double, 3>& value) {
    return (0.2126 * value[0]) + (0.7152 * value[1]) + (0.0722 * value[2]);
}

// One configuration: what to render, and how to set the scene up on both sides.
// The settings under which the real-time mode's light layers compare with the reference's: without primary surface
// replacement, whose mirror pixels split their light differently by definition (a replaced surface's direct light is
// the reference's indirect, through the mirror; decision 0096). Replacement is compared with the reference by the
// total instead (`ghosting: primary surface replacement against the reference (measurement)`).
inline renderer::RealtimeSettings layerComparable(renderer::RealtimeSettings settings) {
    settings.primarySurfaceReplacement = false;
    return settings;
}

struct Configuration {
    std::string scene;
    std::string name;
    renderer::RealtimeSettings settings;
    std::function<void(scene::GpuScene&)> prepare;
    // The real-time side's emitter pieces (scene::PackageDesc::emitterPieceSize). The reference keeps its triangles
    // whole, so a comparison with pieces also shows they leave the integral alone.
    float emitterPieceSize = 0.0F;
    std::optional<renderer::Camera> camera; // the package's camera when empty
};

// What compareBlocks found: the worst block in standard errors, the whole image's mean difference, and a summary.
struct BlockComparison {
    double worst = 0.0;          // the largest |difference| / standard error over blocks and channels
    double meanDifference = 0.0; // the image means' relative difference
    double meanStandardErrors = 0.0;
    std::string summary;
};

// Compares two sets of independent runs' block means, block by block and channel by channel, by Welch's t, Šidák-
// corrected over the blocks' tests at kFamilyLevel (or, with `check` false, only reports the difference: measurements
// of biased modes). `reference` is the side to agree with.
inline BlockComparison compareBlocks(const BlockMeans& ours, const BlockMeans& reference, bool check) {
    const size_t blocks = reference.front().size();
    const auto tests = static_cast<uint32_t>(blocks * 3);
    const double level = test::sidakLevel(kFamilyLevel, tests);
    double scale = 0.0;
    for (const auto& run : reference) {
        for (const auto& block : run) {
            scale += luminance(block);
        }
    }
    scale /= static_cast<double>(reference.size() * blocks);
    REQUIRE(scale > 0.0);
    double worst = 0.0;
    std::string worstName;
    for (size_t b = 0; b < blocks; ++b) {
        for (size_t k = 0; k < 3; ++k) {
            std::vector<double> oursValues;
            std::vector<double> theirs;
            for (const auto& run : ours) {
                oursValues.push_back(run[b][k]);
            }
            for (const auto& run : reference) {
                theirs.push_back(run[b][k]);
            }
            const Spread a = spread(oursValues);
            const Spread r = spread(theirs);
            const double va = a.variance / static_cast<double>(oursValues.size());
            const double vr = r.variance / static_cast<double>(theirs.size());
            const double error = std::sqrt(va + vr);
            const double difference = a.mean - r.mean;
            // Blocks with no light on either side (no variance) must agree to float rounding.
            double bound = (1e-6 * scale) + (kRelativePrecision * std::abs(r.mean));
            if (error > 0.0) {
                const double dof = (va + vr) * (va + vr) /
                                   ((va * va / static_cast<double>(oursValues.size() - 1)) +
                                    (vr * vr / static_cast<double>(theirs.size() - 1)));
                bound += test::studentTQuantile(1.0 - (0.5 * level), dof) * error;
            }
            const uint32_t blocksX = kExtent.width / kBlock;
            INFO(std::format("block ({}, {}), channel {}: ours {:.6g} ± {:.2g}, reference {:.6g} ± {:.2g}, difference "
                             "{:.3g} (bound {:.3g})",
                             b % blocksX, b / blocksX, "RGB"[k], a.mean, std::sqrt(va), r.mean, std::sqrt(vr),
                             difference, bound));
            if (check) {
                CHECK(std::abs(difference) <= bound);
            }
            if (error > 0.0 && std::abs(difference) / error > worst) {
                worst = std::abs(difference) / error;
                worstName = std::format("block ({}, {}) {}: ours {:.6g}, reference {:.6g}", b % blocksX, b / blocksX,
                                        "RGB"[k], a.mean, r.mean);
            }
        }
    }

    // The whole image's mean, as a relative difference and in standard errors: shows a small bias's sign.
    const auto imageMean = [&](const BlockMeans& runs) {
        std::vector<double> values;
        for (const auto& run : runs) {
            double sum = 0.0;
            for (const auto& block : run) {
                sum += luminance(block);
            }
            values.push_back(sum / static_cast<double>(run.size()));
        }
        return spread(values);
    };
    const Spread a = imageMean(ours);
    const Spread r = imageMean(reference);
    const double error = std::sqrt((a.variance / static_cast<double>(ours.size())) +
                                   (r.variance / static_cast<double>(reference.size())));
    BlockComparison result;
    result.worst = worst;
    result.meanDifference = (a.mean - r.mean) / r.mean;
    result.meanStandardErrors = error > 0.0 ? (a.mean - r.mean) / error : 0.0;
    result.summary =
        std::format("{} block tests (t at {:.2g} each), worst {:.2f} standard errors ({}); image mean "
                    "{:+.3f}% ({:+.1f} se)",
                    tests, level, worst, worstName, 100.0 * result.meanDifference, result.meanStandardErrors);
    return result;
}

// Renders the configuration on both sides and compares the direct light block by block (or, with `check` false, only
// reports the difference: measurements of biased modes). Returns the last real-time frame's light images for further
// checks.
inline LightImages compareWithReference(GpuContext& gpu, const Configuration& configuration, bool check = true,
                                        uint32_t runs = kRuns, BlockComparison* result = nullptr) {
    CAPTURE(configuration.name);
    const scene::Package package = loadCooked(configuration.scene);
    const renderer::Camera camera = packageCamera(package);

    BlockMeans reference;
    {
        ReferenceRunner runner(gpu, package, kExtent);
        if (configuration.prepare) {
            configuration.prepare(runner.scene());
        }
        for (uint32_t run = 0; run < runs; ++run) {
            // One bounce: the paths that end at the first bounce's hit are the whole direct layer.
            const test::Means means = runner.render(camera, {.maxBounces = 1, .seed = run}, kFramesPerRun);
            addBlockMeans(reference, means.direct);
        }
        CHECK(runner.finiteReports().empty());
    }

    BlockMeans ours;
    LightImages last;
    {
        RestirRunner runner(gpu, package, kExtent,
                            {.name = "scene", .emitterPieceSize = configuration.emitterPieceSize});
        if (configuration.prepare) {
            configuration.prepare(runner.scene());
        }
        for (uint32_t run = 0; run < runs; ++run) {
            renderer::RealtimeSettings settings = layerComparable(configuration.settings);
            settings.seed = run;
            std::mt19937 random(run);
            addBlockMeans(ours, runner.render(camera, settings, kFramesPerRun, random, last));
        }
        const std::vector<renderer::FiniteReport> reports = runner.finiteReports();
        for (const renderer::FiniteReport& report : reports) {
            INFO(std::format("{} at ({}, {})", report.check, report.x, report.y));
        }
        CHECK(reports.empty());
    }

    const BlockComparison comparison = compareBlocks(ours, reference, check);
    MESSAGE(std::format("{}: {}; {} x {} frames a side", configuration.name, comparison.summary, runs, kFramesPerRun));
    if (result != nullptr) {
        *result = comparison;
    }
    return last;
}

inline std::function<void(scene::GpuScene&)> poseMovingLights() {
    return [](scene::GpuScene& scene) {
        scene.setAnimation(scene.packages().front(), {.clip = 0, .time = 0.7F});
    };
}

// The six direct-light scenes the plan names, plus two with glossy and mirror metal, where the BSDF candidate carries
// most of the light, all in one setting.
inline std::vector<Configuration> directLightScenes(const renderer::RealtimeSettings& settings,
                                                    const std::string& suffix) {
    return {
        {.scene = "cornell_box", .name = "cornell_box" + suffix, .settings = settings},
        {.scene = "many_lights", .name = "many_lights" + suffix, .settings = settings},
        {.scene = "spotlight", .name = "spotlight" + suffix, .settings = settings},
        {.scene = "textured_emitter", .name = "textured_emitter" + suffix, .settings = settings},
        {.scene = "light_groups",
         .name = "light_groups (left tinted, right off)" + suffix,
         .settings = settings,
         .prepare =
             [](scene::GpuScene& scene) {
                 requireOk(scene.setLightGroup("left", float3{1.0F, 0.5F, 0.25F}));
                 requireOk(scene.setLightGroup("right", float3{0.0F, 0.0F, 0.0F}));
             }},
        {.scene = "moving_lights",
         .name = "moving_lights (posed at 0.7 s)" + suffix,
         .settings = settings,
         .prepare = poseMovingLights()},
        {.scene = "tiny_emitter", .name = "tiny_emitter (rough metal)" + suffix, .settings = settings},
        {.scene = "mirror_corridor",
         .name = "mirror_corridor (mirror and glossy metal)" + suffix,
         .settings = settings},
        // Anisotropic lobes (M10 step 6): the shading frame turned to the stretch, the reuse surfaces' quantized one.
        {.scene = "brushed_metal", .name = "brushed_metal" + suffix, .settings = settings},
        // Clear coats (M10 step 6): a smooth one over a diffuse base, glossy ones over metal and paint.
        {.scene = "clear_coat", .name = "clear_coat" + suffix, .settings = settings},
        // Solid glass at the camera's hit (M10 step 2, stage 3 part 2): ReSTIR DI's light there is the reflection
        // side's, shaded by the glass's own BSDF; a smooth and a rough sphere.
        {.scene = "glass_spheres", .name = "glass_spheres (smooth and rough glass)" + suffix, .settings = settings},
    };
}

} // namespace vcpt::test
