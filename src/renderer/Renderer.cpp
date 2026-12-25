#include "renderer/Renderer.h"

#include "core/Log.h"
#include "core/Parallel.h"
#include "core/Strings.h"
#include "rhi/CommandList.h"
#include "rhi/FrameScheduler.h"
#include "rhi/UiPass.h"
#include "shared/BsdfTables.h"
#include "shared/DebugStructs.h"
#include "shared/FiniteCheck.h"
#include "shared/LightBvhRefit.h"
#include "shared/LobeFilter.h"
#include "shared/Post.h"
#include "shared/Prototype.h"
#include "shared/RadianceCache.h"
#include "shared/Realtime.h"
#include "shared/Reference.h"
#include "shared/Resolve.h"
#include "shared/Scene.h"
#include "shared/ScenePasses.h"
#include "shared/Skinning.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <format>
#include <iterator>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace vcpt::renderer {

namespace {

using graph::Usage;

constexpr uint32_t kTestPatternGroupSize = 8;

uint32_t groupCount(uint32_t size, uint32_t groupSize) {
    return (size + groupSize - 1) / groupSize;
}

rhi::ImageDesc displayDesc(VkExtent2D extent) {
    return {
        .name = "display",
        .format = VK_FORMAT_R8G8B8A8_UNORM,
        .extent = extent,
        .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
    };
}

double mebibytes(uint64_t bytes) {
    return static_cast<double>(bytes) / (1024.0 * 1024.0);
}

} // namespace

std::string describeMemorySteps(const MemoryStepDown& steps) {
    std::vector<std::string> parts;
    if (steps.halfResolutionIndirect) {
        parts.emplace_back("half-resolution indirect light");
    }
    if (steps.halfPrecisionDirections) {
        parts.emplace_back("the half-precision direction history");
    }
    if (steps.renderHeight != 0) {
        parts.push_back(std::format("render height {}", steps.renderHeight));
    }
    return parts.empty() ? std::string("none") : join(parts, ", ");
}

namespace {

constexpr std::array kSharedStructLayouts = {shared::kTestPatternParamsLayout,
                                             shared::kGpuVertexAttributesLayout,
                                             shared::kGpuVertexCurvatureLayout,
                                             shared::kGpuGeometryLayout,
                                             shared::kGpuInstanceLayout,
                                             shared::kGpuMaterialLayersLayout,
                                             shared::kGpuMaterialLayout,
                                             shared::kGpuEmitterLayout,
                                             shared::kGpuAliasBinLayout,
                                             shared::kGpuLightGroupLayout,
                                             shared::kGpuLightChangeLayout,
                                             shared::kGpuLightNodeLayout,
                                             shared::kPrimaryRaysParamsLayout,
                                             shared::kDebugViewParamsLayout,
                                             shared::kMotionHeatmapParamsLayout,
                                             shared::kSkinningParamsLayout,
                                             shared::kLightBvhRefitParamsLayout,
                                             shared::kGpuBsdfTablesLayout,
                                             shared::kReferenceParamsLayout,
                                             shared::kReferenceDisplayParamsLayout,
                                             shared::kGpuFiniteReportLayout,
                                             shared::kFiniteCheckParamsLayout,
                                             shared::kPrototypeParamsLayout,
                                             shared::kReprojectionParamsLayout,
                                             shared::kReprojectionViewParamsLayout,
                                             shared::kLayerListsParamsLayout,
                                             shared::kRestirParamsLayout,
                                             shared::kGpuDenoiseLayout,
                                             shared::kGpuLightGridLayout,
                                             shared::kGpuPackedEmitterLayout,
                                             shared::kLightGridParamsLayout,
                                             shared::kGpuLightGuideLayout,
                                             shared::kLightGuideResolveParamsLayout,
                                             shared::kGpuRadianceCacheLayout,
                                             shared::kCacheResolveParamsLayout,
                                             shared::kGpuExposureStateLayout,
                                             shared::kExposureHistogramParamsLayout,
                                             shared::kExposureAdaptParamsLayout,
                                             shared::kPostParamsLayout,
                                             shared::kResolveParamsLayout,
                                             shared::kDispersionParamsLayout,
                                             shared::kLobeFilterParamsLayout};

// The pipeline batch's threads by default. A cold Backrooms start built in 12.2 s on 4, 10.4 on 8, 10.6 on 12 and 11.2
// on 16 (each thread parses the imports again, and Slang's compiles slow as threads share the cores); a cold start's
// peak memory grows by a Slang session per thread: 2.0 GB on one, 5.3 GB on 16.
constexpr uint32_t kDefaultPipelineThreads = 8;

} // namespace

Result<std::unique_ptr<Renderer>> Renderer::create(rhi::ResourceManager& resources, rhi::PipelineLibrary& pipelines,
                                                   const rhi::BindlessSet& bindless, const BsdfTables& tables,
                                                   const BlueNoise& blueNoise, const rhi::UiPass* ui,
                                                   uint32_t pipelineThreads) {
    std::unique_ptr<Renderer> renderer(new Renderer(resources, pipelines, bindless, ui));
    // Every pass's pipelines in one batch, built on every core at once (Slang is most of a cold start).
    pipelines.beginBatch();
    const Result<> passes = [&]() -> Result<> {
        auto testPattern = pipelines.createCompute({.name = "test pattern", .shader = {.module = "debug.TestPattern"}});
        if (!testPattern) {
            return std::unexpected<Error>(testPattern.error());
        }
        renderer->m_testPattern = *testPattern;
        auto sceneViews = SceneViews::create(pipelines);
        if (!sceneViews) {
            return std::unexpected<Error>(sceneViews.error());
        }
        renderer->m_sceneViews.emplace(*sceneViews);
        auto reference = Reference::create(pipelines);
        if (!reference) {
            return std::unexpected<Error>(reference.error());
        }
        renderer->m_reference.emplace(*reference);
        auto realtime = RealtimeFrame::create(pipelines);
        if (!realtime) {
            return std::unexpected<Error>(realtime.error());
        }
        renderer->m_realtime.emplace(*realtime);
        auto prototype = PrototypeFrame::create(pipelines);
        if (!prototype) {
            return std::unexpected<Error>(prototype.error());
        }
        renderer->m_prototype.emplace(*prototype);
        auto finiteCheck = FiniteCheck::create(resources, pipelines);
        if (!finiteCheck) {
            return std::unexpected<Error>(finiteCheck.error());
        }
        renderer->m_finiteCheck.emplace(*finiteCheck);
        auto post = Post::create(resources, pipelines);
        if (!post) {
            return std::unexpected<Error>(post.error());
        }
        renderer->m_post.emplace(*post);
        return {};
    }();
    const Result<> built = pipelines.finishBatch(
        pipelineThreads != 0 ? pipelineThreads : std::min(hardwareThreads(), kDefaultPipelineThreads));
    if (!passes) {
        return std::unexpected(passes.error());
    }
    if (!built) {
        return std::unexpected(built.error());
    }

    const std::vector<float> tableValues = tables.gpuValues(); // the file's tables and the sheen LTC
    auto bsdfTables = createStatic(resources, "bsdf tables", std::as_bytes(std::span(tableValues)));
    if (!bsdfTables) {
        return std::unexpected(bsdfTables.error());
    }
    renderer->m_bsdfTables = *bsdfTables;
    renderer->m_bsdfTableDesc = tables.describe(resources.buffer(bsdfTables->device).address);
    auto noise = createStatic(resources, "blue noise", std::as_bytes(std::span(blueNoise.texels)));
    if (!noise) {
        return std::unexpected(noise.error());
    }
    renderer->m_blueNoise = *noise;
    return renderer;
}

Renderer::~Renderer() {
    for (StaticBuffer* buffer : {&m_bsdfTables, &m_blueNoise}) {
        m_resources.destroy(buffer->staging);
        m_resources.destroy(buffer->device);
    }
}

Result<Renderer::StaticBuffer> Renderer::createStatic(rhi::ResourceManager& resources, const char* name,
                                                      std::span<const std::byte> bytes) {
    StaticBuffer result;
    auto device =
        resources.createBuffer({.name = name, .size = bytes.size(), .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT});
    if (!device) {
        return std::unexpected(device.error());
    }
    result.device = *device;
    auto staging = resources.createBuffer({.name = std::string(name) + " staging",
                                           .size = bytes.size(),
                                           .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                           .memory = rhi::MemoryUsage::Upload});
    if (!staging) {
        resources.destroy(result.device);
        return std::unexpected(staging.error());
    }
    result.staging = *staging;
    const rhi::Buffer& stagingBuffer = resources.buffer(*staging);
    std::memcpy(stagingBuffer.mapped, bytes.data(), bytes.size());
    if (auto flushed = resources.flush(stagingBuffer); !flushed) {
        resources.destroy(result.staging);
        resources.destroy(result.device);
        return std::unexpected(flushed.error());
    }
    return result;
}

graph::BufferRef Renderer::declareStatic(StaticBuffer& buffer, const char* uploadPass) {
    const graph::BufferRef device = m_graph.importBuffer(buffer.device);
    if (buffer.uploaded) {
        // The staging buffer's last use was last frame's upload pass.
        m_resources.destroy(buffer.staging);
        buffer.staging = {};
        return device;
    }
    const graph::BufferRef staging = m_graph.importBuffer(buffer.staging);
    m_graph.addPass(uploadPass, {use(staging, Usage::TransferSrc), use(device, Usage::TransferDst)},
                    [staging, device](graph::PassContext& context) -> Result<> {
                        context.commands().copyBuffer(context.buffer(staging), context.buffer(device),
                                                      context.buffer(device).desc.size);
                        return {};
                    });
    buffer.uploaded = true;
    return device;
}

std::span<const StructLayout> Renderer::sharedStructLayouts() {
    return kSharedStructLayouts;
}

VkExtent2D renderExtent(VkExtent2D window, uint32_t height) {
    if (height == 0 || window.height == 0) {
        return window;
    }
    double width = static_cast<double>(height) * window.width / window.height;
    double tall = height;
    // Within every desktop GPU's maxImageDimension2D, the headless --size's bound too: a tall render height in a wide
    // window took the width past it, and the frame's images failed to create. Both sides shrink, the aspect kept.
    const double largest = std::max(width, tall);
    if (largest > kMaxRenderDimension) {
        width *= kMaxRenderDimension / largest;
        tall *= kMaxRenderDimension / largest;
    }
    return {.width = std::clamp(static_cast<uint32_t>(std::lround(width)), 1U, kMaxRenderDimension),
            .height = std::clamp(static_cast<uint32_t>(std::lround(tall)), 1U, kMaxRenderDimension)};
}

VkExtent2D frameExtent(const FrameSettings& settings, VkExtent2D target) {
    const VkExtent2D window = target.width != 0 ? target : settings.windowExtent;
    return window.width != 0 ? renderExtent(window, settings.renderHeight) : settings.headlessExtent;
}

RealtimeSettings Renderer::realtimeSettings(const FrameSettings& settings, bool checking) const {
    RealtimeSettings realtime = settings.realtime;
    realtime.lightComposites = checking; // only the finite checks read them
    realtime.ev100 = m_post ? m_post->thresholdEv100(settings.post) : settings.post.ev100;
    return realtime;
}

// Decision 0231: the frame's resources come from the real-time frame's own declarations, run through the sizing graph,
// so the estimate is exact by the formats' sizes whatever the settings; the device's reading supplies what lies outside
// the graph (scene data, acceleration structures, the cache).
Result<> Renderer::fitVideoMemory(FrameSettings& settings, const rhi::Frame& frame,
                                  const scene::SceneBindings& bindings, const SceneFrame& sceneFrame, bool checking) {
    const VkExtent2D target = frame.targetImage != VK_NULL_HANDLE ? frame.targetExtent : VkExtent2D{};
    const bool windowed = target.width != 0 || settings.windowExtent.width != 0;
    const auto extentOf = [&](const FrameSettings& candidate) {
        return frameExtent(candidate, target);
    };
    // `settings` with each of `steps`' steps taken.
    const auto stepped = [&](const MemoryStepDown& steps) {
        FrameSettings result = settings;
        if (steps.halfResolutionIndirect) {
            result.realtime.indirectResolution = IndirectResolution::HalfRotating;
        }
        if (steps.halfPrecisionDirections) {
            result.realtime.denoiseHalfDirectionHistory = true;
        }
        if (steps.renderHeight != 0 && windowed) {
            result.renderHeight = steps.renderHeight;
        } else if (steps.renderHeight != 0) {
            result.headlessExtent = renderExtent(settings.headlessExtent, steps.renderHeight);
        }
        return result;
    };

    // While nothing the frame's resources depend on changed, the last check's steps stand.
    const VkExtent2D requested = extentOf(settings);
    const bool resized = requested.width != m_memoryExtent.width || requested.height != m_memoryExtent.height;
    m_memoryExtent = requested;
    MemoryKey key{.settings = RealtimeFrame::effectiveSettings(realtimeSettings(settings, checking), sceneFrame),
                  .sceneVersion = m_scene->version(),
                  .checkerboard = RealtimeFrame::checkerboardThisFrame(settings.realtime, sceneFrame),
                  .historyValid = sceneFrame.historyValid};
    key.settings.ev100 = 0.0F; // auto-exposure's reading moves every frame and sizes nothing
    if (!resized && m_memoryKey == key) {
        settings = stepped(m_memoryStepDown);
        return {};
    }
    m_memoryKey = key;

    if (!m_memoryGuard) {
        return {};
    }
    const MemoryGuard& guard = *m_memoryGuard;
    const MemoryGuard::Reading memory = guard.query();
    const uint64_t budget = guard.budgetLimit != 0 ? std::min(memory.budget, guard.budgetLimit) : memory.budget;
    const uint64_t limit = budget - (budget / kMemoryMarginDivisor);
    const std::vector<graph::ResourceFootprint> live = m_graph.footprint();
    m_sizing.setPoison(m_graph.poison());

    struct Sized {
        graph::MemoryProjection projection;
        std::vector<graph::ResourceFootprint> resources;
        uint64_t projected = 0; // in use once what the frame replaces is freed and its own resources exist
    };
    const auto size = [&](const FrameSettings& candidate) -> Result<Sized> {
        SceneFrame sized = sceneFrame;
        sized.extent = extentOf(candidate);
        m_sizing.setRenderExtent(sized.extent);
        const graph::ImageRef display = m_sizing.createImage(displayDesc(sized.extent));
        static_cast<void>(m_realtime->declareFrame(m_sizing, *m_sceneViews, bindings, sized,
                                                   realtimeSettings(candidate, checking), {.tables = m_bsdfTableDesc},
                                                   display));
        auto resources = m_sizing.takeSizing();
        if (!resources) {
            return std::unexpected(resources.error());
        }
        const graph::MemoryProjection projection = graph::projectMemory(live, *resources);
        const uint64_t freed = std::min(projection.freeable, memory.usage);
        return Sized{.projection = projection,
                     .resources = std::move(*resources),
                     .projected = memory.usage - freed + projection.added};
    };

    // The steps, in their order, each kept once taken, until the frame fits.
    MemoryStepDown steps;
    auto sized = size(settings);
    const uint64_t needed = sized ? sized->projected : 0;
    const auto fits = [&] {
        return !sized || sized->projected <= limit;
    };
    if (!fits() && settings.realtime.indirectResolution == IndirectResolution::Full) {
        steps.halfResolutionIndirect = true;
        sized = size(stepped(steps));
    }
    if (!fits() && !settings.realtime.denoiseHalfDirectionHistory) {
        steps.halfPrecisionDirections = true;
        sized = size(stepped(steps));
    }
    for (const uint32_t height : kMemoryStepHeights) {
        if (fits()) {
            break;
        }
        if (height < requested.height) {
            steps.renderHeight = height;
            sized = size(stepped(steps));
        }
    }
    if (!sized) {
        return std::unexpected(sized.error());
    }
    steps.fits = fits();
    steps.projected = sized->projected;
    steps.limit = limit;

    // What the frame replaces is freed before it creates its own when both wouldn't fit at once, and on every resize
    // (without it, a resize briefly held the old and the new sets).
    const graph::MemoryProjection& projection = sized->projection;
    if (projection.added > 0 && projection.freeable > 0 && (resized || memory.usage + projection.added > limit)) {
        if (m_graph.releaseUnmatched(sized->resources) > 0) {
            if (auto idle = guard.waitIdle(); !idle) {
                return idle;
            }
        }
    }

    const FrameSettings result = stepped(steps);
    if (resized || !steps.sameSteps(m_memoryStepDown)) {
        const VkExtent2D rendered = extentOf(result);
        if (steps.steppedDown() || !steps.fits) {
            log::warning("video memory: {} x {} needs about {:.0f} MiB of a {:.0f} MiB budget less its margin "
                         "({:.0f} MiB); stepped down to {} x {}: {}{}",
                         requested.width, requested.height, mebibytes(needed), mebibytes(budget), mebibytes(limit),
                         rendered.width, rendered.height, describeMemorySteps(steps),
                         steps.fits ? "" : " (still over: the frame may fail to allocate or page)");
        } else {
            log::info("video memory: {} x {} fits, about {:.0f} MiB of a {:.0f} MiB budget less its margin ({:.0f} "
                      "MiB); no step-down",
                      requested.width, requested.height, mebibytes(steps.projected), mebibytes(budget),
                      mebibytes(limit));
        }
    }
    m_memoryStepDown = steps;
    settings = result;
    return {};
}

Result<> Renderer::render(const rhi::Frame& frame, const FrameSettings& requested) {
    const bool presenting = frame.targetImage != VK_NULL_HANDLE;
    FrameSettings settings = requested;
    const bool checking = m_finiteChecks && m_finiteCheck.has_value();

    // The scene's declarations and the frame's place in time come before the frame's size, which the video memory
    // check may lower.
    const bool sceneShown = m_scene != nullptr && m_sceneViews.has_value();
    std::optional<scene::SceneBindings> bindings;
    SceneFrame sceneFrame;
    if (sceneShown) {
        auto declared = m_scene->declareFrame(m_graph, *frame.transient);
        if (!declared) {
            return std::unexpected(declared.error());
        }
        bindings = std::move(*declared);
        // Last frame's primary hits are this frame's history only if they're of the same scene, the camera didn't
        // cut, and last frame wrote them (the reference mode doesn't). Packages coming and going don't end it: the
        // bindings' index remaps carry what stayed (decision 0033).
        const bool historyValid =
            m_history.advance(m_scene, settings.mode != RenderMode::Reference, settings.cameraCut);
        sceneFrame = SceneFrame{
            .camera = settings.camera,
            .previousCamera = m_previousCamera.value_or(settings.camera),
            .frameIndex = m_frameIndex,
            .historyValid = historyValid,
            .jitter = settings.mode == RenderMode::Realtime && settings.realtime.jitter ? haltonJitter(m_frameIndex)
                                                                                        : float2{0.5F, 0.5F},
            .stillFrames = !(settings.subframe && m_stillFrames == 0) && historyValid && m_previousCamera.has_value() &&
                                   sameCamera(*m_previousCamera, settings.camera) &&
                                   m_previousSceneVersion == m_scene->version()
                               ? m_stillFrames + 1
                               : 0,
            .framesSinceCameraMoved =
                settings.subframe && m_framesSinceCameraMoved == 0
                    ? 0U
                    : framesSinceCameraMoved(settings.camera, m_previousCamera.value_or(settings.camera),
                                             historyValid && m_previousCamera.has_value(), m_framesSinceCameraMoved),
            .unchangedSceneFrames =
                unchangedSceneFrames(historyValid && m_previousCamera.has_value(),
                                     m_previousSceneVersion == m_scene->version(), m_unchangedSceneFrames),
        };
        m_stillFrames = sceneFrame.stillFrames;
        m_unchangedSceneFrames = sceneFrame.unchangedSceneFrames;
        m_framesSinceCameraMoved = sceneFrame.framesSinceCameraMoved;
        m_previousSceneVersion = m_scene->version();
        if (settings.mode == RenderMode::Realtime && m_realtime.has_value() && m_memoryGuard.has_value()) {
            if (auto fitted = fitVideoMemory(settings, frame, *bindings, sceneFrame, checking); !fitted) {
                return fitted;
            }
        }
    }

    const VkExtent2D extent = frameExtent(settings, presenting ? frame.targetExtent : VkExtent2D{});
    sceneFrame.extent = extent;
    m_graph.setRenderExtent(extent);
    if (checking) {
        if (std::optional<FiniteReport> report = m_finiteCheck->beginFrame(m_graph, frame)) {
            m_finiteReports.push_back(std::move(*report));
        }
    }

    const graph::ImageRef display = m_graph.createImage(displayDesc(extent));
    // Auto-exposure adapts over the time between frames, and jumps to its target after a cut, a new scene or a change
    // of mode.
    const float deltaSeconds = m_lastTimeSeconds ? settings.timeSeconds - *m_lastTimeSeconds : 0.0F;
    m_lastTimeSeconds = settings.timeSeconds;
    const bool postReset = std::exchange(m_postReset, false) || settings.cameraCut || settings.mode != m_lastMode;
    m_lastMode = settings.mode;
    const auto declarePost = [&](graph::ImageRef radiance) {
        if (m_post) {
            m_post->declare(m_graph, frame, radiance, display, extent, settings.post, deltaSeconds, postReset);
        }
    };
    if (sceneShown) {
        if (settings.mode == RenderMode::Reference && m_reference.has_value()) {
            const ReferenceFrame referenceFrame{
                .camera = settings.camera,
                .extent = extent,
                .settings = settings.reference,
                .sceneVersion = m_scene->version(),
                .tables = m_bsdfTableDesc,
                .tableBuffer = declareBsdfTables(),
            };
            const ReferenceImages images =
                m_reference->declareFrame(m_graph, *bindings, referenceFrame, settings.referenceSampleLimit);
            if (checking && images.sampled) {
                m_finiteCheck->declareCheck(m_graph, images.emission, extent, "reference: emission");
                m_finiteCheck->declareCheck(m_graph, images.direct, extent, "reference: direct");
                m_finiteCheck->declareCheck(m_graph, images.indirect, extent, "reference: indirect");
            }
            const graph::ImageRef radiance = m_graph.createImage(
                RealtimeFrame::lightImageDesc("reference radiance", extent, VK_FORMAT_R32G32B32A32_SFLOAT));
            m_reference->declareDisplay(m_graph, images, extent, settings.referenceView, radiance);
            declarePost(radiance);
            if (m_referenceCaptureRequested) {
                m_referenceCaptureRequested = false;
                declareReferenceCapture(images, extent);
            }
        } else if (settings.mode == RenderMode::Realtime && m_realtime.has_value()) {
            const RealtimeSettings realtime = realtimeSettings(settings, checking);
            const IndirectResolution indirectResolution =
                RealtimeFrame::effectiveSettings(realtime, sceneFrame).indirectResolution;
            sceneFrame.indirectResolutionChanged =
                m_lastIndirectResolution.has_value() && *m_lastIndirectResolution != indirectResolution;
            m_lastIndirectResolution = indirectResolution;
            const RealtimeFrameResources resources =
                m_realtime->declareFrame(m_graph, *m_sceneViews, *bindings, sceneFrame, realtime,
                                         {.tables = m_bsdfTableDesc, .buffer = declareBsdfTables()}, display,
                                         {.address = m_resources.buffer(m_blueNoise.device).address,
                                          .buffer = declareStatic(m_blueNoise, "blue noise upload")});
            if (settings.realtime.view == RealtimeView::Lit) {
                declarePost(resources.radiance);
            }
            if (checking && settings.realtime.view == RealtimeView::Lit) {
                m_finiteCheck->declareCheck(m_graph, resources.direct, extent, "restir: direct");
                m_finiteCheck->declareCheck(m_graph, resources.diffuse, extent, "restir: diffuse");
                m_finiteCheck->declareCheck(m_graph, resources.specular, extent, "restir: specular");
                if (resources.denoise) {
                    m_finiteCheck->declareCheck(m_graph, resources.historyDiffuse.current, extent,
                                                "denoiser: diffuse history");
                    m_finiteCheck->declareCheck(m_graph, resources.historySpecular.current, extent,
                                                "denoiser: specular history");
                }
                if (settings.realtime.indirectBounces > 0) {
                    const VkExtent2D indirect = RealtimeFrame::indirectExtent(
                        extent, RealtimeFrame::effectiveSettings(realtime, sceneFrame).indirectResolution);
                    m_finiteCheck->declareCheck(m_graph, resources.indirect, extent, "indirect");
                    m_finiteCheck->declareCheck(m_graph, resources.indirectDiffuse, indirect, "indirect: diffuse");
                    m_finiteCheck->declareCheck(m_graph, resources.indirectSpecular, indirect, "indirect: specular");
                }
            }
        } else if (settings.mode == RenderMode::Prototype && m_prototype.has_value()) {
            m_prototype->declareFrame(m_graph, *m_sceneViews, *bindings, sceneFrame, settings.fullResolutionIndirect,
                                      display);
        } else {
            m_sceneViews->declareFrame(m_graph, *bindings, sceneFrame, settings.debugView, display);
        }
        m_previousCamera = settings.camera;
    } else {
        m_history.skip();
        m_graph.addPass("test pattern", {use(display, Usage::ComputeWrite)},
                        [this, display, extent, time = settings.timeSeconds](graph::PassContext& context) -> Result<> {
                            const shared::TestPatternParams params{
                                .image = context.image(display).storageSlot,
                                .size = {extent.width, extent.height},
                                .timeSeconds = time,
                            };
                            return context.commands().dispatch(m_testPattern, params,
                                                               groupCount(extent.width, kTestPatternGroupSize),
                                                               groupCount(extent.height, kTestPatternGroupSize));
                        });
    }
    ++m_frameIndex;
    if (checking) {
        m_finiteCheck->endFrame(m_graph);
    }

    if (m_captureRequested) {
        m_captureRequested = false;
        const graph::BufferRef capture = m_graph.persistentBuffer({
            .name = "capture",
            .size = uint64_t{extent.width} * extent.height * 4,
            .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            .memory = rhi::MemoryUsage::Readback,
        });
        m_graph.addPass("capture", {use(display, Usage::TransferSrc), use(capture, Usage::TransferDst)},
                        [display, capture](graph::PassContext& context) -> Result<> {
                            context.commands().copyImageToBuffer(context.image(display), context.buffer(capture));
                            return {};
                        });
        m_graph.addPass("capture readback", {use(capture, Usage::HostRead)},
                        [](graph::PassContext&) -> Result<> { return {}; });
        m_captureBuffer = &m_graph.buffer(capture);
        m_captureExtent = extent;
    }

    if (presenting) {
        // The swapchain image arrives undefined, after the acquire semaphore's wait, and leaves ready to present.
        const graph::ImageRef target = m_graph.importImage({
            .name = "swapchain",
            .image = frame.targetImage,
            .view = frame.targetView,
            .format = frame.targetFormat,
            .extent = frame.targetExtent,
            .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
            .initial = {.layout = VK_IMAGE_LAYOUT_UNDEFINED, .stages = rhi::kAcquireWaitStage},
            .finalUsage = Usage::Present,
        });
        m_graph.addPass("present blit", {use(display, Usage::TransferSrc), use(target, Usage::TransferDst)},
                        [display, target](graph::PassContext& context) -> Result<> {
                            context.commands().blitImage(context.image(display), context.image(target));
                            return {};
                        });
        if (m_ui != nullptr) {
            m_graph.addPass("ui", {use(target, Usage::ColorAttachment)},
                            [this, target](graph::PassContext& context) -> Result<> {
                                m_ui->record(context.commands(), context.image(target));
                                return {};
                            });
        }
    } else {
        m_graph.markOutput(display);
    }

    return m_graph.execute(frame);
}

void Renderer::declareReferenceCapture(const ReferenceImages& images, VkExtent2D extent) {
    const std::array sources = {images.emission, images.direct, images.indirect};
    const std::array names = {"reference capture emission", "reference capture direct", "reference capture indirect"};
    for (size_t i = 0; i < sources.size(); ++i) {
        const graph::BufferRef capture = m_graph.persistentBuffer({
            .name = names[i],
            .size = uint64_t{extent.width} * extent.height * sizeof(float4),
            .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            .memory = rhi::MemoryUsage::Readback,
        });
        m_graph.addPass("reference capture", {use(sources[i], Usage::TransferSrc), use(capture, Usage::TransferDst)},
                        [source = sources[i], capture](graph::PassContext& context) -> Result<> {
                            context.commands().copyImageToBuffer(context.image(source), context.buffer(capture));
                            return {};
                        });
        m_graph.addPass("reference capture readback", {use(capture, Usage::HostRead)},
                        [](graph::PassContext&) -> Result<> { return {}; });
        m_referenceCaptureBuffers[i] = &m_graph.buffer(capture);
    }
    m_referenceCaptureExtent = extent;
    m_referenceCaptureSamples = m_reference ? m_reference->samples() : 0;
}

std::optional<Renderer::ReferenceCapture> Renderer::takeReferenceCapture() {
    if (m_referenceCaptureBuffers[0] == nullptr) {
        return std::nullopt;
    }
    ReferenceCapture capture{.extent = m_referenceCaptureExtent, .samples = m_referenceCaptureSamples};
    const size_t pixels = size_t{m_referenceCaptureExtent.width} * m_referenceCaptureExtent.height;
    std::array<std::vector<float4>*, 3> targets = {&capture.emission, &capture.direct, &capture.indirect};
    for (size_t i = 0; i < targets.size(); ++i) {
        if (auto invalidated = m_resources.invalidate(*m_referenceCaptureBuffers[i]); !invalidated) {
            return std::nullopt;
        }
        targets[i]->resize(pixels);
        std::memcpy(targets[i]->data(), m_referenceCaptureBuffers[i]->mapped, pixels * sizeof(float4));
        m_referenceCaptureBuffers[i] = nullptr;
    }
    return capture;
}

std::vector<FiniteReport> Renderer::drainFiniteReports() {
    std::vector<FiniteReport> reports = std::exchange(m_finiteReports, {});
    if (m_finiteCheck) {
        std::ranges::move(m_finiteCheck->drain(), std::back_inserter(reports));
    }
    return reports;
}

std::optional<Renderer::Capture> Renderer::takeCapture() {
    if (m_captureBuffer == nullptr) {
        return std::nullopt;
    }
    // Readback memory may be cached without coherence (VMA's HOST_ACCESS_RANDOM on AMD and Intel GPUs).
    if (auto invalidated = m_resources.invalidate(*m_captureBuffer); !invalidated) {
        m_captureBuffer = nullptr;
        return std::nullopt;
    }
    Capture capture{.extent = m_captureExtent};
    capture.rgba8.resize(uint64_t{m_captureExtent.width} * m_captureExtent.height * 4);
    std::memcpy(capture.rgba8.data(), m_captureBuffer->mapped, capture.rgba8.size());
    m_captureBuffer = nullptr;
    return capture;
}

} // namespace vcpt::renderer
