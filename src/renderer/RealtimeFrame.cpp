#include "renderer/RealtimeFrame.h"

#include "core/Math.h"
#include "rhi/CommandList.h"
#include "shared/DenoiseConstants.h"
#include "shared/Dispatch.h"
#include "shared/Realtime.h"
#include "shared/Resolve.h"
#include "shared/ScenePasses.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <span>
#include <vector>

namespace vcpt::renderer {

namespace {

using graph::Usage;

constexpr uint32_t kGroupSize = 8;

static_assert(static_cast<uint32_t>(RealtimeView::Lit) == VCPT_REALTIME_VIEW_LIT);
static_assert(static_cast<uint32_t>(RealtimeView::Reprojection) == VCPT_REALTIME_VIEW_REPROJECTION);
static_assert(static_cast<uint32_t>(RealtimeView::Samples) == VCPT_REALTIME_VIEW_SAMPLES);
static_assert(static_cast<uint32_t>(RealtimeView::CacheCells) == VCPT_REALTIME_VIEW_CACHE_CELLS);
static_assert(static_cast<uint32_t>(RealtimeView::CacheLight) == VCPT_REALTIME_VIEW_CACHE_LIGHT);
static_assert(static_cast<uint32_t>(RealtimeView::CacheOccupancy) == VCPT_REALTIME_VIEW_CACHE_OCCUPANCY);
static_assert(static_cast<uint32_t>(RealtimeView::IndirectEnds) == VCPT_REALTIME_VIEW_INDIRECT_ENDS);
static_assert(static_cast<uint32_t>(RealtimeView::Guide) == VCPT_REALTIME_VIEW_GUIDE);
static_assert(static_cast<uint32_t>(RealtimeView::Confidence) == VCPT_REALTIME_VIEW_CONFIDENCE);
static_assert(static_cast<uint32_t>(HistorySelection::Nearest) == VCPT_HISTORY_NEAREST);
static_assert(static_cast<uint32_t>(HistorySelection::Stochastic) == VCPT_HISTORY_STOCHASTIC);
static_assert(static_cast<uint32_t>(BiasCorrection::None) == VCPT_BIAS_CORRECTION_NONE);
static_assert(static_cast<uint32_t>(BiasCorrection::Unshadowed) == VCPT_BIAS_CORRECTION_UNSHADOWED);
static_assert(static_cast<uint32_t>(BiasCorrection::RayTraced) == VCPT_BIAS_CORRECTION_RAY_TRACED);
static_assert(static_cast<uint32_t>(IndirectResolution::HalfRotating) == VCPT_INDIRECT_HALF_ROTATING);
static_assert(static_cast<uint32_t>(IndirectResolution::HalfFixed) == VCPT_INDIRECT_HALF_FIXED);
static_assert(static_cast<uint32_t>(IndirectResolution::Full) == VCPT_INDIRECT_FULL);

// passes.Indirect's continuePaths: enough groups to fill the GPU several times over, each thread taking every stride-th
// listed path.
constexpr uint32_t kContinuationGroupSize = 64;
// Frames after the camera stops over which RealtimeSettings::motionAdaptiveLodBias brings the full LOD bias back: one
// cycle of the primary rays' 16-phase Halton jitter, which the resolve averages over the pixel.
constexpr float kLodBiasStillFrames = 16.0F;
// RealtimeSettings::pathTextureCones' share of the path's footprint (decision 0142): a tenth kept nearly all the gain
// of the whole footprint (-1.23 against -1.23 ms in the Backrooms, -0.85 against -0.99 at Sponza) for the least change.
constexpr float kPathTextureFootprint = 0.1F;
constexpr uint32_t kContinuationGroups = 2048;
// How often the glass layer's frame-stamped images are cleared, in frames: half the stamps' 16-bit wrap.
constexpr uint32_t kGlassStampClear = 32768;
constexpr uint32_t kContinuationCounts = VCPT_LAYER_PIXELS + 1; // passes.RestirCommon's kContinuation* index them

uint32_t groupCount(uint32_t size, uint32_t groupSize = kGroupSize) {
    return (size + groupSize - 1) / groupSize;
}

// A one-dimensional dispatch of `threads` threads in groups of `groupSize`, as rows of VCPT_DISPATCH_ROW_GROUPS groups
// (shared/Dispatch.h): the shader finds its index with core.ThreadTiling's rowedThread.
struct RowedGroups {
    uint32_t x = 0;
    uint32_t y = 0;
};

RowedGroups rowedGroups(uint64_t threads, uint64_t groupSize) {
    const uint64_t groups = (threads + groupSize - 1) / groupSize;
    return {.x = static_cast<uint32_t>(std::min<uint64_t>(groups, VCPT_DISPATCH_ROW_GROUPS)),
            .y = static_cast<uint32_t>((groups + VCPT_DISPATCH_ROW_GROUPS - 1) / VCPT_DISPATCH_ROW_GROUPS)};
}

// History confidence's stratum side and its gradient filter's a-trous steps (passes.HistoryConfidence; RTXDI's
// c_NumFilterPasses, and its RTXDI_GRAD_FACTOR of 3 made 4: decision 0181).
constexpr uint32_t kGradientStratum = 4;
constexpr uint32_t kGradientFilterSteps = 4; // even: the last step writes `gradients`

// History confidence's settings and buffers, as the ReSTIR parameters bind them.
struct ConfidenceBinding {
    // 7d's direct luminance (this frame's, last frame's), the gradients and their swap, the confidence (this frame's,
    // last frame's).
    std::array<graph::BufferRef, 6> buffers;
    float sensitivity;
    float darknessBias;
    float blend;
    bool on;
    bool historyValid;
};

// passes.RestirGiBoilingFilter's group side: the group whose mean a reservoir is compared with (RTXDI suggests 16).
constexpr uint32_t kGiBoilingGroupSize = 16;

// The denoiser's images and settings, as the shared parameters bind them (shared::GpuDenoise).
struct DenoiseBinding {
    bool on = false;
    graph::ImageRef inputDiffuse;
    graph::ImageRef inputSpecular;
    graph::HistoryImage historyDiffuse;
    graph::HistoryImage historySpecular;
    graph::HistoryImage fastDiffuse;
    graph::HistoryImage fastSpecular;
    std::array<graph::ImageRef, 4> filter{}; // diffuse 0 and 1, specular 0 and 1, with the spatial filter on
    graph::HistoryBuffer filterGuide;
    // With normal detail (decision 0091): 7d's, the indirect path's and 10a's irradiance vectors, 10b's history, and
    // the filter's two images (with it on).
    bool normalDetail = false;
    std::array<graph::ImageRef, 3> directions{};
    graph::HistoryImage historyDirection;
    std::array<graph::ImageRef, 2> filterDirections{};
    bool clampDebt = false;
    graph::HistoryImage clampDebts;
    shared::GpuDenoise values{};
};

DenoiseBinding denoiseBinding(const RealtimeSettings& settings, const SceneFrame& frame,
                              const RealtimeFrameResources& resources) {
    DenoiseBinding binding;
    const uint32_t still = settings.stillAccumulation && frame.stillFrames > settings.stillAccumulationDelay ? 1U : 0U;
    if (!resources.denoise) {
        // The glass layer's history reads `still` with the denoiser off too: its clip is for frames on the move.
        binding.values.still = still;
        return binding;
    }
    binding.on = true;
    binding.inputDiffuse = resources.denoiseDiffuse;
    binding.inputSpecular = resources.denoiseSpecular;
    binding.historyDiffuse = resources.historyDiffuse;
    binding.historySpecular = resources.historySpecular;
    binding.fastDiffuse = resources.fastDiffuse;
    binding.fastSpecular = resources.fastSpecular;
    binding.filter = {resources.filterDiffuse0, resources.filterDiffuse1, resources.filterSpecular0,
                      resources.filterSpecular1};
    binding.filterGuide = resources.filterGuide;
    binding.normalDetail = resources.normalDetail;
    binding.directions = {resources.directDirection, resources.indirectDirection, resources.denoiseDirection};
    binding.historyDirection = resources.historyDirection;
    binding.filterDirections = {resources.filterDirection0, resources.filterDirection1};
    binding.clampDebt = resources.clampDebt;
    binding.clampDebts = resources.clampDebts;
    const bool historyValid =
        frame.historyValid && resources.historyDiffuse.previousValid && resources.historySpecular.previousValid &&
        resources.fastDiffuse.previousValid && resources.fastSpecular.previousValid &&
        (!resources.normalDetail || resources.historyDirection.previousValid) &&
        (!resources.clampDebt || resources.clampDebts.previousValid) && resources.filterGuide.previousValid;
    binding.values = {
        .on = 1,
        .accumulate = settings.temporalAccumulation ? 1U : 0U,
        .fireflyLimit = settings.fireflyClamp && !(settings.adaptiveFireflyScale > 0.0F)
                            ? std::max(settings.fireflyLimit, 0.0F)
                            : 0.0F,
        .diffuseHistory = std::max(settings.diffuseHistory, 1U),
        .specularHistoryMin = std::max(settings.specularHistoryMin, 1U),
        .specularHistoryMax = std::max(settings.specularHistoryMax, 1U),
        .fastHistory = std::max(settings.fastHistory, 1U),
        .lightChangeHistory = settings.denoiseLightChangeHistory,
        .movingLightHistory = settings.denoiseMovingLightHistory,
        .occluderHistory = settings.denoiseOccluderHistory,
        .specularLobe = std::clamp(settings.denoiseSpecularLobe, 0.0F, 4.0F),
        .historyValid = historyValid ? 1U : 0U,
        .filterIterations = std::min(settings.spatialFilterIterations, kMaxSpatialFilterIterations),
        .filterFeedback = settings.spatialFilterFeedback ? 1U : 0U,
        .filterLuminanceSigma = std::max(settings.spatialFilterLuminanceSigma, 0.0F),
        .filterNormalPower = std::max(settings.spatialFilterNormalPower, 0.0F),
        .filterRoughnessFraction = std::max(settings.spatialFilterRoughnessFraction, 0.0F),
        .historyFixFrames = settings.spatialFilterIterations > 0 ? std::min(settings.historyFixFrames, 32U) : 0U,
        .historyFixStride = std::max(settings.historyFixStride, 1.0F),
        .antiLagSigmas = std::max(settings.antiLagSigmas, 0.0F),
        .still = still,
        .filterSymmetricStop = settings.spatialFilterSymmetricStop ? 1U : 0U,
        .filterSignals = settings.spatialFilterSignals & 3U,
        .adaptiveFireflyScale = settings.fireflyClamp ? std::max(settings.adaptiveFireflyScale, 0.0F) : 0.0F,
        .virtualMotion = !settings.specularVirtualMotion        ? 0U
                         : settings.specularCurvedVirtualMotion ? 2U
                                                                : 1U,
        .fireflyNearMirrors = settings.fireflyClampNearMirrors ? 1U : 0U,
        .motionHistory = settings.denoiseMotionHistory,
        .motionParallax = std::max(settings.denoiseMotionParallax, 0.0F),
        .pixelAngle = pixelSpreadAngle(frame.camera.verticalFov, frame.extent.height),
        .normalDetail = resources.normalDetail ? 1U : 0U,
        .normalDetailLimit = std::max(settings.denoiseNormalDetailLimit, 0.0F),
        // 0: off; 1 + the near-mirror roughness test (shared/Realtime.h).
        .virtualConfidence = settings.specularVirtualMotion && settings.specularVirtualConfidence
                                 ? 1U + static_cast<uint32_t>(settings.specularVirtualRoughness)
                                 : 0U,
        .historyFixMinification = settings.historyFixMinification ? 1U : 0U,
        .diskRadiusScale =
            std::max(settings.indirectResolution != IndirectResolution::Full ? settings.denoiseHalfResDiskScale
                                                                             : settings.denoiseDiskScale,
                     1.0F),
        .diskScaleFrames = settings.indirectResolution != IndirectResolution::Full
                               ? 0.0F
                               : std::max(settings.denoiseDiskScaleFrames, 0.0F),
        .fireflyRingStride =
            settings.indirectResolution != IndirectResolution::Full && settings.fireflyClampBlockRing ? 4U : 2U,
        .filterHistoryDeviation = settings.spatialFilterHistoryDeviation ? 1U : 0U,
        .specularLobeHistory = settings.denoiseSpecularLobeHistory ? 1U : 0U,
        .specularConfidenceCaps = settings.specularConfidenceCaps ? 1U : 0U,
        .specularHistoryClip = settings.specularHistoryClip ? 1U : 0U,
        .replacedFlags = (settings.fireflyClampCurvedMax ? VCPT_DENOISE_CURVED_RING_MAX : 0U) |
                         (settings.denoiseCurvedStillHistory && frame.still() ? VCPT_DENOISE_CURVED_STILL_HISTORY : 0U),
        .clampRepayFrames = resources.clampDebt ? std::max(settings.fireflyClampRepayFrames, 1.0F) : 0.0F,
    };
    return binding;
}

// The terminator offset's cutoff for ReSTIR (0: off). The BSDF strategy leaves the directions the offset moves to the
// light strategy (decision 0038), so without light candidates nothing would cover them: the offset is off then.
float restirTerminatorCutoff(const RealtimeSettings& settings) {
    const bool lightStrategy = settings.lightCandidates > 0;
    return settings.terminatorOffset && lightStrategy ? std::max(settings.terminatorCutoff, 0.0F) : 0.0F;
}

} // namespace

bool cacheRuns(const RealtimeSettings& settings) {
    return (settings.radianceCache && settings.indirectBounces > 0) || viewNeedsCache(settings.view);
}

namespace {

// Whether the pass that lights what the camera's first glass mirrors runs (decision 0251): where glass's own branches
// end in the radiance cache; traced as paths, they light it themselves.
bool glassFrontGathered(const RealtimeSettings& settings) {
    return settings.glassGatherCandidates > 0 && settings.cacheTermination && !settings.glassFrontPath;
}

// The radiance cache's buffers 8a and 8b write: the keys, the frame's sums and statistics.
std::vector<graph::BufferRef> cacheWrites(const RealtimeFrameResources& resources) {
    std::vector<graph::BufferRef> buffers = {resources.cacheFingerprints, resources.cacheAccumulation,
                                             resources.cacheSquares, resources.cacheStats, resources.cacheCuts};
    if (resources.cacheOverflow.index != graph::BufferRef{}.index) {
        buffers.push_back(resources.cacheOverflow);
    }
    return buffers;
}

// Whether the light grid carries the light guide's entries for each block: when the guide samples or weighs 7a's
// target.
bool guideEntriesBound(const shared::GpuLightGrid& grid) {
    return grid.guideShare > 0.0F || grid.guideTarget != 0;
}

// The light grid's buffers ReSTIR's shared parameters bind, for a pass's accesses: the marks and slots, and the light
// guide's entries (bound in every pass that binds the parameters, though only 7a reads them).
void readLightGrid(std::vector<graph::Access>& accesses, const shared::GpuLightGrid& grid,
                   const RealtimeFrameResources& resources) {
    if (grid.slotsPerCell == 0) {
        return;
    }
    accesses.push_back(use(resources.lightGridMarks, Usage::ComputeRead));
    accesses.push_back(use(resources.lightGridSlots, Usage::ComputeRead));
    if (guideEntriesBound(grid)) {
        accesses.push_back(use(resources.lightGridGuideEntries, Usage::ComputeRead));
    }
    if (grid.guideTarget != 0) {
        accesses.push_back(use(resources.lightGridSlotVisibility, Usage::ComputeRead));
    }
}

// The light guide's buffers, for the passes that bind them, when it runs.
void readLightGuide(std::vector<graph::Access>& accesses, const RealtimeFrameResources& resources) {
    if (!resources.guide) {
        return;
    }
    for (const graph::BufferRef buffer :
         {resources.guideFingerprints, resources.guideEmitters, resources.guideCounts, resources.guideUnlistedCounts}) {
        accesses.push_back(use(buffer, Usage::ComputeReadWrite));
    }
    accesses.push_back(use(resources.guideHistory, Usage::ComputeRead));
}

} // namespace

// The radiance cache's buffers (decisions 0052 and 0053): persistent across frames, cleared when one was just created
// (so on the first frame and when the clamp's overflow buffer appears) and on a cut, where nothing carries over; and
// the frame's statistics, cleared every frame.
void RealtimeFrame::declareCache(graph::RenderGraph& graph, const SceneFrame& frame, const RealtimeSettings& settings,
                                 RealtimeFrameResources& resources) {
    const auto persistent = [&](const char* name, uint64_t bytesPerEntry) {
        return graph.persistentBuffer({.name = name,
                                       .size = bytesPerEntry * kCacheCapacity,
                                       .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT});
    };
    resources.cache = true;
    resources.cacheFingerprints = persistent("cache fingerprints", sizeof(uint32_t));
    resources.cacheAccumulation = persistent("cache accumulation", VCPT_CACHE_ACCUMULATION_WORDS * sizeof(uint32_t));
    resources.cacheSquares = persistent("cache squares", sizeof(uint32_t));
    resources.cacheResolved = persistent("cache resolved", sizeof(float4));
    resources.cacheMoments = persistent("cache moments", sizeof(uint2));
    resources.cacheCuts =
        graph.persistentBuffer({.name = "cache cuts",
                                .size = uint64_t{kCacheCapacity} / VCPT_CACHE_CUTS_PER_WORD * sizeof(uint32_t),
                                .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT});
    std::vector<graph::BufferRef> buffers = {resources.cacheFingerprints, resources.cacheAccumulation,
                                             resources.cacheSquares,      resources.cacheResolved,
                                             resources.cacheMoments,      resources.cacheCuts};
    if (!settings.cacheClamp) {
        resources.cacheOverflow = persistent("cache overflow", VCPT_CACHE_ACCUMULATION_WORDS * sizeof(uint32_t));
        buffers.push_back(resources.cacheOverflow);
    }
    resources.cacheStats =
        graph.createBuffer({.name = "cache stats",
                            .size = VCPT_CACHE_STAT_WORDS * sizeof(uint32_t),
                            .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT});
    bool clear = !frame.historyValid;
    for (const graph::BufferRef buffer : buffers) {
        clear = clear || !graph.contentsValid(buffer);
    }
    std::vector<graph::Access> accesses = {use(resources.cacheStats, Usage::TransferDst)};
    if (clear) {
        for (const graph::BufferRef buffer : buffers) {
            accesses.push_back(use(buffer, Usage::TransferDst));
        }
    } else {
        buffers.clear();
    }
    graph.addPass("cache clear", std::move(accesses),
                  [stats = resources.cacheStats, buffers](graph::PassContext& context) -> Result<> {
                      context.commands().fillBuffer(context.buffer(stats), 0);
                      for (const graph::BufferRef buffer : buffers) {
                          context.commands().fillBuffer(context.buffer(buffer), 0);
                      }
                      return {};
                  });
}

Result<RealtimeFrame> RealtimeFrame::create(rhi::PipelineLibrary& pipelines) {
    struct Single {
        rhi::PipelineHandle RealtimeFrame::* member;
        rhi::ComputePipelineDesc desc;
    };
    struct Layered {
        LayeredPipeline RealtimeFrame::* member;
        rhi::ComputePipelineDesc desc;
        const char* listed = ""; // the entry point that runs its layer list (decision 0250)
    };
    const std::vector<Single> singles = {
        {.member = &RealtimeFrame::m_reprojection,
         .desc = {.name = "reprojection", .shader = {.module = "passes.Reprojection"}}},
        {.member = &RealtimeFrame::m_reprojectionView,
         .desc = {.name = "reprojection view", .shader = {.module = "passes.ReprojectionView"}}},
        {.member = &RealtimeFrame::m_lightGridMark,
         .desc = {.name = "light grid mark", .shader = {.module = "passes.LightGridMark"}}},
        {.member = &RealtimeFrame::m_lightGridBuild,
         .desc = {.name = "light grid build", .shader = {.module = "passes.LightGridBuild"}}},
        {.member = &RealtimeFrame::m_lightGuideResolve,
         .desc = {.name = "light guide resolve", .shader = {.module = "passes.LightGuideResolve"}}},
        {.member = &RealtimeFrame::m_restirEmitters,
         .desc = {.name = "restir emitters", .shader = {.module = "passes.RestirEmitters"}}},
        {.member = &RealtimeFrame::m_historyGradientFilter,
         .desc = {.name = "history gradient filter",
                  .shader = {.module = "passes.HistoryConfidence", .entryPoint = "filterGradients"}}},
        {.member = &RealtimeFrame::m_historyConfidence,
         .desc = {.name = "history confidence",
                  .shader = {.module = "passes.HistoryConfidence", .entryPoint = "confidence"}}},
        {.member = &RealtimeFrame::m_causticArguments,
         .desc = {.name = "caustic arguments",
                  .shader = {.module = "passes.Caustics", .entryPoint = "causticArguments"}}},
        {.member = &RealtimeFrame::m_glassArguments,
         .desc = {.name = "glass arguments", .shader = {.module = "passes.Indirect", .entryPoint = "glassArguments"}}},
        {.member = &RealtimeFrame::m_glassLayerHistory,
         .desc = {.name = "glass layer history",
                  .shader = {.module = "passes.Indirect", .entryPoint = "glassLayerHistory"}}},
        {.member = &RealtimeFrame::m_glassLayerFilter,
         .desc = {.name = "glass layer filter",
                  .shader = {.module = "passes.Indirect", .entryPoint = "glassLayerFilter"}}},
        {.member = &RealtimeFrame::m_restirGiBoilingFilter,
         .desc = {.name = "restir gi boiling filter", .shader = {.module = "passes.RestirGiBoilingFilter"}}},
        {.member = &RealtimeFrame::m_causticTrainingArguments,
         .desc = {.name = "caustic training arguments",
                  .shader = {.module = "passes.Caustics", .entryPoint = "causticTrainingArguments"}}},
        {.member = &RealtimeFrame::m_cacheResolve,
         .desc = {.name = "cache resolve", .shader = {.module = "passes.CacheResolve"}}},
        {.member = &RealtimeFrame::m_denoiseInput,
         .desc = {.name = "denoise input", .shader = {.module = "passes.DenoiseInput"}}},
        {.member = &RealtimeFrame::m_spatialFilter,
         .desc = {.name = "spatial filter", .shader = {.module = "passes.SpatialFilter"}}},
        {.member = &RealtimeFrame::m_spatialFilterMiddle,
         .desc = {.name = "spatial filter middle",
                  .shader = {.module = "passes.SpatialFilter", .entryPoint = "iterateMiddle"}}},
        // The disk kernel's steps (the design notes, stage 2; its last is below): pipelines of
        // their own, so the à-trous steps carry none of the disk's code (a uniform branch between the two cost them 0.3
        // ms).
        {.member = &RealtimeFrame::m_spatialFilterDiskMiddle,
         .desc = {.name = "spatial filter disk middle",
                  .shader = {.module = "passes.SpatialFilter", .entryPoint = "iterateDiskMiddle"}}},
        {.member = &RealtimeFrame::m_finalResolve,
         .desc = {.name = "final resolve", .shader = {.module = "passes.FinalResolve"}}},
        {.member = &RealtimeFrame::m_layerLists,
         .desc = {.name = "layer lists", .shader = {.module = "passes.LayerLists"}, .need = rhi::PipelineNeed::Rare}},
        {.member = &RealtimeFrame::m_lobeArguments,
         .desc = {.name = "lobe filter arguments",
                  .shader = {.module = "passes.LobeFilter", .entryPoint = "arguments"}}},
        {.member = &RealtimeFrame::m_lobePrepare,
         .desc = {.name = "lobe filter prepare", .shader = {.module = "passes.LobeFilter", .entryPoint = "prepare"}}},
        {.member = &RealtimeFrame::m_lobeDownsample,
         .desc = {.name = "lobe filter downsample",
                  .shader = {.module = "passes.LobeFilter", .entryPoint = "downsample"}}},
        {.member = &RealtimeFrame::m_lobeFilter,
         .desc = {.name = "lobe filter", .shader = {.module = "passes.LobeFilter", .entryPoint = "applyLobes"}}},
        {.member = &RealtimeFrame::m_dispersion,
         .desc = {.name = "dispersion", .shader = {.module = "passes.Dispersion"}}},
        {.member = &RealtimeFrame::m_dispersionWriteBack,
         .desc = {.name = "dispersion write back",
                  .shader = {.module = "passes.Dispersion", .entryPoint = "writeBack"}}},
        // Without the sheen's code, for scenes with no sheen (decision 0198): 0.06 ms at Sponza. The caustic variant
        // keeps it: without the sheen it went from 168 registers to 255.
        {.member = &RealtimeFrame::m_indirectContinueNoSheen,
         .desc = {.name = "indirect continue (no sheen)",
                  .shader = {.module = "passes.Indirect",
                             .entryPoint = "continuePaths",
                             .constants = {{.name = "kSceneSheen", .value = false},
                                           {.name = "kSceneLayers", .value = false}}}}},
    };
    // With the BSDF candidates finding light-only emitters (decision 0232), picked only while that switch is on.
    const std::vector<rhi::ShaderConstant> lightOnly = {{.name = "kLightOnlyCandidates", .value = true}};
    // The passes that evaluate materials' lobes.
    const std::vector<Layered> layered = {
        {.member = &RealtimeFrame::m_restirCandidates,
         .desc = {.name = "restir candidates", .shader = {.module = "passes.RestirCandidates"}}},
        {.member = &RealtimeFrame::m_restirCandidatesContinue,
         .desc = {.name = "restir candidates continue",
                  .shader = {.module = "passes.RestirCandidates", .entryPoint = "continuePixels"}}},
        {.member = &RealtimeFrame::m_restirCandidatesLightOnly,
         .desc = {.name = "restir candidates (light-only)",
                  .shader = {.module = "passes.RestirCandidates", .constants = lightOnly}}},
        {.member = &RealtimeFrame::m_restirCandidatesContinueLightOnly,
         .desc = {.name = "restir candidates continue (light-only)",
                  .shader = {.module = "passes.RestirCandidates",
                             .entryPoint = "continuePixels",
                             .constants = lightOnly}}},
        {.member = &RealtimeFrame::m_restirTemporal,
         .desc = {.name = "restir temporal", .shader = {.module = "passes.RestirTemporal"}},
         .listed = "listed"},
        {.member = &RealtimeFrame::m_restirSpatial,
         .desc = {.name = "restir spatial", .shader = {.module = "passes.RestirSpatial"}},
         .listed = "listed"},
        {.member = &RealtimeFrame::m_restirShade,
         .desc = {.name = "restir shade", .shader = {.module = "passes.RestirShade"}},
         .listed = "listed"},
        {.member = &RealtimeFrame::m_restirShadeCaustics,
         .desc = {.name = "restir shade (caustics)",
                  .shader = {.module = "passes.RestirShade", .entryPoint = "withCaustics"}},
         .listed = "listedWithCaustics"},
        {.member = &RealtimeFrame::m_historyGradients,
         .desc = {.name = "history gradients",
                  .shader = {.module = "passes.HistoryConfidence", .entryPoint = "gradients"}}},
        {.member = &RealtimeFrame::m_caustics, .desc = {.name = "caustics", .shader = {.module = "passes.Caustics"}}},
        {.member = &RealtimeFrame::m_restirResolve,
         .desc = {.name = "restir resolve", .shader = {.module = "passes.RestirResolve"}}},
        {.member = &RealtimeFrame::m_indirect, .desc = {.name = "indirect", .shader = {.module = "passes.Indirect"}}},
        {.member = &RealtimeFrame::m_indirectContinue,
         .desc = {.name = "indirect continue", .shader = {.module = "passes.Indirect", .entryPoint = "continuePaths"}}},
        {.member = &RealtimeFrame::m_indirectContinueCaustics,
         .desc = {.name = "indirect continue (caustics)",
                  .shader = {.module = "passes.Indirect", .entryPoint = "continuePathsCaustics"}}},
        {.member = &RealtimeFrame::m_glassReflections,
         .desc = {.name = "glass reflections",
                  .shader = {.module = "passes.Indirect", .entryPoint = "glassReflections"}}},
        {.member = &RealtimeFrame::m_glassReflectionsCached,
         .desc = {.name = "glass reflections (cached)",
                  .shader = {.module = "passes.Indirect", .entryPoint = "glassReflectionsCached"}}},
        {.member = &RealtimeFrame::m_glassFrontLight,
         .desc = {.name = "glass front light",
                  .shader = {.module = "passes.Indirect", .entryPoint = "glassFrontLight"}}},
        {.member = &RealtimeFrame::m_coatReflections,
         .desc = {.name = "coat reflections",
                  .shader = {.module = "passes.Indirect", .entryPoint = "coatReflections"}}},
        {.member = &RealtimeFrame::m_coatReflectionsGathered,
         .desc = {.name = "coat reflections (gathered)",
                  .shader = {.module = "passes.Indirect", .entryPoint = "coatReflectionsGathered"}}},
        {.member = &RealtimeFrame::m_restirGiShade,
         .desc = {.name = "restir gi shade", .shader = {.module = "passes.RestirGiShade"}},
         .listed = "listed"},
        {.member = &RealtimeFrame::m_restirGiTemporal,
         .desc = {.name = "restir gi temporal", .shader = {.module = "passes.RestirGiTemporal"}},
         .listed = "listed"},
        {.member = &RealtimeFrame::m_restirGiSpatial,
         .desc = {.name = "restir gi spatial", .shader = {.module = "passes.RestirGiSpatial"}},
         .listed = "listed"},
        {.member = &RealtimeFrame::m_cacheTraining,
         .desc = {.name = "cache training", .shader = {.module = "passes.CacheTraining"}}},
        {.member = &RealtimeFrame::m_cacheTrainingGlass,
         .desc = {.name = "cache training (glass)",
                  .shader = {.module = "passes.CacheTraining", .entryPoint = "withGlass"}}},
        {.member = &RealtimeFrame::m_cacheTrainingCaustics,
         .desc = {.name = "cache training (caustics)",
                  .shader = {.module = "passes.CacheTraining", .entryPoint = "withCaustics"}}},
        {.member = &RealtimeFrame::m_cacheCausticWalks,
         .desc = {.name = "cache caustic walks",
                  .shader = {.module = "passes.CacheTraining", .entryPoint = "causticWalks"}}},
        {.member = &RealtimeFrame::m_temporalAccumulation,
         .desc = {.name = "temporal accumulation", .shader = {.module = "passes.TemporalAccumulation"}}},
        {.member = &RealtimeFrame::m_spatialFilterLast,
         .desc = {.name = "spatial filter last",
                  .shader = {.module = "passes.SpatialFilter", .entryPoint = "iterateLast"}}},
        {.member = &RealtimeFrame::m_spatialFilterDiskLast,
         .desc = {.name = "spatial filter disk last",
                  .shader = {.module = "passes.SpatialFilter", .entryPoint = "iterateDiskLast"}}},
    };
    RealtimeFrame frame;
    for (const Single& row : singles) {
        rhi::ComputePipelineDesc desc = row.desc;
        desc.need = std::max(desc.need, rhi::PipelineNeed::Likely); // a row may say Rare
        auto pipeline = pipelines.createCompute(desc);
        if (!pipeline) {
            return std::unexpected(pipeline.error());
        }
        frame.*row.member = *pipeline;
    }
    for (const Layered& row : layered) {
        rhi::ComputePipelineDesc desc = row.desc;
        desc.need = rhi::PipelineNeed::Likely;
        auto pipeline = createLayered(pipelines, desc, row.listed);
        if (!pipeline) {
            return std::unexpected(pipeline.error());
        }
        frame.*row.member = *pipeline;
    }
    return frame;
}

bool RealtimeFrame::checkerboardThisFrame(const RealtimeSettings& settings, const SceneFrame& frame) {
    return settings.checkerboard == Checkerboard::Always ||
           // The displayed frame's motion: a subframe has the camera of the one before it, but counts as moving with it
           // (decision 0226), so every subframe of a moving frame traces at one resolution.
           (settings.checkerboard == Checkerboard::Moving && frame.framesSinceCameraMoved == 0);
}

RealtimeSettings RealtimeFrame::effectiveSettings(const RealtimeSettings& settings, const SceneFrame& frame) {
    RealtimeSettings effective = settings;
    if (checkerboardThisFrame(settings, frame) && effective.indirectResolution == IndirectResolution::Full) {
        effective.indirectResolution = IndirectResolution::HalfRotating;
    }
    return effective;
}

VkExtent2D RealtimeFrame::indirectExtent(VkExtent2D extent, IndirectResolution resolution) {
    if (resolution == IndirectResolution::Full) {
        return extent;
    }
    return {.width = (extent.width + 1) / 2, .height = (extent.height + 1) / 2};
}

rhi::BufferDesc RealtimeFrame::reprojectionBufferDesc(VkExtent2D extent) {
    return {
        .name = "reprojection",
        .size = uint64_t{extent.width} * extent.height * sizeof(uint32_t),
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT, // copied out by tests
    };
}

rhi::BufferDesc RealtimeFrame::reservoirBufferDesc(const char* name, VkExtent2D extent) {
    return {
        .name = name,
        .size = uint64_t{extent.width} * extent.height * sizeof(uint4),
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT, // copied out by tests
    };
}

rhi::ImageDesc RealtimeFrame::lightImageDesc(const char* name, VkExtent2D extent, VkFormat format) {
    return {
        .name = name,
        .format = format,
        .extent = extent,
        .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, // copied out by tests
    };
}

namespace {

// How the light through two smooth glass faces reaches the camera's hit (RestirParams::causticMnee, VCPT_CAUSTICS_*):
// only where some material is glass; manifold samples when RealtimeSettings::causticMnee is on, shared by MIS with the
// indirect path where there is one (decision 0174); else the radiance cache's caustic cells with causticCache, where
// the cache runs (decision 0176).
uint32_t causticMode(bool glass, const RealtimeSettings& settings) {
    if (!glass) {
        return VCPT_CAUSTICS_OFF;
    }
    if (settings.causticMnee) {
        return settings.indirectBounces > 0 ? VCPT_CAUSTICS_MNEE : VCPT_CAUSTICS_MNEE_ALONE;
    }
    return settings.causticCache && cacheRuns(settings) ? VCPT_CAUSTICS_CACHE : VCPT_CAUSTICS_OFF;
}

// Primary surface replacement's records (M8 step 9), read beside the hit records by every pass that rebuilds a pixel's
// surface from them; nothing with replacement off.
void useReplacements(std::vector<graph::Access>& accesses, const RealtimeFrameResources& resources) {
    if (resources.replacements.index != graph::BufferRef{}.index) {
        accesses.push_back(use(resources.replacements, Usage::ComputeRead));
    }
}

} // namespace

RealtimeFrameResources RealtimeFrame::declareFrame(graph::RenderGraph& graph, const SceneViews& views,
                                                   const scene::SceneBindings& scene, const SceneFrame& frame,
                                                   const RealtimeSettings& requested, const BsdfTablesBinding& tables,
                                                   graph::ImageRef output, const BlueNoiseBinding& noise) const {
    const RealtimeSettings settings = effectiveSettings(requested, frame);
    RealtimeFrameResources resources{
        .hits = graph.historyBuffer(SceneViews::hitBufferDesc(frame.extent)),
        .motion = graph.createImage(SceneViews::motionImageDesc(frame.extent)),
        .reprojection = graph.createBuffer(reprojectionBufferDesc(frame.extent)),
    };
    // Caustics by manifold next event estimation (decision 0174): ReSTIR shade lists the pixels whose light sample's
    // seed crosses glass, and passes.Caustics walks those alone.
    // With the radiance cache's caustic cells (decisions 0176 and 0177) the list's second four words count the
    // training vertices whose estimate needs a walk, 28 words each after ReSTIR shade's pixels, for the cache's caustic
    // walks. Training fills them for the camera's hit (causticCache), or for paths that end in the cache
    // (causticCachePaths) beside manifold samples at the camera's hit.
    // None in the reprojection view, which ends after its own pass: the caustic list it would clear goes unread.
    resources.caustics =
        settings.view == RealtimeView::Reprojection ? VCPT_CAUSTICS_OFF : causticMode(scene.glass, settings);
    resources.causticCachePaths =
        settings.causticCachePaths && cacheRuns(settings) &&
        (resources.caustics == VCPT_CAUSTICS_MNEE || resources.caustics == VCPT_CAUSTICS_CACHE);
    resources.causticTwins = resources.caustics == VCPT_CAUSTICS_CACHE || resources.causticCachePaths;
    if (resources.caustics != VCPT_CAUSTICS_OFF) {
        const uint32_t tile = std::clamp(settings.cacheTrainingTile, kMinCacheTrainingTile, kMaxCacheTrainingTile);
        const uint64_t trainingPaths = uint64_t{2} * ((frame.extent.width + tile - 1) / tile) *
                                       ((frame.extent.height + tile - 1) / tile); // with the disocclusion boost
        resources.causticList =
            graph.createBuffer({.name = "caustic list",
                                .size = 8 * sizeof(uint32_t),
                                .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT});
        resources.causticPixels = graph.createBuffer(
            {.name = "caustic pixels",
             .size =
                 ((resources.caustics == VCPT_CAUSTICS_CACHE ? 0 : uint64_t{frame.extent.width} * frame.extent.height) +
                  (resources.causticTwins ? trainingPaths * 28 : 0)) *
                 sizeof(uint32_t)});
        graph.addPass("caustic list clear", {use(resources.causticList, Usage::TransferDst)},
                      [list = resources.causticList](graph::PassContext& context) -> Result<> {
                          context.commands().fillBuffer(context.buffer(list), 0);
                          return {};
                      });
    }
    MirrorReplacement replacement;
    if (settings.primarySurfaceReplacement) {
        resources.replacements = graph.createBuffer(SceneViews::replacementBufferDesc(frame.extent));
        replacement = {.records = resources.replacements,
                       .mirrors = kReplacementMirrors,
                       .maxAlpha = settings.replaceMaxAlpha,
                       .glassEtaMin = tables.tables.etaMin,
                       .glassEtaMax = tables.tables.etaMax};
        replacement.flags =
            (settings.curvedMirrorMotion ? 0U : VCPT_REPLACE_FLAT_MOTION) |
            (settings.materialMirrors ? VCPT_REPLACE_MATERIALS : 0U) |
            (settings.storedMetalMirrors ? VCPT_REPLACE_STORED_METAL : 0U) |
            (settings.partlyMirrorReplacement ? VCPT_REPLACE_PARTLY_MIRRORS : 0U) |
            (settings.vertexCurvature ? VCPT_REPLACE_VERTEX_CURVATURE : 0U) |
            (settings.glassReplacement ? VCPT_REPLACE_GLASS : 0U) |
            (settings.glassReplacement && settings.glassInMirrors ? VCPT_REPLACE_GLASS_IN_MIRRORS : 0U) |
            (settings.dispersionPixelJitter ? VCPT_REPLACE_DISPERSION_PIXEL_JITTER : 0U);
        // The glass's leftover light (passes.Indirect's glassReflections) is added to the lit view, and its path is
        // the indirect path's; only where some material is glass, solid or thin (a pane's reflection, M10 step 3). A
        // smooth clear coat's reflection takes the same layer (decision 0238).
        const bool glassLight =
            (scene.glass || scene.thinGlass) && settings.glassReplacement && settings.glassReflections;
        const bool coatLight = scene.smoothCoat && settings.coatReflections && settings.glassLayerHistory;
        if ((glassLight || coatLight) && settings.view == RealtimeView::Lit && settings.indirectBounces > 0) {
            resources.coatLayer = coatLight;
            const uint64_t pixels = uint64_t{frame.extent.width} * frame.extent.height;
            resources.glassList =
                graph.createBuffer({.name = "glass list",
                                    .size = 4 * sizeof(uint32_t),
                                    .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT});
            resources.glassPixels = graph.createBuffer({.name = "glass pixels", .size = pixels * sizeof(uint32_t)});
            graph.addPass("glass list clear", {use(resources.glassList, Usage::TransferDst)},
                          [list = resources.glassList](graph::PassContext& context) -> Result<> {
                              context.commands().fillBuffer(context.buffer(list), 0);
                              return {};
                          });
            if (glassLight) {
                resources.glassHits = // two sources a pixel, each a face and its view through mirrors (decision 0203)
                    graph.createBuffer({.name = "glass hits", .size = pixels * 16 * sizeof(uint32_t)});
                replacement.glassHits = resources.glassHits;
                replacement.glassList = resources.glassList;
                replacement.glassPixels = resources.glassPixels;
            }
            // The leftover light's layer and its history (the design notes, stage 1): written only at glass
            // pixels, so the history's frame stamps, not a clear, tell which pixels hold last frame's.
            if (settings.glassLayerHistory) {
                resources.glassLayer = graph.createBuffer({.name = "glass layer", .size = pixels * sizeof(float4)});
                resources.glassFaces =
                    graph.historyBuffer({.name = "glass faces", .size = pixels * 4 * sizeof(uint32_t)});
                resources.glassHistory = graph.historyBuffer({.name = "glass history",
                                                              .size = pixels * 2 * sizeof(uint32_t),
                                                              .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT});
                // The frame stamps are the frame index modulo 65,535, plus 1 (never the clears' 0): a pixel glass
                // once and not since would match again 65,535 frames on. Each image is cleared when made and once every
                // kGlassStampClear frames (the history's two on consecutive frames), so no stamp lives that long.
                const bool stampClear = frame.frameIndex % kGlassStampClear < 2;
                if (!graph.contentsValid(resources.glassHistory.current) || stampClear) {
                    graph.addPass("glass history clear", {use(resources.glassHistory.current, Usage::TransferDst)},
                                  [images = resources.glassHistory.current](graph::PassContext& context) -> Result<> {
                                      context.commands().fillBuffer(context.buffer(images), 0);
                                      return {};
                                  });
                }
                if (settings.glassLayerFacetKeys) {
                    resources.glassKeys = graph.createBuffer({.name = "glass keys", .size = pixels * sizeof(uint32_t)});
                }
                if (settings.glassLayerFilterSteps > 0) {
                    // Two images, the filter's steps ping-ponging. Persistent and cleared when made: a pixel that is
                    // never glass is never written, and its frame stamp must not match by chance. It outlives frames
                    // without the layer, which free the history (so a history without last frame's means a gap):
                    // cleared then too, or a gap over the periodic clear would keep stamps to their wrap.
                    resources.glassFilter = graph.persistentBuffer({.name = "glass filter",
                                                                    .size = 2 * pixels * 2 * sizeof(uint32_t),
                                                                    .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT});
                    if (!graph.contentsValid(resources.glassFilter) || !resources.glassHistory.previousValid ||
                        frame.frameIndex % kGlassStampClear == 0) {
                        graph.addPass("glass filter clear", {use(resources.glassFilter, Usage::TransferDst)},
                                      [images = resources.glassFilter](graph::PassContext& context) -> Result<> {
                                          context.commands().fillBuffer(context.buffer(images), 0);
                                          return {};
                                      });
                    }
                }
            }
        }
        // Dispersion's bands (decision 0200): the lit view through glass, resampled before the final resolve.
        if (scene.dispersion && settings.dispersionBands && settings.glassReplacement &&
            settings.view == RealtimeView::Lit) {
            const uint64_t pixels = uint64_t{frame.extent.width} * frame.extent.height;
            resources.dispersion = graph.createBuffer(
                {.name = "dispersion bands",
                 .size = (pixels + (uint64_t{groupCount(frame.extent.width)} * groupCount(frame.extent.height))) * 4 *
                         sizeof(uint32_t),                    // and the tiles' stamps
                 .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT}); // tests copy the band words out
            replacement.dispersion = resources.dispersion;
            if (resources.glassHits.index != graph::BufferRef{}.index) {
                resources.glassLeftover = graph.createBuffer({.name = "glass leftover",
                                                              .size = pixels * sizeof(uint32_t),
                                                              .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT});
                graph.addPass("glass leftover clear", {use(resources.glassLeftover, Usage::TransferDst)},
                              [leftover = resources.glassLeftover](graph::PassContext& context) -> Result<> {
                                  context.commands().fillBuffer(context.buffer(leftover), 0);
                                  return {};
                              });
            }
            // Each band's wavelength steps across it by the golden ratio's fraction a frame (an additive recurrence:
            // evenly spread over any run of frames).
            const double golden = 0.6180339887498949;
            replacement.dispersionJitter =
                static_cast<float>(std::fmod(0.5 + (golden * static_cast<double>(frame.frameIndex)), 1.0));
        }
        // Past near-mirrors, in the lit view (decision 0130), the materials' own cutoffs included (decision 0157):
        // with none on screen the lobe filter's indirect dispatches run no groups (decision 0136).
        if ((settings.replaceMaxAlpha > kReplacementMaxAlpha || settings.materialMirrors) &&
            settings.view == RealtimeView::Lit) {
            replacement.flags |= (settings.replacementGlow ? VCPT_REPLACE_GLOW : 0U) |
                                 (settings.specularAntialiasing ? VCPT_REPLACE_FOOTPRINT : 0U);
            replacement.glowMaxSide = std::clamp(settings.glowMaxSide, 2U, 32U);
            if (settings.lobeFilter) {
                replacement.flags |= VCPT_REPLACE_LOBE;
                // Moving frames only: on still ones the resolve accumulates the jittered rays over the pixel, the
                // footprint average itself, which the widened lobe would blur a second time.
                const bool resolveAverages = settings.resolveStillAccumulation && frame.still();
                replacement.pixelLobe = resolveAverages ? 0.0F : std::max(settings.lobePixelFootprint, 0.0F);
                resources.lobe =
                    graph.createImage(lightImageDesc("replacement lobe", frame.extent, VK_FORMAT_R16G16B16A16_SFLOAT));
                replacement.lobe = resources.lobe;
                static constexpr std::array<const char*, VCPT_LOBE_MAX_LEVELS + 1> kLevelNames = {
                    "lobe pyramid 0", "lobe pyramid 1", "lobe pyramid 2", "lobe pyramid 3",
                    "lobe pyramid 4", "lobe pyramid 5", "lobe pyramid 6", "lobe pyramid 7",
                    "lobe pyramid 8", "lobe pyramid 9", "lobe pyramid 10"};
                static constexpr std::array<std::array<const char*, VCPT_LOBE_MAX_LEVELS + 1>, 3> kMomentNames = {{
                    {"facet moments x 0", "facet moments x 1", "facet moments x 2", "facet moments x 3",
                     "facet moments x 4", "facet moments x 5", "facet moments x 6", "facet moments x 7",
                     "facet moments x 8", "facet moments x 9", "facet moments x 10"},
                    {"facet moments y 0", "facet moments y 1", "facet moments y 2", "facet moments y 3",
                     "facet moments y 4", "facet moments y 5", "facet moments y 6", "facet moments y 7",
                     "facet moments y 8", "facet moments y 9", "facet moments y 10"},
                    {"facet moments z 0", "facet moments z 1", "facet moments z 2", "facet moments z 3",
                     "facet moments z 4", "facet moments z 5", "facet moments z 6", "facet moments z 7",
                     "facet moments z 8", "facet moments z 9", "facet moments z 10"},
                }};
                VkExtent2D extent = frame.extent;
                for (uint32_t level = 0; level <= VCPT_LOBE_MAX_LEVELS; ++level) {
                    if (level > 0) {
                        if (std::max(extent.width, extent.height) < 4) {
                            break; // the next level would be a texel or two
                        }
                        extent = {.width = (extent.width + 1) / 2, .height = (extent.height + 1) / 2};
                        resources.lobeLevels = level;
                    }
                    resources.lobePyramid.at(level) = graph.createImage({
                        .name = kLevelNames.at(level),
                        .format = VK_FORMAT_R16G16B16A16_SFLOAT,
                        .extent = extent,
                        .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                    });
                    for (uint32_t axis = 0; axis < 3 && settings.lobeFilterFacets; ++axis) {
                        resources.momentPyramids.at(axis).at(level) = graph.createImage({
                            .name = kMomentNames.at(axis).at(level),
                            .format = VK_FORMAT_R16G16B16A16_SFLOAT,
                            .extent = extent,
                            .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                        });
                    }
                }
                if (settings.lobeFilterFacets) {
                    resources.facets =
                        graph.createImage(lightImageDesc("mirror facets", frame.extent, VK_FORMAT_R16G16B16A16_SFLOAT));
                    replacement.flags |= VCPT_REPLACE_FACETS;
                    replacement.facets = resources.facets;
                }
            }
            if ((replacement.flags & (VCPT_REPLACE_GLOW | VCPT_REPLACE_LOBE)) != 0) {
                // The lobe filter's passes dispatch indirectly, by whether any pixel is replaced past a near-mirror
                // (passes.LobeFilter's arguments): without one, away from the metal, they cost nothing. One word for
                // the frame, then one per tile (VCPT_LOBE_TILE), for prepare's and the filter's skips within it.
                const uint64_t tiles = uint64_t{(frame.extent.width + VCPT_LOBE_TILE - 1) / VCPT_LOBE_TILE} *
                                       ((frame.extent.height + VCPT_LOBE_TILE - 1) / VCPT_LOBE_TILE);
                resources.nearMirrors = graph.createBuffer({.name = "near-mirror flag",
                                                            .size = (1 + tiles) * sizeof(uint32_t),
                                                            .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT});
                resources.lobeArguments =
                    graph.createBuffer({.name = "lobe filter arguments",
                                        .size = uint64_t{VCPT_LOBE_ARGUMENTS} * 3 * sizeof(uint32_t),
                                        .usage = VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT});
                graph.addPass("near-mirror flag clear", {use(resources.nearMirrors, Usage::TransferDst)},
                              [flag = resources.nearMirrors](graph::PassContext& context) -> Result<> {
                                  context.commands().fillBuffer(context.buffer(flag), 0);
                                  return {};
                              });
                replacement.nearMirrors = resources.nearMirrors;
            }
        }
    }
    views.declarePrimaryRays(graph, scene, frame, resources.hits.current, resources.motion,
                             settings.primaryTextureFiltering, replacement);
    declareReprojection(graph, scene, frame, resources.hits, resources.replacements, resources.motion,
                        resources.reprojection, settings.footprintQuality,
                        settings.curvedMirrorMotion && settings.curvedMirrorSearch);

    if (settings.view == RealtimeView::Reprojection) {
        graph.addPass("reprojection view",
                      {use(resources.reprojection, Usage::ComputeRead), use(output, Usage::ComputeWrite)},
                      [this, reprojection = resources.reprojection, output,
                       extent = frame.extent](graph::PassContext& context) -> Result<> {
                          const shared::ReprojectionViewParams params{
                              .reprojection = context.buffer(reprojection).address,
                              .size = {extent.width, extent.height},
                              .output = context.image(output).storageSlot,
                              .pad0 = 0,
                          };
                          return context.commands().dispatch(m_reprojectionView, params, groupCount(extent.width),
                                                             groupCount(extent.height));
                      });
    } else {
        resources.candidates = graph.createBuffer(reservoirBufferDesc("restir candidates", frame.extent));
        resources.continuations = graph.createBuffer(
            {.name = "continuations", .size = uint64_t{frame.extent.width} * frame.extent.height * sizeof(uint32_t)});
        resources.continuationCounts = graph.persistentBuffer({.name = "continuation counts",
                                                               .size = kContinuationCounts * sizeof(uint32_t),
                                                               .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT});
        resources.reservoirs = graph.historyBuffer(reservoirBufferDesc("reservoirs", frame.extent));
        resources.temporal = settings.spatialReuse
                                 ? graph.createBuffer(reservoirBufferDesc("restir temporal", frame.extent))
                                 : resources.reservoirs.current;
        rhi::BufferDesc bounceHits = SceneViews::hitBufferDesc(frame.extent);
        bounceHits.name = "bounce hits";
        resources.bounceHits = graph.createBuffer(bounceHits);
        rhi::BufferDesc surfaces = reservoirBufferDesc("reuse surfaces", frame.extent);
        surfaces.size *= kReuseSurfaceWords;
        resources.surfaces = graph.historyBuffer(surfaces);
        if (settings.historyConfidence) {
            const uint64_t pixels = uint64_t{frame.extent.width} * frame.extent.height;
            const uint64_t strata = uint64_t{(frame.extent.width + kGradientStratum - 1) / kGradientStratum} *
                                    ((frame.extent.height + kGradientStratum - 1) / kGradientStratum);
            resources.historyConfidence = true;
            resources.directLuminance =
                graph.historyBuffer({.name = "direct luminance", .size = pixels * sizeof(uint32_t)});
            resources.confidence = graph.historyBuffer({.name = "history confidence",
                                                        .size = pixels * sizeof(uint32_t),
                                                        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT}); // tests copy it
            resources.gradients = graph.createBuffer({.name = "gradients", .size = strata * 4 * sizeof(float)});
            resources.gradientsSwap =
                graph.createBuffer({.name = "gradients swap", .size = strata * 4 * sizeof(float)});
        }
        resources.packedEmitters =
            graph.createBuffer({.name = "restir emitters",
                                .size = uint64_t{std::max(scene.emitterCount, 1U)} * sizeof(shared::GpuPackedEmitter)});
        resources.emitterCodes = graph.createBuffer(
            {.name = "restir emitter codes", .size = uint64_t{std::max(scene.emitterCount, 1U)} * sizeof(uint32_t)});
        resources.diffuse =
            graph.createImage(lightImageDesc("direct diffuse", frame.extent, VK_FORMAT_R16G16B16A16_SFLOAT));
        resources.specular =
            graph.createImage(lightImageDesc("direct specular", frame.extent, VK_FORMAT_R16G16B16A16_SFLOAT));
        if (settings.lightComposites) {
            resources.direct = graph.createImage(lightImageDesc("direct", frame.extent, VK_FORMAT_R32G32B32A32_SFLOAT));
        }
        if (settings.view == RealtimeView::Lit) {
            // The lit view's stored radiance, for the post pass (passes.Post); the other views write `output` directly.
            // With the final resolve, it's the resolve history's current image, which holds the same values.
            if (!settings.resolve) {
                resources.radiance =
                    graph.createImage(lightImageDesc("radiance", frame.extent, VK_FORMAT_R32G32B32A32_SFLOAT));
            } else {
                resources.resolve = true;
                resources.remodulated =
                    graph.createImage(lightImageDesc("remodulated", frame.extent, VK_FORMAT_R32G32B32A32_SFLOAT));
                // fp32, as the denoiser's slow histories (decision 0061): in stored units a dim room's light is near
                // half floats' subnormals, and a 1 / n share falls below their precision.
                resources.resolveHistory =
                    graph.historyImage(lightImageDesc("resolve history", frame.extent, VK_FORMAT_R32G32B32A32_SFLOAT));
                resources.radiance = resources.resolveHistory.current;
            }
            if (settings.denoise) {
                resources.denoise = true;
                resources.denoiseDiffuse = graph.createImage(
                    lightImageDesc("denoise input diffuse", frame.extent, VK_FORMAT_R16G16B16A16_SFLOAT));
                resources.denoiseSpecular = graph.createImage(
                    lightImageDesc("denoise input specular", frame.extent, VK_FORMAT_R16G16B16A16_SFLOAT));
                const auto history = [&](const char* name, VkFormat format) {
                    return graph.historyImage(lightImageDesc(name, frame.extent, format));
                };
                // fp32: a half float history stalls when each frame's share falls below half its ulp (0.2 to 0.4%
                // off the plain mean after 24 frames), and loses dim light to subnormals (decision 0061).
                resources.historyDiffuse = history("history diffuse", VK_FORMAT_R32G32B32A32_SFLOAT);
                resources.historySpecular = history("history specular", VK_FORMAT_R32G32B32A32_SFLOAT);
                resources.fastDiffuse = history("fast history diffuse", VK_FORMAT_R16G16B16A16_SFLOAT);
                resources.fastSpecular = history("fast history specular", VK_FORMAT_R16G16B16A16_SFLOAT);
                if (settings.fireflyClamp && settings.adaptiveFireflyScale > 0.0F &&
                    settings.fireflyClampRepayFrames > 0.0F) {
                    resources.clampDebt = true;
                    resources.clampDebts = history("firefly clamp debt", VK_FORMAT_R16G16B16A16_SFLOAT);
                }
                resources.filterGuide =
                    graph.historyBuffer({.name = "denoise guide",
                                         .size = uint64_t{frame.extent.width} * frame.extent.height * sizeof(uint4)});
                if (settings.spatialFilterIterations > 0) {
                    const auto filter = [&](const char* name) {
                        return graph.createImage(lightImageDesc(name, frame.extent, VK_FORMAT_R16G16B16A16_SFLOAT));
                    };
                    resources.filterDiffuse0 = filter("spatial filter diffuse 0");
                    resources.filterDiffuse1 = filter("spatial filter diffuse 1");
                    resources.filterSpecular0 = filter("spatial filter specular 0");
                    resources.filterSpecular1 = filter("spatial filter specular 1");
                }
                if (settings.denoiseNormalDetail) {
                    const auto direction = [&](const char* name, VkExtent2D extent) {
                        return graph.createImage(lightImageDesc(name, extent, VK_FORMAT_R16G16B16A16_SFLOAT));
                    };
                    resources.normalDetail = true;
                    resources.directDirection = direction("direct diffuse direction", frame.extent);
                    if (settings.indirectBounces > 0) {
                        // Sized as the indirect light's images below.
                        resources.indirectDirection = direction(
                            "indirect diffuse direction", indirectExtent(frame.extent, requested.indirectResolution));
                    }
                    resources.denoiseDirection = direction("denoise input direction", frame.extent);
                    resources.historyDirection = history("history direction", settings.denoiseHalfDirectionHistory
                                                                                  ? VK_FORMAT_R16G16B16A16_SFLOAT
                                                                                  : VK_FORMAT_R32G32B32A32_SFLOAT);
                    if (settings.spatialFilterIterations > 0) {
                        resources.filterDirection0 = direction("spatial filter direction 0", frame.extent);
                        resources.filterDirection1 = direction("spatial filter direction 1", frame.extent);
                    }
                }
            }
        }
        if (cacheRuns(settings)) {
            declareCache(graph, frame, settings, resources);
        }
        if (settings.indirectBounces > 0) {
            // Sized by the requested resolution, not this frame's: when the checkerboard halves it while moving (the
            // performance preset), the passes use the top-left quarter (their strides come from the frame's size,
            // never the image's), so starting and stopping recreate nothing.
            const VkExtent2D indirect = indirectExtent(frame.extent, requested.indirectResolution);
            resources.indirectDiffuse =
                graph.createImage(lightImageDesc("indirect diffuse", indirect, VK_FORMAT_R16G16B16A16_SFLOAT));
            resources.indirectSpecular =
                graph.createImage(lightImageDesc("indirect specular", indirect, VK_FORMAT_R16G16B16A16_SFLOAT));
            if (settings.lightComposites) {
                resources.indirect =
                    graph.createImage(lightImageDesc("indirect", frame.extent, VK_FORMAT_R32G32B32A32_SFLOAT));
            }
            if (settings.restirGi) {
                // ReSTIR GI's reservoirs (passes.RestirCommon's GiReservoir: 32 bytes a traced pixel).
                resources.gi = true;
                const uint64_t giBytes = uint64_t{indirect.width} * indirect.height * 2 * sizeof(uint4);
                resources.giSamples = graph.createBuffer({.name = "restir gi samples", .size = giBytes});
                resources.giReservoirs = graph.historyBuffer({.name = "restir gi reservoirs",
                                                              .size = giBytes,
                                                              .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT}); // tests
                if (settings.restirGiSpatialNeighbors > 0) {
                    resources.giSpatial = true;
                    resources.giTemporal = graph.createBuffer({.name = "restir gi temporal", .size = giBytes});
                }
            }
        }
        shared::GpuLightGrid grid{};
        if (settings.lightGrid && scene.emitterCount > 0) {
            // Placed around the camera; the shaders snap each cascade to whole cells (core.LightGrid).
            const float3x4& view = frame.camera.viewToWorld;
            const uint32_t slots = std::clamp(settings.lightGridSlots, 1U, kMaxLightGridSlots);
            grid.camera = float3{view[0][3], view[1][3], view[2][3]};
            grid.cellSize = std::max(settings.lightGridCellSize, 0.01F);
            grid.dims = kLightGridDims;
            grid.cascades = kLightGridCascades;
            grid.slotsPerCell = slots;
            grid.maxCells = kLightGridMaxCells;
            grid.jitter = std::clamp(settings.lightGridJitter, 0.0F, kMaxLightGridJitter);
            grid.coherentPicks = settings.lightGridCoherentPicks ? 1U : 0U;
            const uint64_t cells =
                uint64_t{kLightGridDims.x} * kLightGridDims.y * kLightGridDims.z * kLightGridCascades;
            resources.lightGridMarks = graph.createBuffer({.name = "light grid marks",
                                                           .size = cells * sizeof(uint32_t),
                                                           .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT});
            // Copied out by tests, which count the cells in use.
            resources.lightGridCells =
                graph.createBuffer({.name = "light grid cells",
                                    .size = (kLightGridMaxCells + 1) * sizeof(uint32_t),
                                    .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT});
            resources.lightGridSlots = graph.createBuffer(
                {.name = "light grid slots", .size = uint64_t{kLightGridMaxCells} * slots * sizeof(uint2)});
            if (settings.lightGuide) {
                declareLightGuide(graph, scene, frame, resources);
                grid.guideShare = std::clamp(settings.lightGuideShare, 0.0F, 1.0F);
                grid.guideTarget = settings.lightGuideTarget ? 1U : 0U;
                if (guideEntriesBound(grid)) {
                    resources.lightGridGuideEntries =
                        graph.createBuffer({.name = "light grid guide entries",
                                            .size = uint64_t{kLightGridMaxCells} * VCPT_GUIDE_ENTRIES * sizeof(uint4)});
                }
                if (grid.guideTarget != 0) {
                    resources.lightGridSlotVisibility =
                        graph.createBuffer({.name = "light grid slot visibility",
                                            .size = uint64_t{kLightGridMaxCells} * slots * sizeof(float)});
                }
            }
            declareLightGrid(graph, scene, frame, settings, grid, resources);
        }
        graph::ImageRef lit = output;
        if (settings.view == RealtimeView::Lit) {
            lit = resources.resolve ? resources.remodulated : resources.radiance;
            // Dispersion (decision 0200): the dispersed pixels' scratch image, written back into the lit view.
            if (resources.dispersion.index != graph::BufferRef{}.index) {
                resources.dispersed =
                    graph.createImage(lightImageDesc("dispersed", frame.extent, VK_FORMAT_R32G32B32A32_SFLOAT));
            }
        }
        declareRestir(graph, scene, frame, settings, tables, grid, resources, lit, noise);
        if (replacement.flags != 0) {
            declareLobeFilter(graph, frame, settings, resources, lit);
        }
        if (resources.dispersed.index != graph::ImageRef{}.index) {
            declareDispersion(graph, scene, frame, settings, resources, lit);
        }
        if (resources.resolve) {
            declareResolve(graph, frame, settings, resources);
            graph.markOutput(resources.resolveHistory.current); // read next frame
        }
        // The demodulated lobes wait for M8's denoiser (and without the indirect path, the bounce hits for nothing).
        graph.markOutput(resources.bounceHits);
        graph.markOutput(resources.diffuse);
        graph.markOutput(resources.specular);
        if (settings.lightComposites) {
            graph.markOutput(resources.direct);
        }
        if (settings.view == RealtimeView::Lit) {
            graph.markOutput(resources.radiance); // read by the post pass in the app, by nothing in most tests
        }
        if (resources.denoise) { // the histories are read next frame (and the fast ones by step 6's anti-lag)
            for (const graph::HistoryImage& image :
                 {resources.historyDiffuse, resources.historySpecular, resources.fastDiffuse, resources.fastSpecular}) {
                graph.markOutput(image.current);
            }
            graph.markOutput(resources.filterGuide.current); // virtual motion's confidence reads it next frame
            if (resources.normalDetail) {
                graph.markOutput(resources.historyDirection.current);
            }
            if (resources.clampDebt) {
                graph.markOutput(resources.clampDebts.current);
            }
        }
        if (settings.indirectBounces > 0) {
            graph.markOutput(resources.indirectDiffuse);
            graph.markOutput(resources.indirectSpecular);
            if (settings.lightComposites) {
                graph.markOutput(resources.indirect);
            }
        }
    }
    return resources;
}

void RealtimeFrame::declareLightGrid(graph::RenderGraph& graph, const scene::SceneBindings& scene,
                                     const SceneFrame& frame, const RealtimeSettings& settings,
                                     const shared::GpuLightGrid& grid, const RealtimeFrameResources& resources) const {
    const graph::BufferRef marks = resources.lightGridMarks;
    const graph::BufferRef cells = resources.lightGridCells;
    const graph::BufferRef slots = resources.lightGridSlots;
    const graph::BufferRef guideEntries = resources.lightGridGuideEntries;
    const graph::BufferRef slotVisibility = resources.lightGridSlotVisibility;
    const bool guided = guideEntriesBound(grid);
    const std::array guideBuffers = {resources.guideFingerprints, resources.guideEmitters, resources.guideHistory,
                                     resources.guideUnlistedHistory};
    const auto params = [grid, geometries = scene.geometries, instances = scene.instances,
                         lightNodes = scene.lightNodes, lightTrails = scene.lightTrails, hits = resources.hits.current,
                         marks, cells, slots, guideEntries, slotVisibility, guided, guideBuffers, extent = frame.extent,
                         seed = settings.seed,
                         frameIndex = frame.frameIndex](graph::PassContext& context, uint32_t mode) {
        shared::GpuLightGrid bound = grid;
        bound.marks = context.buffer(marks).address;
        bound.cells = context.buffer(cells).address;
        bound.slots = context.buffer(slots).address;
        shared::GpuLightGuide guide{};
        if (bound.guideTarget != 0) {
            bound.slotVisibility = context.buffer(slotVisibility).address;
        }
        if (guided) {
            bound.guideEntries = context.buffer(guideEntries).address;
            if (mode == 1) {
                guide = {.fingerprints = context.buffer(guideBuffers[0]).address,
                         .emitters = context.buffer(guideBuffers[1]).address,
                         .counts = 0,
                         .history = context.buffer(guideBuffers[2]).address,
                         .unlistedCounts = 0,
                         .unlistedHistory = context.buffer(guideBuffers[3]).address,
                         .on = 1,
                         .pad0 = 0};
            }
        }
        return shared::LightGridParams{
            .grid = bound,
            .geometries = geometries,
            .instances = instances,
            .hits = context.buffer(hits).address,
            .lightNodes = lightNodes,
            .lightTrails = lightTrails,
            .size = {extent.width, extent.height},
            .seed = seed,
            .frameIndex = frameIndex,
            .guide = guide,
            .mode = mode,
            .pad0 = 0,
        };
    };
    graph.addPass("light grid clear", {use(marks, Usage::TransferDst), use(cells, Usage::TransferDst)},
                  [marks, cells](graph::PassContext& context) {
                      context.commands().fillBuffer(context.buffer(marks), 0);
                      context.commands().fillBuffer(context.buffer(cells), 0);
                      return Result<>{};
                  });
    std::vector<graph::Access> mark = scene.reads;
    mark.push_back(use(resources.hits.current, Usage::ComputeRead));
    useReplacements(mark, resources);
    mark.push_back(use(marks, Usage::ComputeReadWrite));
    mark.push_back(use(cells, Usage::ComputeReadWrite));
    graph.addPass("light grid mark", std::move(mark),
                  [this, params, extent = frame.extent](graph::PassContext& context) -> Result<> {
                      return context.commands().dispatch(m_lightGridMark, params(context, 0), groupCount(extent.width),
                                                         groupCount(extent.height));
                  });
    constexpr uint64_t kBuildGroupSize = 64; // passes.LightGridBuild's
    if (guided) {
        // Each block's guide entries and their weights, before the build draws from them (passes.LightGridBuild's
        // mode 1), from the guide's table as this frame's resolve left it.
        std::vector<graph::Access> entries = scene.reads;
        entries.push_back(use(cells, Usage::ComputeRead));
        for (const graph::BufferRef buffer : guideBuffers) {
            entries.push_back(use(buffer, Usage::ComputeRead));
        }
        entries.push_back(use(guideEntries, Usage::ComputeWrite));
        // Every block that could be handed out, as the build's.
        const uint64_t threads = uint64_t{grid.maxCells} * VCPT_GUIDE_ENTRIES;
        graph.addPass("light grid guide entries", std::move(entries),
                      [this, params, threads](graph::PassContext& context) -> Result<> {
                          const RowedGroups groups = rowedGroups(threads, kBuildGroupSize);
                          return context.commands().dispatch(m_lightGridBuild, params(context, 1), groups.x, groups.y);
                      });
    }
    std::vector<graph::Access> build = scene.reads;
    build.push_back(use(cells, Usage::ComputeRead));
    build.push_back(use(slots, Usage::ComputeWrite));
    if (guided) {
        build.push_back(use(guideEntries, Usage::ComputeRead));
    }
    if (grid.guideTarget != 0) {
        build.push_back(use(slotVisibility, Usage::ComputeWrite));
    }
    // Every block that could be handed out: the ones that weren't return at once.
    const uint64_t threads = uint64_t{grid.maxCells} * grid.slotsPerCell;
    graph.addPass("light grid build", std::move(build),
                  [this, params, threads](graph::PassContext& context) -> Result<> {
                      // 16,384 blocks of 256 slots are 65,536 groups: one past Vulkan's guarantee, so in rows.
                      const RowedGroups groups = rowedGroups(threads, kBuildGroupSize);
                      return context.commands().dispatch(m_lightGridBuild, params(context, 0), groups.x, groups.y);
                  });
}

void RealtimeFrame::declareLightGuide(graph::RenderGraph& graph, const scene::SceneBindings& scene,
                                      const SceneFrame& frame, RealtimeFrameResources& resources) const {
    const auto persistent = [&](const char* name, uint64_t bytesPerEntry) {
        return graph.persistentBuffer(
            {.name = name,
             .size = bytesPerEntry * VCPT_GUIDE_CAPACITY,
             .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT}); // tests copy it out
    };
    resources.guide = true;
    resources.guideFingerprints = persistent("light guide fingerprints", sizeof(uint32_t));
    resources.guideEmitters = persistent("light guide emitters", VCPT_GUIDE_ENTRIES * sizeof(uint32_t));
    resources.guideCounts = persistent("light guide counts", uint64_t{VCPT_GUIDE_ENTRIES} * 2 * sizeof(uint32_t));
    resources.guideHistory = persistent("light guide history", VCPT_GUIDE_ENTRIES * sizeof(float2));
    resources.guideUnlistedCounts = persistent("light guide unlisted counts", 2 * sizeof(uint32_t));
    resources.guideUnlistedHistory = persistent("light guide unlisted history", sizeof(float2));
    const std::array buffers = {resources.guideFingerprints,   resources.guideEmitters,
                                resources.guideCounts,         resources.guideHistory,
                                resources.guideUnlistedCounts, resources.guideUnlistedHistory};
    bool clear = !frame.historyValid;
    for (const graph::BufferRef buffer : buffers) {
        clear = clear || !graph.contentsValid(buffer);
    }
    if (clear) {
        std::vector<graph::Access> accesses;
        accesses.reserve(buffers.size());
        for (const graph::BufferRef buffer : buffers) {
            accesses.push_back(use(buffer, Usage::TransferDst));
        }
        graph.addPass("light guide clear", std::move(accesses), [buffers](graph::PassContext& context) {
            for (const graph::BufferRef buffer : buffers) {
                context.commands().fillBuffer(context.buffer(buffer), 0);
            }
            return Result<>{};
        });
    }
    std::vector<graph::Access> accesses;
    accesses.reserve(buffers.size());
    for (const graph::BufferRef buffer : buffers) {
        accesses.push_back(use(buffer, Usage::ComputeReadWrite));
    }
    for (const uint32_t mode : {0U, 1U}) {
        graph.addPass(mode == 0 ? "light guide resolve" : "light guide compact", accesses,
                      [this, buffers, mode, emitterRemap = scene.emitterRemap,
                       emitterRemapCount = scene.emitterRemapCount,
                       emitterCount = scene.emitterCount](graph::PassContext& context) -> Result<> {
                          const shared::LightGuideResolveParams params{
                              .guide = {.fingerprints = context.buffer(buffers[0]).address,
                                        .emitters = context.buffer(buffers[1]).address,
                                        .counts = context.buffer(buffers[2]).address,
                                        .history = context.buffer(buffers[3]).address,
                                        .unlistedCounts = context.buffer(buffers[4]).address,
                                        .unlistedHistory = context.buffer(buffers[5]).address,
                                        .on = 1,
                                        .pad0 = 0},
                              .emitterRemap = emitterRemap,
                              .emitterRemapCount = emitterRemapCount,
                              .emitterCount = emitterCount,
                              .mode = mode,
                              .pad0 = 0,
                          };
                          constexpr uint32_t kResolveGroupSize = 64; // passes.LightGuideResolve's
                          const uint32_t threads = VCPT_GUIDE_CAPACITY * (mode == 0 ? VCPT_GUIDE_ENTRIES : 1U);
                          return context.commands().dispatch(m_lightGuideResolve, params, threads / kResolveGroupSize);
                      });
    }
}

void RealtimeFrame::declareRestir(graph::RenderGraph& graph, const scene::SceneBindings& scene, const SceneFrame& frame,
                                  const RealtimeSettings& settings, const BsdfTablesBinding& tables,
                                  const shared::GpuLightGrid& grid, const RealtimeFrameResources& resources,
                                  graph::ImageRef output, const BlueNoiseBinding& noise) const {
    // Checkerboard ReSTIR this frame: always, or while the camera moves (the same exact comparison 7c's settled test
    // makes). Then 7a to 7d run one thread per active pixel, half of each row, and the resolve one per inactive pixel.
    const bool checkerboard = checkerboardThisFrame(settings, frame);
    const uint32_t activeWidth = checkerboard ? (frame.extent.width + 1) / 2 : frame.extent.width;
    // Whether this scene's passes run with the material layers' code (renderer::LayeredPipeline).
    const bool layers = scene.layers || !settings.sceneVariants;
    // With layers, whether the passes that can list the threads that need their code may run without it elsewhere,
    // which passes.LayerLists settles for each frame (decision 0250).
    const bool layerLists = scene.layers && settings.sceneVariants && settings.layerListLimit > 0.0F;
    // Scalars and handles only, so copying the record functions can't throw.
    const auto params =
        [tlas = scene.tlas, previousTlas = scene.previousTlas, geometries = scene.geometries,
         instances = scene.instances, materials = scene.materials, emitters = scene.emitters,
         lightNodes = scene.lightNodes, lightTrails = scene.lightTrails, lightGroups = scene.lightGroups,
         emitterCount = scene.emitterCount, tableDesc = tables.tables, viewToWorld = frame.camera.viewToWorld,
         pixelSpread =
             settings.primaryTextureFiltering ? pixelSpreadAngle(frame.camera.verticalFov, frame.extent.height) : 0.0F,
         textureFootprintScale =
             settings.jitter
                 ? std::exp2(
                       std::min(settings.primaryTextureLodBias, 0.0F) *
                       (settings.motionAdaptiveLodBias
                            ? std::min(static_cast<float>(frame.framesSinceCameraMoved) / kLodBiasStillFrames, 1.0F)
                            : 1.0F))
                 : 1.0F,
         primaryNormalFiltering = !settings.primaryNormalMapFiltering ? VCPT_PRIMARY_NORMALS_MIP0
                                  : settings.normalMapSpread          ? VCPT_PRIMARY_NORMALS_SPREAD
                                  : settings.normalMapGrazingMip0     ? VCPT_PRIMARY_NORMALS_GRAZING_MIP0
                                                                      : VCPT_PRIMARY_NORMALS_FILTERED,
         extent = frame.extent, frameIndex = frame.frameIndex, seed = settings.seed,
         lightCandidates = std::min(settings.lightCandidates, kMaxLightCandidates),
         bsdfCandidates = settings.bsdfCandidate ? 1U : 0U,
         triangleSampling = static_cast<uint32_t>(settings.triangleSampling),
         exposure = exposureFromEv100(settings.ev100), hits = resources.hits, replacements = resources.replacements,
         glassHits = resources.glassHits, glassList = resources.glassList, glassPixels = resources.glassPixels,
         glassLeftover = resources.glassLeftover, glassLayer = resources.glassLayer, glassFaces = resources.glassFaces,
         glassHistory = resources.glassHistory, glassKeys = resources.glassKeys,
         glassHistoryValid =
             resources.glassHistory.previousValid && resources.glassFaces.previousValid && frame.historyValid ? 1U : 0U,
         glassHistoryMax = settings.glassLayerHistoryFrames, glassFirefly = settings.glassLayerFireflyScale,
         glassFireflyHistory = settings.glassLayerFireflyHistoryFrames,
         glassTreeReceiveOnly = settings.glassTreeReceiveOnly ? std::max(settings.glassTreeCandidates, 1U) : 0U,
         glassGather = resources.cache && glassFrontGathered(settings) ? settings.glassGatherCandidates : 0U,
         glassCurvedHistory = settings.glassLayerHistory && settings.glassLayerCurvedHistory ? 1U : 0U,
         coatLayer = resources.coatLayer ? 1U : 0U, glassFilter = resources.glassFilter,
         glassFilterSigma = settings.glassLayerFilterSigma, glassInner = settings.glassInnerReflections ? 1U : 0U,
         glassFrontPath = settings.glassFrontPath ? 1U : 0U, causticMnee = resources.caustics,
         causticLightOnly = settings.causticLightOnly ? 1U : 0U,
         causticCachePaths = resources.causticCachePaths ? 1U : 0U,
         dispersionFlags = (settings.dispersionSlabs ? VCPT_DISPERSION_SLABS : 0U) |
                           (settings.cacheTrainingDispersion ? VCPT_DISPERSION_TRAINING : 0U) |
                           (settings.pathDispersion ? VCPT_DISPERSION_PATHS : 0U) |
                           (settings.glossyPathDispersion ? VCPT_DISPERSION_GLOSSY : 0U) |
                           (settings.broadPathDispersion ? VCPT_DISPERSION_BROAD : 0U) |
                           (settings.leftoverDispersion ? VCPT_DISPERSION_LEFTOVER : 0U),
         causticList = resources.causticList, causticPixels = resources.causticPixels,
         glassReflectionLimit = std::max(settings.glassReflectionLimit, 0.0F), glassSpheres = scene.glassSpheres,
         glassSphereCount = scene.glassSphereCount, mirrorPlanes = scene.mirrorPlanes,
         mirrorPlaneCount = settings.mirrorNee ? scene.mirrorPlaneCount : 0U, mirrorNee = settings.mirrorNee ? 1U : 0U,
         thinGlass = scene.thinGlass ? 1U : 0U, causticReach = std::max(settings.causticReach, 0.0F),
         reprojection = resources.reprojection, candidates = resources.candidates, temporal = resources.temporal,
         reservoirs = resources.reservoirs, bounceHits = resources.bounceHits, surfaces = resources.surfaces,
         instanceRemap = scene.instanceRemap, instanceRemapCount = scene.instanceRemapCount,
         tanHalfFovY = std::tan(0.5F * frame.camera.verticalFov),
         previousTanHalfFovY = std::tan(0.5F * frame.previousCamera.verticalFov),
         glassFilterCurved = std::max(settings.glassLayerCurvedFirefly, 0.0F),
         giJacobianLimit = settings.restirGiJacobianLimit >= 1.0F ? settings.restirGiJacobianLimit : 0.0F,
         giReconnectionDistance = std::max(settings.restirGiReconnectionDistance, 0.0F),
         giRoughReceivers = settings.restirGiRoughReceivers ? 1U : 0U, blueNoise = noise.address,
         sampling = noise.address != 0 ? static_cast<uint32_t>(settings.sampling) : 0U,
         view = static_cast<uint32_t>(settings.view), motion = resources.motion,
         historySelection = static_cast<uint32_t>(settings.historySelection),
         trainingRoulette = static_cast<uint32_t>(settings.trainingRoulette),
         mutations = std::min(settings.restirMutations, kMaxRestirMutations), giOn = resources.gi ? 1U : 0U,
         giSamples = resources.giSamples, giReservoirs = resources.giReservoirs, giTemporal = resources.giTemporal,
         continuations = resources.continuations, continuationCounts = resources.continuationCounts,
         giSpatialNeighbors =
             resources.giSpatial ? std::min(settings.restirGiSpatialNeighbors, kMaxGiSpatialNeighbors) : 0U,
         giHistoryLimit = std::max(frame.framesSinceCameraMoved == 0 && settings.restirGiMotionHistoryLimit != 0
                                       ? std::min(settings.restirGiMotionHistoryLimit, settings.restirGiHistoryLimit)
                                       : settings.restirGiHistoryLimit,
                                   1U),
         giBoilingFilter = std::clamp(settings.restirGiBoilingFilter, 0.0F, 1.0F),
         giMutations = std::min(settings.restirGiMutations, kMaxRestirGiMutations),
         giRoughAlpha = std::max(settings.restirGiRoughAlpha, 0.0F),
         giLightChangeFrames = std::min(settings.restirGiLightChangeFrames, uint32_t{VCPT_LIGHT_CHANGE_FRAMES}),
         giTemporalReuse = settings.restirGiTemporalReuse && resources.giReservoirs.previousValid &&
                                   resources.surfaces.previousValid && frame.historyValid &&
                                   !frame.indirectResolutionChanged
                               ? 1U
                               : 0U,
         mutationAngleMin = std::clamp(settings.restirMutationAngleMin, 1e-6F, 1.0F),
         mutationAngleMax = std::clamp(settings.restirMutationAngleMax, 1e-6F, 1.0F),
         previousViewToWorld = frame.previousCamera.viewToWorld, previousLightGroups = scene.previousLightGroups,
         emitterRemap = scene.emitterRemap, emitterRemapCount = scene.emitterRemapCount,
         lightChanges = scene.lightChanges, lightChangeCount = scene.lightChangeCount,
         lightChangeHistoryLimit = settings.lightChangeHistoryLimit,
         movingLightHistoryLimit = settings.movingLightHistoryLimit,
         occluderInfluence = std::max(settings.occluderInfluence, 0.0F),
         giOccluderHistory = settings.restirGiOccluderHistory,
         occluderFrames = std::clamp(settings.occluderFrames, 1U, uint32_t{VCPT_LIGHT_CHANGE_FRAMES}),
         historyLimit = std::max(settings.historyLimit, 1U),
         biasCorrection = static_cast<uint32_t>(settings.biasCorrection),
         spatialNeighbors = std::min(settings.spatialNeighbors, kMaxSpatialNeighbors),
         spatialNeighborsLongHistory = std::min(settings.spatialNeighborsLongHistory, kMaxSpatialNeighbors),
         spatialLongHistory = settings.spatialLongHistory,
         spatialNeighborsSettled = std::min(settings.spatialNeighborsSettled, kMaxSpatialNeighbors),
         spatialRadius = settings.spatialRadius,
         spatialBiasCorrection = static_cast<uint32_t>(settings.spatialBiasCorrection),
         terminatorCutoff = restirTerminatorCutoff(settings), diffuse = resources.diffuse,
         specular = resources.specular, direct = resources.direct, output, grid, marks = resources.lightGridMarks,
         slots = resources.lightGridSlots, guideEntries = resources.lightGridGuideEntries,
         slotVisibility = resources.lightGridSlotVisibility, packedEmitters = resources.packedEmitters,
         emitterCodes = resources.emitterCodes,
         indirectBounces = std::min(settings.indirectBounces, kMaxIndirectBounces),
         indirectTerms = settings.indirectTerms, lightOnlyMisAlpha = settings.lightOnlyMisAlpha,
         lightOnlyCandidateAlpha = settings.lightOnlyCandidateAlpha,
         giHalfResolutionReuse = settings.restirGiHalfResolutionReuse ? 1U : 0U,
         pathTextureFootprint = settings.pathTextureCones ? kPathTextureFootprint : 0.0F,
         indirectResolution = static_cast<uint32_t>(settings.indirectResolution),
         indirectDiffuse = resources.indirectDiffuse, indirectSpecular = resources.indirectSpecular,
         indirect = resources.indirect,
         nearMirrorBsdfCandidates = std::clamp(settings.nearMirrorBsdfCandidates, 1U, kMaxBsdfCandidates),
         cacheFingerprints = resources.cacheFingerprints, cacheAccumulation = resources.cacheAccumulation,
         cacheSquares = resources.cacheSquares, cacheOverflow = resources.cacheOverflow,
         cacheResolved = resources.cacheResolved, cacheMoments = resources.cacheMoments,
         cacheStats = resources.cacheStats, cacheCuts = resources.cacheCuts,
         cacheTerminationAlpha = settings.cacheTerminationAlpha, cacheSelfTraining = settings.cacheSelfTraining,
         cacheSelfTrainingDepth = settings.cacheSelfTrainingDepth,
         cacheTrainingTile = std::clamp(settings.cacheTrainingTile, kMinCacheTrainingTile, kMaxCacheTrainingTile),
         cacheCellsPerDistance = 1.0F / (std::max(settings.cachePixelsPerCell, 0.5F) *
                                         pixelSpreadAngle(frame.camera.verticalFov, frame.extent.height)),
         denoise = denoiseBinding(settings, frame, resources),
         guideBuffers = std::array{resources.guideFingerprints, resources.guideEmitters, resources.guideCounts,
                                   resources.guideHistory, resources.guideUnlistedCounts},
         // The one-byte captures together, last: scattered among the others, their padding took the closure past
         // clang-tidy's limit (35 bytes against 24).
         previousValid = resources.hits.previousValid && frame.historyValid, checkerboard,
         visibilityReuse = settings.visibilityReuse,
         temporalReuse =
             settings.temporalReuse && resources.reservoirs.previousValid && resources.surfaces.previousValid,
         spatialReuse = settings.spatialReuse, nearMirrorTemporalReuse = settings.nearMirrorTemporalReuse,
         cacheOn = resources.cache, cacheClamp = settings.cacheClamp, cacheTrainingBoost = settings.cacheTrainingBoost,
         cacheTrainingRandomView = settings.cacheTrainingRandomView, cacheTermination = settings.cacheTermination,
         cacheCoarse = static_cast<uint16_t>(
             settings.cacheCoarse ? (1U + VCPT_CACHE_COARSE_SETTLE_FRAMES -
                                     std::min(frame.framesSinceCameraMoved, VCPT_CACHE_COARSE_SETTLE_FRAMES)) |
                                        (settings.cacheCoarseThinning ? VCPT_CACHE_COARSE_THINNING_BIT : 0U)
                                  : 0U),
         cacheGlossyVerticesFree = settings.cacheGlossyVerticesFree, cacheLightChangeCut = settings.cacheLightChangeCut,
         cacheSharpReflections = settings.cacheSharpReflections,
         cacheJitter = static_cast<uint8_t>(!settings.cacheJitter
                                                ? 0U
                                                : (settings.cacheJitterGeometric ? VCPT_CACHE_JITTER_GEOMETRIC_PLANE
                                                                                 : VCPT_CACHE_JITTER_SHADING_PLANE)),
         guideOn = resources.guide,
         confidence = ConfidenceBinding{
             .buffers = {resources.directLuminance.current, resources.directLuminance.previous, resources.gradients,
                         resources.gradientsSwap, resources.confidence.current, resources.confidence.previous},
             .sensitivity = std::max(settings.confidenceSensitivity, 0.0F),
             .darknessBias = std::max(settings.confidenceDarknessBias, 0.0F),
             .blend = 1.0F / (std::max(settings.confidenceHistory, 0.0F) + 1.0F),
             .on = resources.historyConfidence,
             .historyValid = resources.historyConfidence && resources.confidence.previousValid &&
                             resources.directLuminance.previousValid &&
                             frame.historyValid}](graph::PassContext& context) {
            const auto confidenceBuffer = [&](size_t i) {
                return confidence.on ? context.buffer(confidence.buffers.at(i)).address : uint64_t{0};
            };
            shared::GpuLightGrid bound = grid;
            shared::GpuLightGuide guide{};
            if (guideOn) {
                guide = {.fingerprints = context.buffer(guideBuffers[0]).address,
                         .emitters = context.buffer(guideBuffers[1]).address,
                         .counts = context.buffer(guideBuffers[2]).address,
                         .history = context.buffer(guideBuffers[3]).address,
                         .unlistedCounts = context.buffer(guideBuffers[4]).address,
                         .unlistedHistory = 0,
                         .on = 1,
                         .pad0 = 0};
            }
            if (bound.slotsPerCell != 0) {
                bound.marks = context.buffer(marks).address;
                bound.slots = context.buffer(slots).address;
            }
            if (guideEntriesBound(bound)) {
                bound.guideEntries = context.buffer(guideEntries).address;
            }
            if (bound.guideTarget != 0) {
                bound.slotVisibility = context.buffer(slotVisibility).address;
            }
            shared::GpuRadianceCache cache{};
            if (cacheOn) {
                cache = {.fingerprints = context.buffer(cacheFingerprints).address,
                         .accumulation = context.buffer(cacheAccumulation).address,
                         .squares = context.buffer(cacheSquares).address,
                         .overflow = cacheClamp ? 0 : context.buffer(cacheOverflow).address,
                         .resolved = context.buffer(cacheResolved).address,
                         .moments = context.buffer(cacheMoments).address,
                         .stats = context.buffer(cacheStats).address,
                         .cuts = context.buffer(cacheCuts).address,
                         .capacityMask = kCacheCapacity - 1,
                         .clampSamples = cacheClamp ? 1U : 0U};
            }
            shared::GpuDenoise denoiseParams{.still = denoise.values.still};
            if (denoise.on) {
                denoiseParams = denoise.values;
                denoiseParams.inputDiffuse = context.image(denoise.inputDiffuse).storageSlot;
                denoiseParams.inputSpecular = context.image(denoise.inputSpecular).storageSlot;
                denoiseParams.historyDiffuse = context.image(denoise.historyDiffuse.current).storageSlot;
                denoiseParams.historySpecular = context.image(denoise.historySpecular.current).storageSlot;
                denoiseParams.previousHistoryDiffuse = context.image(denoise.historyDiffuse.previous).storageSlot;
                denoiseParams.previousHistorySpecular = context.image(denoise.historySpecular.previous).storageSlot;
                denoiseParams.fastDiffuse = context.image(denoise.fastDiffuse.current).storageSlot;
                denoiseParams.fastSpecular = context.image(denoise.fastSpecular.current).storageSlot;
                denoiseParams.previousFastDiffuse = context.image(denoise.fastDiffuse.previous).storageSlot;
                denoiseParams.previousFastSpecular = context.image(denoise.fastSpecular.previous).storageSlot;
                if (denoiseParams.filterIterations != 0) {
                    denoiseParams.filterDiffuse0 = context.image(denoise.filter[0]).storageSlot;
                    denoiseParams.filterDiffuse1 = context.image(denoise.filter[1]).storageSlot;
                    denoiseParams.filterSpecular0 = context.image(denoise.filter[2]).storageSlot;
                    denoiseParams.filterSpecular1 = context.image(denoise.filter[3]).storageSlot;
                }
                denoiseParams.filterGuide = context.buffer(denoise.filterGuide.current).address;
                if (denoise.filterGuide.previousValid) {
                    denoiseParams.previousFilterGuide = context.buffer(denoise.filterGuide.previous).address;
                }
                if (denoise.clampDebt) {
                    denoiseParams.clampDebt = context.image(denoise.clampDebts.current).storageSlot;
                    denoiseParams.previousClampDebt = context.image(denoise.clampDebts.previous).storageSlot;
                }
                if (denoise.normalDetail) {
                    denoiseParams.directDirection = context.image(denoise.directions[0]).storageSlot;
                    if (indirectBounces > 0) {
                        denoiseParams.indirectDirection = context.image(denoise.directions[1]).storageSlot;
                    }
                    denoiseParams.inputDirection = context.image(denoise.directions[2]).storageSlot;
                    denoiseParams.historyDirection = context.image(denoise.historyDirection.current).storageSlot;
                    denoiseParams.previousHistoryDirection =
                        context.image(denoise.historyDirection.previous).storageSlot;
                    if (denoiseParams.filterIterations != 0) {
                        denoiseParams.filterDirection0 = context.image(denoise.filterDirections[0]).storageSlot;
                        denoiseParams.filterDirection1 = context.image(denoise.filterDirections[1]).storageSlot;
                    }
                }
            }
            return shared::RestirParams{
                .tlas = tlas,
                .previousTlas = previousTlas,
                .geometries = geometries,
                .instances = instances,
                .materials = materials,
                .emitters = emitters,
                .lightNodes = lightNodes,
                .lightTrails = lightTrails,
                .lightGroups = lightGroups,
                .hits = context.buffer(hits.current).address,
                .previousHits = context.buffer(hits.previous).address,
                .reprojection = context.buffer(reprojection).address,
                .candidates = context.buffer(candidates).address,
                .temporalReservoirs = context.buffer(temporal).address,
                .reservoirs = context.buffer(reservoirs.current).address,
                .previousReservoirs = context.buffer(reservoirs.previous).address,
                .bounceHits = context.buffer(bounceHits).address,
                .surfaces = context.buffer(surfaces.current).address,
                .previousSurfaces = context.buffer(surfaces.previous).address,
                .instanceRemap = instanceRemap,
                .blueNoise = blueNoise,
                .packedEmitters = context.buffer(packedEmitters).address,
                .emitterCodes = context.buffer(emitterCodes).address,
                .previousLightGroups = previousLightGroups,
                .emitterRemap = emitterRemap,
                .lightChanges = lightChanges,
                .tables = tableDesc,
                .grid = bound,
                .viewToWorld = viewToWorld,
                .previousViewToWorld = previousViewToWorld,
                .size = {extent.width, extent.height},
                .pixelSpread = pixelSpread,
                .emitterCount = emitterCount,
                .frameIndex = frameIndex,
                .seed = seed,
                .lightCandidates = lightCandidates,
                .bsdfCandidates = bsdfCandidates,
                .triangleSampling = triangleSampling,
                .diffuse = context.image(diffuse).storageSlot,
                .specular = context.image(specular).storageSlot,
                .direct = direct.index != graph::ImageRef{}.index ? context.image(direct).storageSlot : 0,
                .output = context.image(output).storageSlot,
                .exposure = exposure,
                .emitterRemapCount = emitterRemapCount,
                .lightChangeCount = lightChangeCount,
                .temporalReuse = temporalReuse ? 1U : 0U,
                .historyLimit = historyLimit,
                .biasCorrection = biasCorrection,
                .spatialReuse = spatialReuse ? 1U : 0U,
                .spatialNeighbors = spatialNeighbors,
                .spatialRadius = spatialRadius,
                .spatialBiasCorrection = spatialBiasCorrection,
                .terminatorCutoff = terminatorCutoff,
                .lightChangeHistoryLimit = lightChangeHistoryLimit,
                .movingLightHistoryLimit = movingLightHistoryLimit,
                .occluderInfluence = occluderInfluence,
                .giOccluderHistory = giOccluderHistory,
                .occluderFrames = occluderFrames,
                .giJacobianLimit = giJacobianLimit,
                .spatialNeighborsLongHistory = spatialNeighborsLongHistory,
                .spatialLongHistory = spatialLongHistory,
                .spatialNeighborsSettled = spatialNeighborsSettled,
                .checkerboard = checkerboard ? 1U : 0U,
                .instanceRemapCount = instanceRemapCount,
                .previousTanHalfFovY = previousTanHalfFovY,
                .previousValid = previousValid ? 1U : 0U,
                .visibilityReuse = visibilityReuse ? 1U : 0U,
                .sampling = sampling,
                .view = view,
                .motion = context.image(motion).storageSlot,
                .historySelection = historySelection,
                .indirectBounces = indirectBounces,
                .indirectResolution = indirectResolution,
                .indirectDiffuse = indirectBounces > 0 ? context.image(indirectDiffuse).storageSlot : 0,
                .indirectSpecular = indirectBounces > 0 ? context.image(indirectSpecular).storageSlot : 0,
                .indirect = indirect.index != graph::ImageRef{}.index ? context.image(indirect).storageSlot : 0,
                .nearMirrorBsdfCandidates = nearMirrorBsdfCandidates,
                .nearMirrorTemporalReuse = nearMirrorTemporalReuse ? 1U : 0U,
                .cacheOn = cacheOn ? 1U : 0U,
                .cache = cache,
                .cacheTrainingBoost = cacheTrainingBoost ? 1U : 0U,
                .cacheTermination = cacheTermination ? 1U : 0U,
                .cacheCellsPerDistance = cacheCellsPerDistance,
                .cacheTerminationAlpha = cacheTerminationAlpha,
                .cacheSelfTraining = cacheSelfTraining,
                .cacheSelfTrainingDepth = cacheSelfTrainingDepth,
                .cacheGlossyVerticesFree = cacheGlossyVerticesFree ? 1U : 0U,
                .cacheLightChangeCut = cacheLightChangeCut ? 1U : 0U,
                .cacheTrainingTile = cacheTrainingTile,
                .cacheCoarse = cacheCoarse,
                .glassGather = glassGather,
                .denoise = denoiseParams,
                .guide = guide,
                .mutations = mutations,
                .mutationAngleMin = std::min(mutationAngleMin, mutationAngleMax),
                .mutationAngleMax = std::max(mutationAngleMin, mutationAngleMax),
                .giOn = giOn,
                .giSamples = giOn != 0 ? context.buffer(giSamples).address : 0,
                .giReservoirs = giOn != 0 ? context.buffer(giReservoirs.current).address : 0,
                .previousGiReservoirs = giOn != 0 ? context.buffer(giReservoirs.previous).address : 0,
                .giTemporalReuse = giOn != 0 ? giTemporalReuse : 0U,
                .giSpatialNeighbors = giSpatialNeighbors,
                .giHistoryLimit = giHistoryLimit,
                .giBoilingFilter = giBoilingFilter,
                .giMutations = giMutations,
                .giRoughAlpha = giRoughAlpha,
                .giLightChangeFrames = giLightChangeFrames,
                .textureFootprintScale = textureFootprintScale,
                .primaryNormalFiltering = primaryNormalFiltering,
                .pathTextureFootprint = pathTextureFootprint,
                .giTemporalReservoirs = giOn == 0                 ? 0
                                        : giSpatialNeighbors != 0 ? context.buffer(giTemporal).address
                                                                  : context.buffer(giReservoirs.current).address,
                .replacements =
                    replacements.index != graph::BufferRef{}.index ? context.buffer(replacements).address : uint64_t{0},
                .giReconnectionDistance = giReconnectionDistance,
                .continuationStride = kContinuationGroups * kContinuationGroupSize,
                .continuations = continuations.index != graph::BufferRef{}.index ? context.buffer(continuations).address
                                                                                 : uint64_t{0},
                .continuationCounts = continuationCounts.index != graph::BufferRef{}.index
                                          ? context.buffer(continuationCounts).address
                                          : uint64_t{0},
                .cacheSharpReflections = cacheSharpReflections ? 1U : 0U,
                .cacheJitter = cacheJitter,
                .indirectTerms = indirectTerms,
                .lightOnlyMisAlpha = lightOnlyMisAlpha,
                .lightOnlyCandidateAlpha = lightOnlyCandidateAlpha,
                .giHalfResolutionReuse = giHalfResolutionReuse,
                .giRoughReceivers = giRoughReceivers,
                .cacheTrainingRandomView = cacheTrainingRandomView ? 1U : 0U,
                .glassInnerReflections = glassInner,
                .glassHits =
                    glassHits.index != graph::BufferRef{}.index ? context.buffer(glassHits).address : uint64_t{0},
                .glassReflectionLimit = glassReflectionLimit,
                .glassFrontPath = glassFrontPath,
                .glassList =
                    glassList.index != graph::BufferRef{}.index ? context.buffer(glassList).address : uint64_t{0},
                .glassPixels =
                    glassPixels.index != graph::BufferRef{}.index ? context.buffer(glassPixels).address : uint64_t{0},
                .causticMnee = causticMnee,
                .causticLightOnly = causticLightOnly,
                .causticCachePaths = causticCachePaths,
                .dispersionFlags = dispersionFlags,
                .causticList =
                    causticList.index != graph::BufferRef{}.index ? context.buffer(causticList).address : uint64_t{0},
                .causticPixels = causticPixels.index != graph::BufferRef{}.index ? context.buffer(causticPixels).address
                                                                                 : uint64_t{0},
                .directLuminance = confidenceBuffer(0),
                .previousDirectLuminance = confidenceBuffer(1),
                .gradients = confidenceBuffer(2),
                .gradientsSwap = confidenceBuffer(3),
                .confidence = confidenceBuffer(4),
                .previousConfidence = confidenceBuffer(5),
                .historyConfidence = confidence.on ? 1U : 0U,
                .confidenceStep = 0,
                .confidenceSensitivity = confidence.sensitivity,
                .confidenceDarknessBias = confidence.darknessBias,
                .confidenceBlend = confidence.blend,
                .confidenceHistoryValid = confidence.historyValid ? 1U : 0U,
                .glassSpheres = glassSpheres,
                .glassSphereCount = glassSphereCount,
                .causticReach = causticReach,
                .thinGlass = thinGlass,
                .trainingRoulette = trainingRoulette,
                .glassLeftover = glassLeftover.index != graph::BufferRef{}.index ? context.buffer(glassLeftover).address
                                                                                 : uint64_t{0},
                .glassLayer =
                    glassLayer.index != graph::BufferRef{}.index ? context.buffer(glassLayer).address : uint64_t{0},
                .glassFaces = glassLayer.index != graph::BufferRef{}.index ? context.buffer(glassFaces.current).address
                                                                           : uint64_t{0},
                .previousGlassFaces = glassLayer.index != graph::BufferRef{}.index && glassHistoryValid != 0
                                          ? context.buffer(glassFaces.previous).address
                                          : uint64_t{0},
                .glassHistory = glassLayer.index != graph::BufferRef{}.index
                                    ? context.buffer(glassHistory.current).address
                                    : uint64_t{0},
                .previousGlassHistory = glassLayer.index != graph::BufferRef{}.index && glassHistoryValid != 0
                                            ? context.buffer(glassHistory.previous).address
                                            : uint64_t{0},
                .glassKeys =
                    glassKeys.index != graph::BufferRef{}.index ? context.buffer(glassKeys).address : uint64_t{0},
                .glassHistoryValid = glassHistoryValid,
                .glassHistoryMax = glassHistoryMax,
                .glassLayerFireflyScale = glassFirefly,
                .glassFilterStride = 1,
                .glassFilterIn = uint64_t{0},
                .glassFilterOut = glassFilter.index != graph::BufferRef{}.index ? context.buffer(glassFilter).address
                                                                                : uint64_t{0}, // the first image
                .glassFilterLast = 0,
                .glassFilterSigma = glassFilterSigma,
                .mirrorPlanes = mirrorPlanes,
                .mirrorPlaneCount = mirrorPlaneCount,
                .mirrorNee = mirrorNee,
                .glassFilterCurvedScale = glassFilterCurved,
                .glassLayerFireflyHistory = glassFireflyHistory,
                .glassTreeReceiveOnly = glassTreeReceiveOnly,
                .glassCurvedHistory = glassCurvedHistory,
                .coatLayer = coatLayer,
                .tanHalfFovY = tanHalfFovY,
            };
        };

    const VkExtent2D indirectThreads = indirectExtent(frame.extent, settings.indirectResolution);
    const uint2 frameGroups{groupCount(activeWidth), groupCount(frame.extent.height)};
    const uint2 indirectGroups{groupCount(indirectThreads.width), groupCount(indirectThreads.height)};
    // With layer lists, passes.LayerLists clears the counts after reading last frame's.
    if (!layerLists || !graph.contentsValid(resources.continuationCounts)) {
        graph.addPass("continuation clear", {use(resources.continuationCounts, Usage::TransferDst)},
                      [counts = resources.continuationCounts](graph::PassContext& context) {
                          context.commands().fillBuffer(context.buffer(counts), 0);
                          return Result<>{};
                      });
    }
    graph::BufferRef layerArguments;
    if (layerLists) {
        layerArguments = graph.createBuffer({.name = "layer list arguments",
                                             .size = uint64_t{VCPT_LAYER_ARGUMENTS} * 3 * sizeof(uint32_t),
                                             .usage = VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT});
        const shared::LayerListsParams lists{
            .counts = 0,
            .arguments = 0,
            .frameGroups = frameGroups,
            .indirectGroups = indirectGroups,
            // A checkerboard frame renders, and so counts, half the pixels.
            .limit = settings.layerListLimit * static_cast<float>(frame.extent.width) *
                     static_cast<float>(frame.extent.height) * (checkerboard ? 0.5F : 1.0F),
            .countCount = kContinuationCounts,
        };
        graph.addPass(
            "layer lists",
            {use(resources.continuationCounts, Usage::ComputeReadWrite), use(layerArguments, Usage::ComputeWrite)},
            [this, lists, counts = resources.continuationCounts,
             layerArguments](graph::PassContext& context) -> Result<> {
                shared::LayerListsParams listParams = lists;
                listParams.counts = context.buffer(counts).address;
                listParams.arguments = context.buffer(layerArguments).address;
                return context.commands().dispatch(m_layerLists, listParams, 1);
            });
    }

    // Adds a pass over the frame's threads, or with `indirect` the indirect path's. With layer lists, both of its
    // pipelines are dispatched, and one of them has no groups; then, where the pass has a pipeline for its list, a pass
    // named "`name` layers" runs that, over the same resources.
    const auto addLayeredPass = [&](const char* name, std::vector<graph::Access> accesses,
                                    const LayeredPipeline& pipeline, bool indirect) {
        const uint2 groups = indirect ? indirectGroups : frameGroups;
        if (!layerLists) {
            graph.addPass(name, std::move(accesses),
                          [variant = pipeline.pick(layers), params, groups](graph::PassContext& context) -> Result<> {
                              return context.commands().dispatch(variant, params(context), groups.x, groups.y);
                          });
            return;
        }
        const bool hasList = !pipeline.listed.isNull();
        std::vector<graph::Access> listed;
        if (hasList) {
            listed = accesses;
            listed.push_back(use(resources.continuations, Usage::ComputeRead));
            listed.push_back(use(resources.continuationCounts, Usage::ComputeRead));
            accesses.push_back(use(resources.continuations, Usage::ComputeWrite));
            accesses.push_back(use(resources.continuationCounts, Usage::ComputeReadWrite));
        }
        accesses.push_back(use(layerArguments, Usage::IndirectRead));
        graph.addPass(name, std::move(accesses),
                      [pipeline, params, layerArguments, indirect](graph::PassContext& context) -> Result<> {
                          const auto passParams = params(context);
                          const rhi::Buffer& arguments = context.buffer(layerArguments);
                          const auto offset = [indirect](uint32_t first) {
                              return uint64_t{first + (indirect ? 1U : 0U)} * 3 * sizeof(uint32_t);
                          };
                          const Result<> plain = context.commands().dispatchIndirect(
                              pipeline.plain, passParams, arguments, offset(VCPT_LAYER_ARGUMENTS_LISTED));
                          if (!plain) {
                              return plain;
                          }
                          return context.commands().dispatchIndirect(pipeline.layered, passParams, arguments,
                                                                     offset(VCPT_LAYER_ARGUMENTS_WHOLE));
                      });
        if (hasList) {
            graph.addPass(std::format("{} layers", name), std::move(listed),
                          [variant = pipeline.listed, params](graph::PassContext& context) -> Result<> {
                              return context.commands().dispatch(variant, params(context), kContinuationGroups);
                          });
        }
    };

    std::vector<graph::Access> emitters = scene.reads;
    emitters.push_back(use(resources.packedEmitters, Usage::ComputeWrite));
    emitters.push_back(use(resources.emitterCodes, Usage::ComputeWrite));
    graph.addPass("restir emitters", std::move(emitters),
                  [this, params, count = scene.emitterCount](graph::PassContext& context) -> Result<> {
                      constexpr uint32_t kEmitterGroupSize = 64; // passes.RestirEmitters'
                      return context.commands().dispatch(
                          m_restirEmitters, params(context),
                          std::max((count + kEmitterGroupSize - 1) / kEmitterGroupSize, 1U));
                  });

    std::vector<graph::Access> candidates = scene.reads;
    candidates.push_back(use(resources.packedEmitters, Usage::ComputeRead));
    candidates.push_back(use(resources.emitterCodes, Usage::ComputeRead));
    candidates.push_back(use(tables.buffer, Usage::ComputeRead));
    candidates.push_back(use(resources.hits.current, Usage::ComputeRead));
    useReplacements(candidates, resources);
    candidates.push_back(use(resources.candidates, Usage::ComputeWrite));
    candidates.push_back(use(resources.bounceHits, Usage::ComputeWrite));
    candidates.push_back(use(resources.surfaces.current, Usage::ComputeWrite));
    if (noise.address != 0) {
        candidates.push_back(use(noise.buffer, Usage::ComputeRead));
    }
    readLightGrid(candidates, grid, resources);
    if (resources.guide) { // 7a records its shadow rays (an occluded one reads the history: core.LightGuide)
        for (const graph::BufferRef buffer : {resources.guideFingerprints, resources.guideEmitters,
                                              resources.guideCounts, resources.guideUnlistedCounts}) {
            candidates.push_back(use(buffer, Usage::ComputeReadWrite));
        }
        candidates.push_back(use(resources.guideHistory, Usage::ComputeRead));
    }
    // Everything `restir candidates` touches, and the list it leaves (decision 0109).
    std::vector<graph::Access> candidatesContinuing = candidates;
    candidatesContinuing.push_back(use(resources.continuations, Usage::ComputeRead));
    candidatesContinuing.push_back(use(resources.continuationCounts, Usage::ComputeRead));
    candidates.push_back(use(resources.continuations, Usage::ComputeWrite));
    candidates.push_back(use(resources.continuationCounts, Usage::ComputeReadWrite));
    const bool lightOnly = settings.lightOnlyCandidateAlpha > 0.0F;
    const rhi::PipelineHandle continueVariant =
        (lightOnly ? m_restirCandidatesContinueLightOnly : m_restirCandidatesContinue).pick(layers);
    addLayeredPass("restir candidates", std::move(candidates),
                   lightOnly ? m_restirCandidatesLightOnly : m_restirCandidates, false);
    graph.addPass("restir candidates continue", std::move(candidatesContinuing),
                  [continueVariant, params](graph::PassContext& context) -> Result<> {
                      return context.commands().dispatch(continueVariant, params(context), kContinuationGroups);
                  });

    // 7b and 7c: ReSTIR DI's temporal and spatial reuse. They depend on 7a's candidates only, so where they run
    // among the indirect chain's passes decides only what can overlap under precise sync (RealtimeSettings::
    // diReuseOrder; the design notes, A7).
    const auto declareDiReuse = [&] {
        std::vector<graph::Access> temporal = scene.reads;
        temporal.push_back(use(tables.buffer, Usage::ComputeRead));
        temporal.push_back(use(resources.packedEmitters, Usage::ComputeRead));
        temporal.push_back(use(resources.emitterCodes, Usage::ComputeRead));
        temporal.push_back(use(resources.hits.current, Usage::ComputeRead));
        useReplacements(temporal, resources);
        temporal.push_back(use(resources.hits.previous, Usage::ComputeRead));
        temporal.push_back(use(resources.reprojection, Usage::ComputeRead));
        temporal.push_back(use(resources.motion, Usage::ComputeRead));
        temporal.push_back(use(resources.candidates, Usage::ComputeRead));
        temporal.push_back(use(resources.reservoirs.previous, Usage::ComputeRead));
        temporal.push_back(use(resources.surfaces.current, Usage::ComputeRead));
        temporal.push_back(use(resources.surfaces.previous, Usage::ComputeRead));
        temporal.push_back(use(resources.temporal, Usage::ComputeWrite));
        addLayeredPass("restir temporal", std::move(temporal), m_restirTemporal, false);

        if (settings.spatialReuse) {
            std::vector<graph::Access> spatial = scene.reads;
            spatial.push_back(use(tables.buffer, Usage::ComputeRead));
            spatial.push_back(use(resources.packedEmitters, Usage::ComputeRead));
            spatial.push_back(use(resources.emitterCodes, Usage::ComputeRead));
            spatial.push_back(use(resources.hits.current, Usage::ComputeRead));
            useReplacements(spatial, resources);
            spatial.push_back(use(resources.candidates, Usage::ComputeRead)); // their M, for the neighbor count
            spatial.push_back(use(resources.reprojection, Usage::ComputeRead));
            spatial.push_back(use(resources.temporal, Usage::ComputeRead));
            spatial.push_back(use(resources.surfaces.current, Usage::ComputeRead));
            if (noise.address != 0) {
                spatial.push_back(use(noise.buffer, Usage::ComputeRead));
            }
            spatial.push_back(use(resources.reservoirs.current, Usage::ComputeWrite));
            addLayeredPass("restir spatial", std::move(spatial), m_restirSpatial, false);
        }
    };
    if (settings.diReuseOrder == DiReuseOrder::BeforeTraining) {
        declareDiReuse();
    }

    if (resources.cache) {
        // 8a: training paths into the radiance cache, one thread per tile; 8b: the resolve, one per entry. Both before
        // 8c, so this frame's rendering paths read this frame's cache (design note, "Where the passes go").
        std::vector<graph::Access> training = scene.reads;
        training.push_back(use(tables.buffer, Usage::ComputeRead));
        training.push_back(use(resources.packedEmitters, Usage::ComputeRead));
        training.push_back(use(resources.emitterCodes, Usage::ComputeRead));
        training.push_back(use(resources.hits.current, Usage::ComputeRead));
        useReplacements(training, resources);
        training.push_back(use(resources.reprojection, Usage::ComputeRead));
        readLightGrid(training, grid, resources);
        for (const graph::BufferRef buffer : cacheWrites(resources)) {
            training.push_back(use(buffer, Usage::ComputeReadWrite));
        }
        training.push_back(use(resources.cacheMoments, Usage::ComputeRead)); // frames without samples, for the cuts
        readLightGuide(training, resources);
        const uint32_t tile = std::clamp(settings.cacheTrainingTile, kMinCacheTrainingTile, kMaxCacheTrainingTile);
        const uint32_t tilesX = (frame.extent.width + tile - 1) / tile;
        const uint32_t tilesY = (frame.extent.height + tile - 1) / tile;
        // Panes only in the glass variant (decision 0195): their walk costs the pass a register tier.
        const rhi::PipelineHandle trainingPipeline = (resources.causticTwins           ? m_cacheTrainingCaustics
                                                      : scene.glass || scene.thinGlass ? m_cacheTrainingGlass
                                                                                       : m_cacheTraining)
                                                         .pick(layers);
        const bool causticWalks = resources.causticTwins;
        if (causticWalks) {
            training.push_back(use(resources.causticList, Usage::ComputeReadWrite));
            training.push_back(use(resources.causticPixels, Usage::ComputeWrite));
        }
        graph.addPass("cache training", std::move(training),
                      [trainingPipeline, params, tilesX, tilesY](graph::PassContext& context) -> Result<> {
                          return context.commands().dispatch(trainingPipeline, params(context), groupCount(tilesX),
                                                             groupCount(tilesY));
                      });
        // The training paths' caustic walks (decision 0176): the listed start vertices' estimates, into their caustic
        // cells before the resolve.
        if (causticWalks) {
            std::vector<graph::Access> walks = scene.reads;
            walks.push_back(use(tables.buffer, Usage::ComputeRead));
            walks.push_back(use(resources.packedEmitters, Usage::ComputeRead));
            walks.push_back(use(resources.emitterCodes, Usage::ComputeRead));
            walks.push_back(use(resources.hits.current, Usage::ComputeRead));
            useReplacements(walks, resources);
            walks.push_back(use(resources.surfaces.current, Usage::ComputeRead));
            readLightGrid(walks, grid, resources);
            for (const graph::BufferRef buffer : cacheWrites(resources)) {
                walks.push_back(use(buffer, Usage::ComputeReadWrite));
            }
            walks.push_back(use(resources.cacheMoments, Usage::ComputeRead));
            walks.push_back(use(resources.causticList, Usage::IndirectRead));
            walks.push_back(use(resources.causticList, Usage::ComputeRead));
            walks.push_back(use(resources.causticPixels, Usage::ComputeRead));
            graph.addPass("caustic training arguments", {use(resources.causticList, Usage::ComputeReadWrite)},
                          [this, params](graph::PassContext& context) -> Result<> {
                              return context.commands().dispatch(m_causticTrainingArguments, params(context), 1);
                          });
            graph.addPass("cache caustic walks", std::move(walks),
                          [pipeline = m_cacheCausticWalks.pick(layers), params,
                           list = resources.causticList](graph::PassContext& context) -> Result<> {
                              constexpr uint64_t kTrainingArguments = 4 * sizeof(uint32_t); // the list's second four
                              return context.commands().dispatchIndirect(pipeline, params(context),
                                                                         context.buffer(list), kTrainingArguments);
                          });
        }
        std::vector<graph::Access> resolve;
        for (const graph::BufferRef buffer : cacheWrites(resources)) {
            resolve.push_back(use(buffer, Usage::ComputeReadWrite));
        }
        resolve.push_back(use(resources.cacheResolved, Usage::ComputeReadWrite));
        resolve.push_back(use(resources.cacheMoments, Usage::ComputeReadWrite));
        graph.addPass(
            "cache resolve", std::move(resolve),
            [this, params, lightChange = settings.cacheLightChangeCut ? settings.cacheLightChangeHistory : UINT32_MAX,
             movingLight = settings.cacheLightChangeCut ? settings.cacheMovingLightHistory : UINT32_MAX,
             occluder = settings.cacheLightChangeCut ? settings.cacheOccluderHistory
                                                     : UINT32_MAX](graph::PassContext& context) -> Result<> {
                const shared::RestirParams restir = params(context);
                const shared::CacheResolveParams resolveParams{
                    .cache = restir.cache,
                    .exposure = restir.exposure,
                    .lightChangeHistory = lightChange,
                    .movingLightHistory = movingLight,
                    .occluderHistory = occluder,
                    .coarseThinning = (restir.cacheCoarse & VCPT_CACHE_COARSE_THINNING_BIT) != 0U ? 1U : 0U,
                };
                constexpr uint32_t kResolveGroupSize = 64; // passes.CacheResolve's
                return context.commands().dispatch(m_cacheResolve, resolveParams, kCacheCapacity / kResolveGroupSize);
            });
    }

    if (settings.diReuseOrder == DiReuseOrder::BeforeIndirect) {
        declareDiReuse();
    }

    const bool indirect = settings.indirectBounces > 0;
    if (indirect) {
        // 8c: the indirect path from 7a's bounce hits, one thread per traced pixel.
        std::vector<graph::Access> accesses = scene.reads;
        accesses.push_back(use(tables.buffer, Usage::ComputeRead));
        accesses.push_back(use(resources.packedEmitters, Usage::ComputeRead));
        accesses.push_back(use(resources.emitterCodes, Usage::ComputeRead));
        accesses.push_back(use(resources.hits.current, Usage::ComputeRead));
        useReplacements(accesses, resources);
        accesses.push_back(use(resources.bounceHits, Usage::ComputeRead));
        if (noise.address != 0) {
            accesses.push_back(use(noise.buffer, Usage::ComputeRead));
        }
        readLightGrid(accesses, grid, resources);
        for (const graph::ImageRef image :
             {resources.indirectDiffuse, resources.indirectSpecular, resources.indirect}) {
            if (image.index != graph::ImageRef{}.index) { // the composite is optional
                accesses.push_back(use(image, Usage::ComputeWrite));
            }
        }
        if (resources.normalDetail) {
            accesses.push_back(use(resources.indirectDirection, Usage::ComputeWrite));
        }
        readLightGuide(accesses, resources);
        if (resources.cache) { // the paths end in it (pathCacheLight reads the moments for the light change cut)
            for (const graph::BufferRef buffer :
                 {resources.cacheFingerprints, resources.cacheResolved, resources.cacheMoments}) {
                accesses.push_back(use(buffer, Usage::ComputeRead));
            }
        }
        if (settings.view == RealtimeView::IndirectEnds) {
            accesses.push_back(use(output, Usage::ComputeWrite));
        }
        if (resources.gi) {
            accesses.push_back(use(resources.giSamples, Usage::ComputeWrite));
        }
        // Everything `indirect` touches, and the list it leaves (decision 0109).
        std::vector<graph::Access> continuing = accesses;
        continuing.push_back(use(resources.continuations, Usage::ComputeRead));
        // Read and written: the continuation takes its paths by a counter (path regeneration).
        continuing.push_back(use(resources.continuationCounts, Usage::ComputeReadWrite));
        accesses.push_back(use(resources.continuations, Usage::ComputeWrite));
        accesses.push_back(use(resources.continuationCounts, Usage::ComputeReadWrite));
        addLayeredPass("indirect", std::move(accesses), m_indirect, true);
        // With caustics by manifold next event estimation, the variant that weighs the caustics the paths find against
        // it.
        // Without the sheen's code where no material has sheen (decision 0198).
        const rhi::PipelineHandle continuePipeline = resources.caustics != VCPT_CAUSTICS_OFF
                                                         ? m_indirectContinueCaustics.pick(layers)
                                                     : !layers && !scene.sheen ? m_indirectContinueNoSheen
                                                                               : m_indirectContinue.pick(layers);
        graph.addPass("indirect continue", std::move(continuing),
                      [continuePipeline, params](graph::PassContext& context) -> Result<> {
                          return context.commands().dispatch(continuePipeline, params(context), kContinuationGroups);
                      });
        if (resources.gi) {
            // ReSTIR GI's temporal reuse: each traced pixel's fresh sample with last frame's reservoir.
            std::vector<graph::Access> temporalGi = scene.reads;
            temporalGi.push_back(use(tables.buffer, Usage::ComputeRead));
            temporalGi.push_back(
                use(resources.hits.current, Usage::ComputeRead)); // historyPixel reads both frames' hits
            temporalGi.push_back(use(resources.hits.previous, Usage::ComputeRead));
            useReplacements(temporalGi, resources);
            temporalGi.push_back(use(resources.reprojection, Usage::ComputeRead));
            temporalGi.push_back(use(resources.motion, Usage::ComputeRead));
            temporalGi.push_back(use(resources.surfaces.current, Usage::ComputeRead));
            temporalGi.push_back(use(resources.surfaces.previous, Usage::ComputeRead));
            temporalGi.push_back(use(resources.giSamples, Usage::ComputeRead));
            temporalGi.push_back(use(resources.giReservoirs.previous, Usage::ComputeRead));
            temporalGi.push_back(
                use(resources.giSpatial ? resources.giTemporal : resources.giReservoirs.current, Usage::ComputeWrite));
            readLightGrid(temporalGi, grid, resources);
            addLayeredPass("restir gi temporal", std::move(temporalGi), m_restirGiTemporal, true);
            if (settings.restirGiBoilingFilter > 0.0F) {
                // RTXDI's boiling filter on the temporal reservoirs, in place (a bias, off by default: decision 0073).
                const graph::BufferRef temporalOut =
                    resources.giSpatial ? resources.giTemporal : resources.giReservoirs.current;
                graph.addPass("restir gi boiling filter", {use(temporalOut, Usage::ComputeReadWrite)},
                              [this, params, indirectThreads](graph::PassContext& context) -> Result<> {
                                  return context.commands().dispatch(
                                      m_restirGiBoilingFilter, params(context),
                                      groupCount(indirectThreads.width, kGiBoilingGroupSize),
                                      groupCount(indirectThreads.height, kGiBoilingGroupSize));
                              });
            }
            if (resources.giSpatial) {
                // ReSTIR GI's spatial reuse: each traced pixel's temporal reservoir with its neighbors'.
                std::vector<graph::Access> spatialGi = scene.reads;
                spatialGi.push_back(use(tables.buffer, Usage::ComputeRead));
                spatialGi.push_back(use(resources.hits.current, Usage::ComputeRead));
                useReplacements(spatialGi, resources);
                spatialGi.push_back(use(resources.surfaces.current, Usage::ComputeRead));
                spatialGi.push_back(use(resources.giTemporal, Usage::ComputeRead));
                spatialGi.push_back(use(resources.giReservoirs.current, Usage::ComputeWrite));
                readLightGrid(spatialGi, grid, resources);
                addLayeredPass("restir gi spatial", std::move(spatialGi), m_restirGiSpatial, true);
            }
            // ReSTIR GI's shading: each traced pixel's GI reservoir in place of 8c's light (near-mirrors keep 8c's).
            std::vector<graph::Access> shading = scene.reads;
            shading.push_back(use(tables.buffer, Usage::ComputeRead));
            shading.push_back(use(resources.hits.current, Usage::ComputeRead));
            useReplacements(shading, resources);
            // Read and written: mutations store the moved sample for the next frame's reuse.
            shading.push_back(use(resources.giReservoirs.current, Usage::ComputeReadWrite));
            if (resources.cache && settings.restirGiMutations > 0) { // mutated points read the cache's light
                for (const graph::BufferRef buffer :
                     {resources.cacheFingerprints, resources.cacheResolved, resources.cacheMoments}) {
                    shading.push_back(use(buffer, Usage::ComputeRead));
                }
            }
            for (const graph::ImageRef image :
                 {resources.indirectDiffuse, resources.indirectSpecular, resources.indirect}) {
                if (image.index != graph::ImageRef{}.index) { // the composite is optional
                    shading.push_back(use(image, Usage::ComputeReadWrite));
                }
            }
            if (resources.normalDetail) {
                shading.push_back(use(resources.indirectDirection, Usage::ComputeReadWrite));
            }
            readLightGrid(shading, grid, resources);
            addLayeredPass("restir gi shade", std::move(shading), m_restirGiShade, true);
        }
    }

    if (settings.diReuseOrder == DiReuseOrder::AfterIndirect) {
        declareDiReuse();
    }

    std::vector<graph::Access> shade = scene.reads;
    shade.push_back(use(tables.buffer, Usage::ComputeRead));
    shade.push_back(use(resources.hits.current, Usage::ComputeRead));
    useReplacements(shade, resources);
    shade.push_back(use(resources.reservoirs.current, Usage::ComputeReadWrite));
    shade.push_back(use(resources.surfaces.current, Usage::ComputeRead));
    shade.push_back(use(resources.packedEmitters, Usage::ComputeRead));
    shade.push_back(use(resources.emitterCodes, Usage::ComputeRead));
    readLightGrid(shade, grid, resources);
    for (const graph::ImageRef image : {resources.diffuse, resources.specular, resources.direct, output}) {
        if (image.index != graph::ImageRef{}.index) { // the direct composite is optional
            shade.push_back(use(image, Usage::ComputeWrite));
        }
    }
    if (resources.normalDetail) {
        shade.push_back(use(resources.directDirection, Usage::ComputeWrite));
    }
    if (indirect) { // the lit view adds it
        shade.push_back(use(resources.indirectDiffuse, Usage::ComputeRead));
        shade.push_back(use(resources.indirectSpecular, Usage::ComputeRead));
    }
    if (resources.cache) { // the cache views read it
        for (const graph::BufferRef buffer :
             {resources.cacheFingerprints, resources.cacheResolved, resources.cacheStats}) {
            shade.push_back(use(buffer, Usage::ComputeRead));
        }
    }
    if (resources.guide) { // 7d records its shadow rays; the guide view reads the history
        for (const graph::BufferRef buffer : {resources.guideFingerprints, resources.guideEmitters,
                                              resources.guideCounts, resources.guideUnlistedCounts}) {
            shade.push_back(use(buffer, Usage::ComputeReadWrite));
        }
        shade.push_back(use(resources.guideHistory, Usage::ComputeRead));
    }
    // Caustics by manifold next event estimation (RealtimeSettings::causticMnee) only where some material is glass: the
    // shading lists the pixels whose light sample's seed crosses glass, and passes.Caustics walks them alone, adding
    // their light before the checkerboard's fill reads it (decision 0174).
    // With the radiance cache's caustic cells (decision 0176) the shading reads them itself.
    const bool caustics = resources.caustics == VCPT_CAUSTICS_MNEE || resources.caustics == VCPT_CAUSTICS_MNEE_ALONE;
    if (caustics) {
        shade.push_back(use(resources.causticList, Usage::ComputeReadWrite));
        shade.push_back(use(resources.causticPixels, Usage::ComputeWrite));
    }
    if (resources.historyConfidence) {
        shade.push_back(use(resources.directLuminance.current, Usage::ComputeWrite));
    }
    if (resources.caustics == VCPT_CAUSTICS_CACHE) {
        shade.push_back(use(resources.cacheMoments, Usage::ComputeRead));
        if (resources.indirect.index != graph::ImageRef{}.index) {
            shade.push_back(use(resources.indirect, Usage::ComputeReadWrite));
        }
    }
    addLayeredPass("restir shade", std::move(shade),
                   resources.caustics != VCPT_CAUSTICS_OFF ? m_restirShadeCaustics : m_restirShade, false);
    if (caustics) {
        std::vector<graph::Access> walk = scene.reads;
        walk.push_back(use(tables.buffer, Usage::ComputeRead));
        walk.push_back(use(resources.hits.current, Usage::ComputeRead));
        useReplacements(walk, resources);
        walk.push_back(use(resources.surfaces.current, Usage::ComputeRead));
        walk.push_back(use(resources.packedEmitters, Usage::ComputeRead));
        walk.push_back(use(resources.emitterCodes, Usage::ComputeRead));
        readLightGrid(walk, grid, resources);
        walk.push_back(use(resources.causticList, Usage::IndirectRead));
        walk.push_back(use(resources.causticList, Usage::ComputeRead));
        walk.push_back(use(resources.causticPixels, Usage::ComputeRead));
        for (const graph::ImageRef image : {resources.diffuse, resources.specular, resources.indirect, output}) {
            if (image.index != graph::ImageRef{}.index) { // the indirect composite is optional
                walk.push_back(use(image, Usage::ComputeReadWrite));
            }
        }
        if (resources.normalDetail) {
            walk.push_back(use(resources.directDirection, Usage::ComputeReadWrite));
        }
        graph.addPass("caustic arguments", {use(resources.causticList, Usage::ComputeReadWrite)},
                      [this, params](graph::PassContext& context) -> Result<> {
                          return context.commands().dispatch(m_causticArguments, params(context), 1);
                      });
        graph.addPass("caustics", std::move(walk),
                      [pipeline = m_caustics.pick(layers), params,
                       list = resources.causticList](graph::PassContext& context) -> Result<> {
                          return context.commands().dispatchIndirect(pipeline, params(context), context.buffer(list),
                                                                     0);
                      });
    }

    if (checkerboard) {
        // The inactive field: each pixel from its four edge neighbors' demodulated light, remodulated by its own
        // albedos; its reuse surface marked unwritten, so next frame's temporal reuse skips it.
        std::vector<graph::Access> resolve = scene.reads;
        resolve.push_back(use(tables.buffer, Usage::ComputeRead));
        resolve.push_back(use(resources.hits.current, Usage::ComputeRead));
        useReplacements(resolve, resources);
        resolve.push_back(use(resources.surfaces.current, Usage::ComputeReadWrite));
        resolve.push_back(use(resources.packedEmitters, Usage::ComputeRead));
        resolve.push_back(use(resources.emitterCodes, Usage::ComputeRead));
        readLightGrid(resolve, grid, resources);
        for (const graph::ImageRef image : {resources.diffuse, resources.specular, resources.direct, output}) {
            if (image.index != graph::ImageRef{}.index) { // the direct composite is optional
                resolve.push_back(use(image, Usage::ComputeReadWrite));
            }
        }
        if (resources.normalDetail) {
            resolve.push_back(use(resources.directDirection, Usage::ComputeReadWrite));
        }
        if (indirect) {
            resolve.push_back(use(resources.indirectDiffuse, Usage::ComputeRead));
            resolve.push_back(use(resources.indirectSpecular, Usage::ComputeRead));
        }
        if (resources.cache) {
            for (const graph::BufferRef buffer :
                 {resources.cacheFingerprints, resources.cacheResolved, resources.cacheStats}) {
                resolve.push_back(use(buffer, Usage::ComputeRead));
            }
        }
        graph.addPass("restir resolve", std::move(resolve),
                      [pipeline = m_restirResolve.pick(layers), params,
                       extent = frame.extent](graph::PassContext& context) -> Result<> {
                          return context.commands().dispatch(
                              pipeline, params(context), groupCount((extent.width + 1) / 2), groupCount(extent.height));
                      });
    }

    if (resources.historyConfidence) {
        // History confidence (the design notes): each 4 x 4 stratum's gradient from 7d's reservoirs
        // and last frame's, the gradients filtered by four a-trous steps, and each pixel's confidence from them.
        const uint32_t strataWidth = (frame.extent.width + kGradientStratum - 1) / kGradientStratum;
        const uint32_t strataHeight = (frame.extent.height + kGradientStratum - 1) / kGradientStratum;
        std::vector<graph::Access> gradients = scene.reads;
        gradients.push_back(use(tables.buffer, Usage::ComputeRead));
        gradients.push_back(use(resources.packedEmitters, Usage::ComputeRead));
        gradients.push_back(use(resources.emitterCodes, Usage::ComputeRead));
        gradients.push_back(use(resources.hits.current, Usage::ComputeRead));
        useReplacements(gradients, resources);
        gradients.push_back(use(resources.hits.previous, Usage::ComputeRead));
        gradients.push_back(use(resources.reprojection, Usage::ComputeRead));
        gradients.push_back(use(resources.motion, Usage::ComputeRead));
        gradients.push_back(use(resources.reservoirs.current, Usage::ComputeRead));
        gradients.push_back(use(resources.reservoirs.previous, Usage::ComputeRead));
        gradients.push_back(use(resources.surfaces.previous, Usage::ComputeRead));
        gradients.push_back(use(resources.directLuminance.current, Usage::ComputeRead));
        gradients.push_back(use(resources.directLuminance.previous, Usage::ComputeRead));
        gradients.push_back(use(resources.gradients, Usage::ComputeWrite));
        graph.addPass("history gradients", std::move(gradients),
                      [pipeline = m_historyGradients.pick(layers), params, strataWidth,
                       strataHeight](graph::PassContext& context) -> Result<> {
                          return context.commands().dispatch(pipeline, params(context), groupCount(strataWidth),
                                                             groupCount(strataHeight));
                      });
        const std::array swap = {resources.gradients, resources.gradientsSwap};
        for (uint32_t step = 0; step < kGradientFilterSteps; ++step) {
            graph.addPass(
                "history gradient filter",
                {use(swap.at(step & 1U), Usage::ComputeRead), use(swap.at(1 - (step & 1U)), Usage::ComputeWrite)},
                [this, params, step, strataWidth, strataHeight](graph::PassContext& context) -> Result<> {
                    shared::RestirParams stepParams = params(context);
                    stepParams.confidenceStep = step;
                    return context.commands().dispatch(m_historyGradientFilter, stepParams, groupCount(strataWidth),
                                                       groupCount(strataHeight));
                });
        }
        std::vector<graph::Access> confidence = {use(resources.reprojection, Usage::ComputeRead),
                                                 use(resources.gradients, Usage::ComputeRead),
                                                 use(resources.confidence.previous, Usage::ComputeRead),
                                                 use(resources.confidence.current, Usage::ComputeWrite)};
        if (settings.view == RealtimeView::Confidence) {
            confidence.push_back(use(output, Usage::ComputeWrite));
        }
        graph.addPass("history confidence", std::move(confidence),
                      [this, params, extent = frame.extent](graph::PassContext& context) -> Result<> {
                          return context.commands().dispatch(m_historyConfidence, params(context),
                                                             groupCount(extent.width), groupCount(extent.height));
                      });
    }

    if (resources.denoise) {
        // 10a: each lobe's direct and indirect light, demodulated, fireflies clamped; at half resolution the indirect
        // light filled from the traced pixels around (reading their reuse surfaces).
        std::vector<graph::Access> input = {
            use(resources.diffuse, Usage::ComputeRead),          use(resources.specular, Usage::ComputeRead),
            use(resources.surfaces.current, Usage::ComputeRead), use(resources.denoiseDiffuse, Usage::ComputeWrite),
            use(resources.denoiseSpecular, Usage::ComputeWrite), use(resources.hits.current, Usage::ComputeRead)};
        useReplacements(input, resources); // each pixel's eye for its reuse surface
        if (indirect) {
            input.push_back(use(resources.indirectDiffuse, Usage::ComputeRead));
            input.push_back(use(resources.indirectSpecular, Usage::ComputeRead));
        }
        if (resources.normalDetail) {
            input.push_back(use(resources.directDirection, Usage::ComputeRead));
            if (indirect) {
                input.push_back(use(resources.indirectDirection, Usage::ComputeRead));
            }
            input.push_back(use(resources.denoiseDirection, Usage::ComputeWrite));
        }
        graph.addPass("denoise input", std::move(input),
                      [this, params, extent = frame.extent](graph::PassContext& context) -> Result<> {
                          return context.commands().dispatch(m_denoiseInput, params(context), groupCount(extent.width),
                                                             groupCount(extent.height));
                      });
        // 10b: the histories, and the lit view remodulated.
        std::vector<graph::Access> accumulation = scene.reads;
        accumulation.push_back(use(tables.buffer, Usage::ComputeRead));
        accumulation.push_back(use(resources.hits.current, Usage::ComputeRead));
        useReplacements(accumulation, resources);
        accumulation.push_back(use(resources.hits.previous, Usage::ComputeRead));
        accumulation.push_back(use(resources.reprojection, Usage::ComputeRead));
        accumulation.push_back(use(resources.motion, Usage::ComputeRead));
        accumulation.push_back(use(resources.denoiseDiffuse, Usage::ComputeRead));
        accumulation.push_back(use(resources.denoiseSpecular, Usage::ComputeRead));
        for (const graph::HistoryImage& image :
             {resources.historyDiffuse, resources.historySpecular, resources.fastDiffuse, resources.fastSpecular}) {
            accumulation.push_back(use(image.previous, Usage::ComputeRead));
            accumulation.push_back(use(image.current, Usage::ComputeWrite));
        }
        if (resources.normalDetail) {
            accumulation.push_back(use(resources.denoiseDirection, Usage::ComputeRead));
            accumulation.push_back(use(resources.historyDirection.previous, Usage::ComputeRead));
            accumulation.push_back(use(resources.historyDirection.current, Usage::ComputeWrite));
        }
        if (resources.clampDebt) {
            accumulation.push_back(use(resources.clampDebts.previous, Usage::ComputeRead));
            accumulation.push_back(use(resources.clampDebts.current, Usage::ComputeWrite));
        }
        const uint32_t filterIterations = std::min(settings.spatialFilterIterations, kMaxSpatialFilterIterations);
        if (filterIterations == 0) {
            accumulation.push_back(use(output, Usage::ComputeWrite));
        }
        accumulation.push_back(use(resources.filterGuide.current, Usage::ComputeWrite));
        if (filterIterations != 0) { // 10b writes step 0's output where both histories are long (decision 0113)
            accumulation.push_back(use(resources.filterDiffuse0, Usage::ComputeWrite));
            accumulation.push_back(use(resources.filterSpecular0, Usage::ComputeWrite));
            if (resources.normalDetail) {
                accumulation.push_back(use(resources.filterDirection0, Usage::ComputeWrite));
            }
        }
        if (resources.filterGuide.previousValid) { // virtual motion's confidence
            accumulation.push_back(use(resources.filterGuide.previous, Usage::ComputeRead));
        }
        if (resources.historyConfidence) { // each history keeps its confidence's share of its frames
            accumulation.push_back(use(resources.confidence.current, Usage::ComputeRead));
        }
        graph.addPass("temporal accumulation", std::move(accumulation),
                      [pipeline = m_temporalAccumulation.pick(layers), params,
                       extent = frame.extent](graph::PassContext& context) -> Result<> {
                          return context.commands().dispatch(pipeline, params(context), groupCount(extent.width),
                                                             groupCount(extent.height));
                      });
        // 10e: the spatial filter's steps, each its own dispatch (step 0 prepares, then one per iteration), the last
        // writing the lit view.
        const std::array filterImages = {resources.filterDiffuse0, resources.filterDiffuse1, resources.filterSpecular0,
                                         resources.filterSpecular1};
        // 10c: the history fix's gather into the filter's second images, which step 0 copies into the histories it
        // fixed (a gather can't write the histories while its neighbors read them).
        const bool historyFix = filterIterations != 0 && settings.historyFixFrames > 0;
        const bool disk = settings.spatialFilterKernel == FilterKernel::Disk;
        if (historyFix) {
            std::vector<graph::Access> fix = {use(resources.filterGuide.current, Usage::ComputeRead),
                                              use(resources.historyDiffuse.current, Usage::ComputeRead),
                                              use(resources.historySpecular.current, Usage::ComputeRead),
                                              use(filterImages[1], Usage::ComputeWrite),
                                              use(filterImages[3], Usage::ComputeWrite)};
            if (resources.normalDetail) {
                fix.push_back(use(resources.historyDirection.current, Usage::ComputeRead));
                fix.push_back(use(resources.filterDirection1, Usage::ComputeWrite));
            }
            graph.addPass("history fix", std::move(fix),
                          [this, params, extent = frame.extent](graph::PassContext& context) -> Result<> {
                              shared::RestirParams stepParams = params(context);
                              stepParams.denoise.filterStep = VCPT_HISTORY_FIX_GATHER;
                              return context.commands().dispatch(m_spatialFilter, stepParams, groupCount(extent.width),
                                                                 groupCount(extent.height));
                          });
        }
        for (uint32_t step = 0; step <= filterIterations && filterIterations != 0; ++step) {
            std::vector<graph::Access> filter = {use(resources.filterGuide.current, Usage::ComputeRead)};
            if (step == 0) {
                // With the history fix, step 0 writes the pixels it fixed into the slow and fast histories.
                const Usage histories = historyFix ? Usage::ComputeReadWrite : Usage::ComputeRead;
                filter.push_back(use(resources.historyDiffuse.current, histories));
                filter.push_back(use(resources.historySpecular.current, histories));
                if (historyFix) {
                    filter.push_back(use(resources.fastDiffuse.current, Usage::ComputeReadWrite));
                    filter.push_back(use(resources.fastSpecular.current, Usage::ComputeReadWrite));
                    filter.push_back(use(filterImages[1], Usage::ComputeRead));
                    filter.push_back(use(filterImages[3], Usage::ComputeRead));
                }
                // Read-write: 10b wrote the pixels whose histories are long, and step 0 writes the rest.
                filter.push_back(use(filterImages[0], Usage::ComputeReadWrite));
                filter.push_back(use(filterImages[2], Usage::ComputeReadWrite));
                if (resources.normalDetail) {
                    filter.push_back(use(resources.historyDirection.current, histories));
                    if (historyFix) {
                        filter.push_back(use(resources.filterDirection1, Usage::ComputeRead));
                    }
                    filter.push_back(use(resources.filterDirection0, Usage::ComputeReadWrite));
                }
            } else {
                const size_t from = (step & 1U) != 0 ? 0 : 1; // step 1 reads image 0 and writes image 1
                filter.push_back(use(filterImages[from], Usage::ComputeRead));
                filter.push_back(use(filterImages[from + 2], Usage::ComputeRead));
                filter.push_back(use(filterImages[1 - from], Usage::ComputeWrite));
                filter.push_back(use(filterImages[3 - from], Usage::ComputeWrite));
                if (resources.normalDetail) {
                    const std::array directions = {resources.filterDirection0, resources.filterDirection1};
                    filter.push_back(use(directions[from], Usage::ComputeRead));
                    filter.push_back(use(directions[1 - from], Usage::ComputeWrite));
                }
                if (step == 1 && settings.spatialFilterFeedback) {
                    filter.push_back(use(resources.historyDiffuse.current, Usage::ComputeReadWrite));
                    filter.push_back(use(resources.historySpecular.current, Usage::ComputeReadWrite));
                    if (resources.normalDetail) {
                        filter.push_back(use(resources.historyDirection.current, Usage::ComputeReadWrite));
                    }
                } else if (disk) { // its radius follows the slow histories' lengths
                    filter.push_back(use(resources.historyDiffuse.current, Usage::ComputeRead));
                    filter.push_back(use(resources.historySpecular.current, Usage::ComputeRead));
                }
                if (step == filterIterations) { // the lit view's remodulation rebuilds the surface
                    for (const graph::Access& access : scene.reads) {
                        filter.push_back(access);
                    }
                    filter.push_back(use(tables.buffer, Usage::ComputeRead));
                    filter.push_back(use(resources.hits.current, Usage::ComputeRead));
                    useReplacements(filter, resources);
                    filter.push_back(use(output, Usage::ComputeWrite));
                }
            }
            const rhi::PipelineHandle pipeline =
                step == 0                  ? m_spatialFilter
                : step == filterIterations ? (disk ? m_spatialFilterDiskLast : m_spatialFilterLast).pick(layers)
                                           : (disk ? m_spatialFilterDiskMiddle : m_spatialFilterMiddle);
            graph.addPass(step == 0 ? "spatial filter prepare" : "spatial filter", std::move(filter),
                          [params, step, pipeline, extent = frame.extent](graph::PassContext& context) -> Result<> {
                              shared::RestirParams stepParams = params(context);
                              stepParams.denoise.filterStep = step;
                              return context.commands().dispatch(pipeline, stepParams, groupCount(extent.width),
                                                                 groupCount(extent.height));
                          });
        }
    }

    if (indirect && resources.glassList.index != graph::BufferRef{}.index) {
        // The light primary surface replacement's refracted chain through glass leaves out (M10 step 2, stage 3 part
        // 3): one more path at each glass-replaced pixel, its front face's reflection, added to the finished lit view.
        std::vector<graph::Access> glass = scene.reads;
        glass.push_back(use(tables.buffer, Usage::ComputeRead));
        glass.push_back(use(resources.packedEmitters, Usage::ComputeRead));
        glass.push_back(use(resources.emitterCodes, Usage::ComputeRead));
        glass.push_back(use(resources.hits.current, Usage::ComputeRead));
        useReplacements(glass, resources);
        if (noise.address != 0) {
            glass.push_back(use(noise.buffer, Usage::ComputeRead));
        }
        readLightGrid(glass, grid, resources);
        readLightGuide(glass, resources);
        if (resources.cache) {
            for (const graph::BufferRef buffer :
                 {resources.cacheFingerprints, resources.cacheResolved, resources.cacheMoments}) {
                glass.push_back(use(buffer, Usage::ComputeRead));
            }
        }
        const bool layer = resources.glassLayer.index != graph::BufferRef{}.index;
        std::vector<graph::Access> front = glass; // what the front reflection's light reads
        if (layer) {
            glass.push_back(use(resources.glassLayer, Usage::ComputeWrite));
            glass.push_back(use(resources.glassFaces.current, Usage::ComputeWrite));
            if (resources.glassKeys.index != graph::BufferRef{}.index) {
                glass.push_back(use(resources.glassKeys, Usage::ComputeWrite));
            }
        }
        // With the layer, glowing glass's own light, which goes past it, into the leftover light too.
        glass.push_back(use(output, Usage::ComputeReadWrite));
        if (resources.glassLeftover.index != graph::BufferRef{}.index) {
            glass.push_back(use(resources.glassLeftover, Usage::ComputeReadWrite));
        }
        const auto arguments = [&] {
            graph.addPass("glass arguments", {use(resources.glassList, Usage::ComputeReadWrite)},
                          [this, params](graph::PassContext& context) -> Result<> {
                              return context.commands().dispatch(m_glassArguments, params(context), 1);
                          });
        };
        std::vector<graph::Access> coat = glass; // what both passes' paths read, and the layer they write
        if (resources.glassHits.index != graph::BufferRef{}.index) {
            arguments();
            glass.push_back(use(resources.glassHits, Usage::ComputeRead));
            glass.push_back(use(resources.glassPixels, Usage::ComputeRead));
            glass.push_back(use(resources.glassList, Usage::IndirectRead));
            glass.push_back(use(resources.glassList, Usage::ComputeRead));
            // Every branch ends in the radiance cache: the variant without the paths (passes.Indirect's tracePaths).
            const rhi::PipelineHandle glassPipeline =
                (resources.cache && settings.cacheTermination && !settings.glassFrontPath ? m_glassReflectionsCached
                                                                                          : m_glassReflections)
                    .pick(layers);
            graph.addPass("glass reflections", std::move(glass),
                          [glassPipeline, params, list = resources.glassList](graph::PassContext& context) -> Result<> {
                              return context.commands().dispatchIndirect(glassPipeline, params(context),
                                                                         context.buffer(list), 0);
                          });
        }
        if (resources.glassHits.index != graph::BufferRef{}.index && resources.cache && glassFrontGathered(settings)) {
            if (layer) {
                front.push_back(use(resources.glassLayer, Usage::ComputeReadWrite));
            }
            front.push_back(use(output, Usage::ComputeReadWrite));
            if (resources.glassLeftover.index != graph::BufferRef{}.index) {
                front.push_back(use(resources.glassLeftover, Usage::ComputeReadWrite));
            }
            front.push_back(use(resources.glassHits, Usage::ComputeRead));
            front.push_back(use(resources.glassPixels, Usage::ComputeRead));
            front.push_back(use(resources.glassList, Usage::IndirectRead));
            front.push_back(use(resources.glassList, Usage::ComputeRead));
            graph.addPass("glass front light", std::move(front),
                          [pipeline = m_glassFrontLight.pick(layers), params,
                           list = resources.glassList](graph::PassContext& context) -> Result<> {
                              return context.commands().dispatchIndirect(pipeline, params(context),
                                                                         context.buffer(list), 0);
                          });
        }
        if (resources.coatLayer) {
            // Smooth clear coats' reflections, in the same layer: their pixels join the list for its history.
            coat.push_back(use(resources.glassPixels, Usage::ComputeWrite));
            coat.push_back(use(resources.glassList, Usage::ComputeReadWrite));
            const LayeredPipeline& coatPipeline =
                resources.cache && glassFrontGathered(settings) ? m_coatReflectionsGathered : m_coatReflections;
            graph.addPass("coat reflections", std::move(coat),
                          [pipeline = coatPipeline.pick(layers), params,
                           extent = frame.extent](graph::PassContext& context) -> Result<> {
                              return context.commands().dispatch(pipeline, params(context), groupCount(extent.width),
                                                                 groupCount(extent.height));
                          });
            arguments();
        }
        if (layer) {
            std::vector<graph::Access> history = scene.reads;
            const bool filtered = resources.glassFilter.index != graph::BufferRef{}.index;
            history.push_back(use(resources.glassLayer, Usage::ComputeRead));
            // The curved faces' clip checks its taps are glass this frame (decision 0224).
            history.push_back(use(resources.hits.current, Usage::ComputeRead));
            useReplacements(history, resources);
            if (filtered) {
                history.push_back(use(resources.glassFilter, Usage::ComputeWrite));
            }
            history.push_back(use(resources.glassFaces.current, Usage::ComputeRead));
            if (resources.glassKeys.index != graph::BufferRef{}.index) {
                history.push_back(use(resources.glassKeys, Usage::ComputeRead));
            }
            history.push_back(use(resources.glassHistory.current, Usage::ComputeWrite));
            if (resources.glassHistory.previousValid && resources.glassFaces.previousValid) {
                history.push_back(use(resources.glassFaces.previous, Usage::ComputeRead));
                history.push_back(use(resources.glassHistory.previous, Usage::ComputeRead));
            }
            history.push_back(use(resources.glassPixels, Usage::ComputeRead));
            history.push_back(use(resources.glassList, Usage::IndirectRead));
            history.push_back(use(resources.glassList, Usage::ComputeRead));
            if (!filtered) {
                history.push_back(use(output, Usage::ComputeReadWrite));
                if (resources.glassLeftover.index != graph::BufferRef{}.index) {
                    history.push_back(use(resources.glassLeftover, Usage::ComputeReadWrite));
                }
            }
            graph.addPass("glass layer history", std::move(history),
                          [this, params, list = resources.glassList](graph::PassContext& context) -> Result<> {
                              return context.commands().dispatchIndirect(m_glassLayerHistory, params(context),
                                                                         context.buffer(list), 0);
                          });
            // The layer's spatial filter (stage 2): its steps ping-pong between the layer and the filter's image.
            const uint32_t steps = filtered ? settings.glassLayerFilterSteps : 0;
            for (uint32_t step = 0; step < steps; ++step) {
                const bool even = step % 2 == 0;
                const bool last = step + 1 == steps;
                // Both images are one buffer's halves, so a step reads and writes it.
                std::vector<graph::Access> filter = {use(resources.glassFilter, Usage::ComputeReadWrite),
                                                     use(resources.glassHistory.current, Usage::ComputeRead)};
                if (last) {
                    filter.push_back(use(output, Usage::ComputeReadWrite));
                    if (resources.glassLeftover.index != graph::BufferRef{}.index) {
                        filter.push_back(use(resources.glassLeftover, Usage::ComputeReadWrite));
                    }
                }
                graph.addPass(
                    "glass layer filter", std::move(filter),
                    [this, params, extent = frame.extent, images = resources.glassFilter, even, step,
                     last](graph::PassContext& context) -> Result<> {
                        shared::RestirParams stepParams = params(context);
                        const uint64_t first = context.buffer(images).address;
                        const uint64_t second = first + (uint64_t{extent.width} * extent.height * 2 * sizeof(uint32_t));
                        stepParams.glassFilterStride = 1U << step;
                        stepParams.glassFilterIn = even ? first : second;
                        stepParams.glassFilterOut = even ? second : first;
                        stepParams.glassFilterLast = last ? 1U : 0U;
                        return context.commands().dispatch(m_glassLayerFilter, stepParams, groupCount(extent.width, 8),
                                                           groupCount(extent.height, 8));
                    });
            }
        }
    }
}

// passes.LobeFilter's arguments entry point writes one entry a thread, in one group of 16.
static_assert(VCPT_LOBE_ARGUMENTS <= 16);

void RealtimeFrame::declareLobeFilter(graph::RenderGraph& graph, const SceneFrame& frame,
                                      const RealtimeSettings& settings, const RealtimeFrameResources& resources,
                                      graph::ImageRef lit) const {
    const bool filter = resources.lobe.index != graph::ImageRef{}.index;
    const uint32_t levels = resources.lobeLevels;
    const std::array<graph::ImageRef, VCPT_LOBE_MAX_LEVELS + 1> pyramid = resources.lobePyramid;
    const auto moments = resources.momentPyramids;
    const bool guided = filter && resources.facets.index != graph::ImageRef{}.index;
    // Every pass's parameters but the slots each fills in.
    const auto params = [hits = resources.hits.current, replacements = resources.replacements, lit,
                         nearMirrors = resources.nearMirrors, lobe = resources.lobe, base = pyramid[0],
                         facets = resources.facets, moments, levels, filter, guided, extent = frame.extent,
                         flags = (settings.replacementGlow ? VCPT_LOBE_GLOW : 0U) | (filter ? VCPT_LOBE_FILTER : 0U) |
                                 (guided ? VCPT_LOBE_FACETS : 0U) |
                                 (settings.lobeFilterFoldBound ? VCPT_LOBE_FOLD_BOUND : 0U),
                         maxStretch = std::max(settings.lobeFilterMaxStretch, 1.0F)](graph::PassContext& context) {
        shared::LobeFilterParams result{
            .hits = context.buffer(hits).address,
            .replacements = context.buffer(replacements).address,
            .size = {extent.width, extent.height},
            .lit = context.image(lit).storageSlot,
            .flags = flags,
            .levels = levels,
            .maxStretch = maxStretch,
            .minWeight = kLobeMinWeight,
        };
        // The near-mirror words: the frame's for the arguments pass, the tiles' for prepare and the filter.
        if (nearMirrors.index != graph::BufferRef{}.index) {
            result.nearMirrors = context.buffer(nearMirrors).address;
        }
        if (filter) {
            result.lobe = context.image(lobe).storageSlot;
            result.base = context.image(base).storageSlot;
        }
        if (guided) {
            result.facets = context.image(facets).storageSlot;
            result.momentBase = {.x = context.image(moments[0][0]).storageSlot,
                                 .y = context.image(moments[1][0]).storageSlot,
                                 .z = context.image(moments[2][0]).storageSlot};
        }
        return result;
    };
    // Each pass's dispatch: indirect where the primary rays flag near-mirrors (entry `entry` of the arguments the
    // arguments pass writes: prepare 0, the downsample to level k at k, the filter at levels + 1), else direct.
    const graph::BufferRef arguments = resources.lobeArguments;
    const bool indirect = arguments.index != graph::BufferRef{}.index;
    const auto dispatch = [arguments, indirect](graph::PassContext& context, rhi::PipelineHandle pipeline,
                                                const shared::LobeFilterParams& stepParams, uint32_t entry,
                                                VkExtent2D extent) -> Result<> {
        if (indirect) {
            return context.commands().dispatchIndirect(pipeline, stepParams, context.buffer(arguments),
                                                       uint64_t{entry} * 3 * sizeof(uint32_t));
        }
        return context.commands().dispatch(pipeline, stepParams, groupCount(extent.width), groupCount(extent.height));
    };
    if (indirect) {
        graph.addPass("lobe filter arguments",
                      {use(resources.nearMirrors, Usage::ComputeRead), use(arguments, Usage::ComputeWrite)},
                      [this, params, flag = resources.nearMirrors, arguments](graph::PassContext& context) -> Result<> {
                          shared::LobeFilterParams stepParams = params(context);
                          stepParams.nearMirrors = context.buffer(flag).address;
                          stepParams.arguments = context.buffer(arguments).address;
                          return context.commands().dispatch(m_lobeArguments, stepParams, 1);
                      });
    }
    std::vector<graph::Access> prepare = {use(resources.hits.current, Usage::ComputeRead),
                                          use(resources.replacements, Usage::ComputeRead),
                                          use(lit, filter ? Usage::ComputeRead : Usage::ComputeReadWrite)};
    if (indirect) {
        prepare.push_back(use(arguments, Usage::IndirectRead));
        prepare.push_back(use(resources.nearMirrors, Usage::ComputeRead));
    }
    if (filter) {
        prepare.push_back(use(pyramid[0], Usage::ComputeWrite));
        prepare.push_back(use(resources.lobe, Usage::ComputeRead)); // the mask
    }
    if (guided) {
        prepare.push_back(use(resources.facets, Usage::ComputeRead));
        for (const auto& moment : moments) {
            prepare.push_back(use(moment[0], Usage::ComputeWrite));
        }
    }
    graph.addPass("lobe filter prepare", std::move(prepare),
                  [this, params, dispatch, extent = frame.extent](graph::PassContext& context) -> Result<> {
                      return dispatch(context, m_lobePrepare, params(context), 0, extent);
                  });
    if (!filter) {
        return;
    }
    VkExtent2D extent = frame.extent;
    for (uint32_t level = 1; level <= levels; ++level) {
        extent = {.width = (extent.width + 1) / 2, .height = (extent.height + 1) / 2};
        std::vector<graph::Access> downsample = {use(pyramid.at(level - 1), Usage::ComputeSampled),
                                                 use(pyramid.at(level), Usage::ComputeWrite)};
        if (indirect) {
            downsample.push_back(use(arguments, Usage::IndirectRead));
        }
        if (guided) {
            for (const auto& moment : moments) {
                downsample.push_back(use(moment.at(level - 1), Usage::ComputeSampled));
                downsample.push_back(use(moment.at(level), Usage::ComputeWrite));
            }
        }
        graph.addPass("lobe filter downsample", std::move(downsample),
                      [this, params, dispatch, source = pyramid.at(level - 1), target = pyramid.at(level), moments,
                       guided, level, extent](graph::PassContext& context) -> Result<> {
                          shared::LobeFilterParams stepParams = params(context);
                          stepParams.source = context.image(source).sampledSlot;
                          stepParams.target = context.image(target).storageSlot;
                          if (guided) {
                              stepParams.momentSource = {.x = context.image(moments[0].at(level - 1)).sampledSlot,
                                                         .y = context.image(moments[1].at(level - 1)).sampledSlot,
                                                         .z = context.image(moments[2].at(level - 1)).sampledSlot};
                              stepParams.momentTarget = {.x = context.image(moments[0].at(level)).storageSlot,
                                                         .y = context.image(moments[1].at(level)).storageSlot,
                                                         .z = context.image(moments[2].at(level)).storageSlot};
                          }
                          stepParams.targetSize = {.x = extent.width, .y = extent.height};
                          return dispatch(context, m_lobeDownsample, stepParams, level, extent);
                      });
    }
    std::vector<graph::Access> apply = {use(resources.hits.current, Usage::ComputeRead),
                                        use(resources.lobe, Usage::ComputeRead), use(pyramid[0], Usage::ComputeRead),
                                        use(lit, Usage::ComputeWrite)};
    for (uint32_t level = 1; level <= levels; ++level) {
        apply.push_back(use(pyramid.at(level), Usage::ComputeSampled));
    }
    if (indirect) {
        apply.push_back(use(arguments, Usage::IndirectRead));
        apply.push_back(use(resources.nearMirrors, Usage::ComputeRead));
    }
    if (guided) {
        apply.push_back(use(resources.facets, Usage::ComputeRead));
        for (const auto& moment : moments) {
            for (uint32_t level = 1; level <= levels; ++level) {
                apply.push_back(use(moment.at(level), Usage::ComputeSampled));
            }
        }
    }
    graph.addPass("lobe filter", std::move(apply),
                  [this, params, dispatch, pyramid, moments, guided, levels,
                   extent = frame.extent](graph::PassContext& context) -> Result<> {
                      shared::LobeFilterParams stepParams = params(context);
                      std::array<uint32_t, 12> slots{};
                      std::array<uint32_t, 32> momentSlots{};
                      for (uint32_t level = 1; level <= levels; ++level) {
                          slots.at(level - 1) = context.image(pyramid.at(level)).sampledSlot;
                          for (uint32_t axis = 0; axis < 3 && guided; ++axis) {
                              momentSlots.at((axis * VCPT_LOBE_MAX_LEVELS) + level - 1) =
                                  context.image(moments.at(axis).at(level)).sampledSlot;
                          }
                      }
                      stepParams.pyramidLow = {.x = slots[0], .y = slots[1], .z = slots[2], .w = slots[3]};
                      stepParams.pyramidMid = {.x = slots[4], .y = slots[5], .z = slots[6], .w = slots[7]};
                      stepParams.pyramidHigh = {.x = slots[8], .y = slots[9], .z = slots[10], .w = slots[11]};
                      const std::span<uint4> momentParams(stepParams.moments);
                      for (size_t i = 0; i < momentParams.size(); ++i) {
                          momentParams[i] = {.x = momentSlots.at(4 * i),
                                             .y = momentSlots.at((4 * i) + 1),
                                             .z = momentSlots.at((4 * i) + 2),
                                             .w = momentSlots.at((4 * i) + 3)};
                      }
                      return dispatch(context, m_lobeFilter, stepParams, levels + 1, extent);
                  });
}

void RealtimeFrame::declareResolve(graph::RenderGraph& graph, const SceneFrame& frame, const RealtimeSettings& settings,
                                   const RealtimeFrameResources& resources) const {
    const graph::HistoryImage& history = resources.resolveHistory;
    // Still-scene accumulation (decisions 0088, 0094 and 0132): every still frame goes without the Karis weights; the
    // growing cap waits until resolveStillDelay frames have passed since the scene last changed or the history
    // restarted, so the frames after a change (a light switched, a cold start) blend as moving ones while the resolve's
    // input converges to the new state, and skipping clipping until resolveStillClipDelay frames (decision 0162), so
    // the history follows the change itself. A camera that stops starts both at once: the input is warm.
    const bool still = settings.resolveStillAccumulation && frame.still();
    const bool settled = still && frame.unchangedSceneFrames > settings.resolveStillDelay;
    const bool clipSettled = still && frame.unchangedSceneFrames > settings.resolveStillClipDelay; // decision 0162
    graph.addPass(
        "final resolve",
        {use(resources.hits.current, Usage::ComputeRead), use(resources.reprojection, Usage::ComputeRead),
         use(resources.motion, Usage::ComputeRead), use(resources.remodulated, Usage::ComputeRead),
         use(history.previous, Usage::ComputeRead), use(history.current, Usage::ComputeWrite)},
        [this, hits = resources.hits.current, reprojection = resources.reprojection, motion = resources.motion,
         input = resources.remodulated, history, extent = frame.extent,
         previousValid = history.previousValid && frame.historyValid,
         // Settled still frames skip clipping: nothing moved, so the history can't be stale, and a box from the
         // jittered 3 x 3 neighborhood cuts back any sub-pixel feature the jitter missed this frame. Still frames skip
         // the Karis weights (decision 0094): under the growing cap the history would converge to the weighted mean,
         // darker than the box-filtered one (light_groups' still view -12%), and a history weighted through the delay
         // carries that into the growing cap (-2.5% after 64 frames).
         flags = (settings.resolveClip && !clipSettled ? VCPT_RESOLVE_CLIP : 0U) |
                 (settings.resolveKarisWeights && !still ? VCPT_RESOLVE_KARIS : 0U) |
                 (settings.resolveClosestDepth ? VCPT_RESOLVE_CLOSEST_DEPTH : 0U) |
                 (settings.resolveCatmullRom ? VCPT_RESOLVE_CATMULL_ROM : 0U) |
                 (settings.resolveNeighborhoodValidity ? VCPT_RESOLVE_NEIGHBORHOOD_VALIDITY : 0U) |
                 (settings.resolveEdgeHistory ? VCPT_RESOLVE_EDGE_HISTORY : 0U) |
                 // Every still frame keeps every pixel's history in place, from the first: nothing moved, and the
                 // jitter alone made crease pixels through curved near-mirrors fail the shared reprojection each frame.
                 (still ? VCPT_RESOLVE_STILL_HISTORY : 0U) |
                 (settings.resolveReplacedSearch ? VCPT_RESOLVE_REPLACED_SEARCH : 0U) |
                 (settings.resolveReplacedBox ? VCPT_RESOLVE_REPLACED_BOX : 0U) |
                 (settings.resolveCurvedCorrection ? VCPT_RESOLVE_CURVED_CORRECTION : 0U) |
                 (settings.resolveReactive ? VCPT_RESOLVE_REACTIVE : 0U) |
                 (settings.resolveReactiveOwnMotion ? VCPT_RESOLVE_REACTIVE_OWN_MOTION : 0U),
         historyCap = settled ? VCPT_STILL_HISTORY : std::max(settings.resolveHistoryCap, 1U),
         clipGamma = std::max(settings.resolveClipGamma, 0.0F), exposure = exposureFromEv100(settings.ev100),
         motionPixels = std::max(settings.resolveMotionPixels, 0.0F),
         motionShare = std::clamp(settings.resolveMotionShare, 0.0F, 1.0F)](graph::PassContext& context) -> Result<> {
            const shared::ResolveParams params{
                .hits = context.buffer(hits).address,
                .reprojection = context.buffer(reprojection).address,
                .size = {extent.width, extent.height},
                .input = context.image(input).storageSlot,
                .motion = context.image(motion).storageSlot,
                .previousHistory = context.image(history.previous).storageSlot,
                .history = context.image(history.current).storageSlot,
                .historyValid = previousValid ? 1U : 0U,
                .flags = flags,
                .historyCap = historyCap,
                .clipGamma = clipGamma,
                .exposure = exposure,
                .motionPixels = motionPixels,
                .motionShare = motionShare,
            };
            return context.commands().dispatch(m_finalResolve, params, groupCount(extent.width),
                                               groupCount(extent.height));
        });
}

namespace {

// The dispersion pass's accesses, with the glass's leftover light where it is kept.
std::vector<graph::Access> leftoverAccesses(const scene::SceneBindings& scene, const RealtimeFrameResources& resources,
                                            const std::vector<graph::Access>& own) {
    std::vector<graph::Access> accesses = scene.reads; // the emission textures
    accesses.insert(accesses.end(), own.begin(), own.end());
    if (resources.glassLeftover.index != graph::BufferRef{}.index) {
        accesses.push_back(use(resources.glassLeftover, Usage::ComputeRead));
    }
    return accesses;
}

} // namespace

void RealtimeFrame::declareDispersion(graph::RenderGraph& graph, const scene::SceneBindings& scene,
                                      const SceneFrame& frame, const RealtimeSettings& settings,
                                      const RealtimeFrameResources& resources, graph::ImageRef lit) const {
    const auto params = [geometries = scene.geometries, instances = scene.instances, materials = scene.materials,
                         lightGroups = scene.lightGroups, replacements = resources.replacements,
                         hits = resources.hits.current, bands = resources.dispersion, lit, output = resources.dispersed,
                         extent = frame.extent, leftover = resources.glassLeftover,
                         maxOffset = std::max(settings.dispersionMaxOffset, 0.0F),
                         frameIndex = frame.frameIndex](graph::PassContext& context) {
        return shared::DispersionParams{
            .geometries = geometries,
            .instances = instances,
            .materials = materials,
            .lightGroups = lightGroups,
            .replacements = context.buffer(replacements).address,
            .hits = context.buffer(hits).address,
            .dispersion = context.buffer(bands).address,
            .size = {extent.width, extent.height},
            .input = context.image(lit).storageSlot,
            .output = context.image(output).storageSlot,
            .maxOffset = maxOffset,
            .tileStamp = frameIndex + 1,
            .leftover = leftover.index != graph::BufferRef{}.index ? context.buffer(leftover).address : uint64_t{0},
        };
    };
    graph.addPass("dispersion",
                  leftoverAccesses(scene, resources,
                                   {use(resources.hits.current, Usage::ComputeRead),
                                    use(resources.replacements, Usage::ComputeRead),
                                    use(resources.dispersion, Usage::ComputeRead), use(lit, Usage::ComputeRead),
                                    use(resources.dispersed, Usage::ComputeWrite)}),
                  [this, params, extent = frame.extent](graph::PassContext& context) -> Result<> {
                      return context.commands().dispatch(m_dispersion, params(context), groupCount(extent.width),
                                                         groupCount(extent.height));
                  });
    graph.addPass("dispersion write back",
                  {use(resources.dispersion, Usage::ComputeRead), use(resources.dispersed, Usage::ComputeRead),
                   use(lit, Usage::ComputeReadWrite)},
                  [this, params, extent = frame.extent](graph::PassContext& context) -> Result<> {
                      return context.commands().dispatch(m_dispersionWriteBack, params(context),
                                                         groupCount(extent.width), groupCount(extent.height));
                  });
}

void RealtimeFrame::declareReprojection(graph::RenderGraph& graph, const scene::SceneBindings& scene,
                                        const SceneFrame& frame, const graph::HistoryBuffer& hits,
                                        graph::BufferRef replacements, graph::ImageRef motion,
                                        graph::BufferRef reprojection, bool footprintQuality, bool curvedSearch) const {
    const bool replaced = replacements.index != graph::BufferRef{}.index;
    std::vector<graph::Access> accesses = scene.reads;
    accesses.push_back(use(hits.current, Usage::ComputeRead));
    if (replaced) {
        accesses.push_back(use(replacements, Usage::ComputeRead));
    }
    accesses.push_back(use(hits.previous, Usage::ComputeRead));
    // The curved mirrors' search rewrites the motion it refines.
    accesses.push_back(use(motion, curvedSearch && replaced ? Usage::ComputeReadWrite : Usage::ComputeRead));
    accesses.push_back(use(reprojection, Usage::ComputeWrite));
    graph.addPass("reprojection", std::move(accesses),
                  [this, geometries = scene.geometries, instances = scene.instances,
                   instanceRemap = scene.instanceRemap, instanceRemapCount = scene.instanceRemapCount, frame, hits,
                   motion, reprojection, footprintQuality, replacements, replaced, curvedSearch,
                   previousValid = hits.previousValid && frame.historyValid](graph::PassContext& context) -> Result<> {
                      const shared::ReprojectionParams params{
                          .geometries = geometries,
                          .instances = instances,
                          .hits = context.buffer(hits.current).address,
                          .previousHits = context.buffer(hits.previous).address,
                          .instanceRemap = instanceRemap,
                          .reprojection = context.buffer(reprojection).address,
                          .previousViewToWorld = frame.previousCamera.viewToWorld,
                          .size = {frame.extent.width, frame.extent.height},
                          .previousTanHalfFovY = std::tan(0.5F * frame.previousCamera.verticalFov),
                          .previousValid = previousValid ? 1U : 0U,
                          .motion = context.image(motion).storageSlot,
                          .instanceRemapCount = instanceRemapCount,
                          .cameraPosition = {frame.camera.viewToWorld[0].w, frame.camera.viewToWorld[1].w,
                                             frame.camera.viewToWorld[2].w},
                          .footprintQuality = footprintQuality ? 1U : 0U,
                          .replacements = replaced ? context.buffer(replacements).address : uint64_t{0},
                          .curvedSearch = curvedSearch && replaced ? 1U : 0U,
                          .pad0 = 0,
                      };
                      return context.commands().dispatch(m_reprojection, params, groupCount(frame.extent.width),
                                                         groupCount(frame.extent.height));
                  });
}

} // namespace vcpt::renderer
