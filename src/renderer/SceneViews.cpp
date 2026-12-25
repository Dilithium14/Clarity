#include "renderer/SceneViews.h"

#include "renderer/BsdfTables.h"
#include "rhi/CommandList.h"
#include "shared/ScenePasses.h"

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

namespace vcpt::renderer {

namespace {

using graph::Usage;

constexpr uint32_t kGroupSize = 8;
// The projection's near plane. With an infinite reversed-z projection it only scales depth, which motion vectors
// never use.
constexpr float kNearPlane = 0.01F;

static_assert(static_cast<uint32_t>(DebugView::Albedo) == VCPT_VIEW_ALBEDO);
static_assert(static_cast<uint32_t>(DebugView::ShadingNormal) == VCPT_VIEW_SHADING_NORMAL);
static_assert(static_cast<uint32_t>(DebugView::GeometricNormal) == VCPT_VIEW_GEOMETRIC_NORMAL);
static_assert(static_cast<uint32_t>(DebugView::Depth) == VCPT_VIEW_DEPTH);
static_assert(static_cast<uint32_t>(DebugView::InstanceId) == VCPT_VIEW_INSTANCE_ID);
static_assert(static_cast<uint32_t>(DebugView::PrimitiveId) == VCPT_VIEW_PRIMITIVE_ID);
static_assert(static_cast<uint32_t>(DebugView::MaterialId) == VCPT_VIEW_MATERIAL_ID);
static_assert(static_cast<uint32_t>(DebugView::Barycentrics) == VCPT_VIEW_BARYCENTRICS);
static_assert(static_cast<uint32_t>(DebugView::TextureLod) == VCPT_VIEW_TEXTURE_LOD);
static_assert(static_cast<uint32_t>(DebugView::Emission) == VCPT_VIEW_EMISSION);
static_assert(static_cast<uint32_t>(DebugView::MotionVectors) == VCPT_VIEW_MOTION_VECTORS);
static_assert(static_cast<uint32_t>(DebugView::MotionHeatmap) == VCPT_VIEW_MOTION_HEATMAP);
static_assert(kDebugViewNames.size() == VCPT_VIEW_COUNT);

uint32_t groupCount(uint32_t size) {
    return (size + kGroupSize - 1) / kGroupSize;
}

// What the record functions need from the scene: addresses only, cheap to capture.
struct SceneAddresses {
    VkDeviceAddress tlas = 0;
    VkDeviceAddress geometries = 0;
    VkDeviceAddress instances = 0;
    VkDeviceAddress materials = 0;
    VkDeviceAddress lightGroups = 0;
    VkDeviceAddress instanceRemap = 0;
    uint32_t instanceRemapCount = 0;
};

SceneAddresses addressesOf(const scene::SceneBindings& scene) {
    return {.tlas = scene.tlas,
            .geometries = scene.geometries,
            .instances = scene.instances,
            .materials = scene.materials,
            .lightGroups = scene.lightGroups,
            .instanceRemap = scene.instanceRemap,
            .instanceRemapCount = scene.instanceRemapCount};
}

std::vector<graph::Access> withScene(const scene::SceneBindings& scene, std::initializer_list<graph::Access> own) {
    std::vector<graph::Access> accesses = scene.reads;
    accesses.insert(accesses.end(), own);
    return accesses;
}

// The radical inverse of `index` in `base`: its digits mirrored about the radix point.
float radicalInverse(uint32_t index, uint32_t base) {
    float result = 0.0F;
    float digitWeight = 1.0F / static_cast<float>(base);
    for (; index > 0; index /= base) {
        result += static_cast<float>(index % base) * digitWeight;
        digitWeight /= static_cast<float>(base);
    }
    return result;
}

} // namespace

float2 haltonJitter(uint32_t frameIndex) {
    const uint32_t point = (frameIndex % kJitterPhases) + 1;
    return {radicalInverse(point, 2), radicalInverse(point, 3)};
}

float exposureFromEv100(float ev100) {
    return kNitsPerRadianceUnit / (1.2F * std::exp2(ev100));
}

float4x4 viewProjection(const Camera& camera, VkExtent2D extent) {
    const float aspect = static_cast<float>(extent.width) / static_cast<float>(std::max(extent.height, 1U));
    // A camera transform is rigid, so it always has an inverse; identity keeps a broken one from producing NaNs.
    const float3x4 worldToView = inverseAffine(camera.viewToWorld).value_or(identity<3, 4>());
    return mul(perspective(camera.verticalFov, aspect, kNearPlane), toFloat4x4(worldToView));
}

Result<SceneViews> SceneViews::create(rhi::PipelineLibrary& pipelines) {
    SceneViews views;
    auto primaryRays = pipelines.createCompute({.name = "primary rays", .shader = {.module = "passes.PrimaryRays"}});
    if (!primaryRays) {
        return std::unexpected(primaryRays.error());
    }
    auto primaryRaysGlass = pipelines.createCompute(
        {.name = "primary rays", .shader = {.module = "passes.PrimaryRays", .entryPoint = "withGlass"}});
    if (!primaryRaysGlass) {
        return std::unexpected(primaryRaysGlass.error());
    }
    auto debugView = pipelines.createCompute({.name = "debug view", .shader = {.module = "passes.DebugView"}});
    if (!debugView) {
        return std::unexpected(debugView.error());
    }
    auto motionHeatmap =
        pipelines.createCompute({.name = "motion heatmap", .shader = {.module = "passes.MotionHeatmap"}});
    if (!motionHeatmap) {
        return std::unexpected(motionHeatmap.error());
    }
    views.m_primaryRays = *primaryRays;
    views.m_primaryRaysGlass = *primaryRaysGlass;
    views.m_debugView = *debugView;
    views.m_motionHeatmap = *motionHeatmap;
    return views;
}

rhi::BufferDesc SceneViews::hitBufferDesc(VkExtent2D extent) {
    return {
        .name = "primary hits",
        .size = uint64_t{extent.width} * extent.height * sizeof(uint4),
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT, // copied out by tests
    };
}

rhi::BufferDesc SceneViews::replacementBufferDesc(VkExtent2D extent) {
    return {
        .name = "primary surface replacements",
        .size = uint64_t{extent.width} * extent.height * 2 * sizeof(uint4),
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT, // copied out by tests
    };
}

rhi::ImageDesc SceneViews::motionImageDesc(VkExtent2D extent) {
    return {
        .name = "motion vectors",
        .format = VK_FORMAT_R16G16B16A16_SFLOAT,
        .extent = extent,
        .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, // copied out by tests
    };
}

rhi::ImageDesc SceneViews::heatmapSourceDesc(VkExtent2D extent) {
    return {
        .name = "heatmap source",
        .format = VK_FORMAT_R16G16B16A16_SFLOAT,
        .extent = extent,
        .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
    };
}

SceneFrameResources SceneViews::declareFrame(graph::RenderGraph& graph, const scene::SceneBindings& scene,
                                             const SceneFrame& frame, const DebugViewSettings& settings,
                                             graph::ImageRef output) const {
    SceneFrameResources resources{
        .hits = graph.historyBuffer(hitBufferDesc(frame.extent)),
        .motion = graph.createImage(motionImageDesc(frame.extent)),
    };
    MirrorReplacement replacement;
    if (settings.primarySurfaceReplacement) {
        // A history buffer: no debug view reads the records, and a transient nothing reads is a graph error.
        resources.replacements = graph.historyBuffer(replacementBufferDesc(frame.extent)).current;
        // Glass's IOR clamped into the BSDF tables' range as the tables are generated (decision 0015), which the debug
        // views don't bind.
        replacement = {.records = resources.replacements,
                       .mirrors = kReplacementMirrors,
                       .flags = (settings.curvedMirrorMotion ? 0U : VCPT_REPLACE_FLAT_MOTION) |
                                (settings.glassReplacement ? VCPT_REPLACE_GLASS : 0U),
                       .glassEtaMin = BsdfTableAxes{}.etaMin,
                       .glassEtaMax = BsdfTableAxes{}.etaMax};
    }
    declarePrimaryRays(graph, scene, frame, resources.hits.current, resources.motion, true, replacement);
    if (settings.view == DebugView::MotionHeatmap) {
        const graph::HistoryImage source = graph.historyImage(heatmapSourceDesc(frame.extent));
        DebugViewSettings albedo = settings;
        albedo.view = DebugView::Albedo;
        declareDebugView(graph, scene, frame.camera, frame.extent, resources.hits.current, resources.motion,
                         source.current, albedo);
        declareMotionHeatmap(graph, scene, frame, resources.hits, resources.motion, source, output);
    } else {
        declareDebugView(graph, scene, frame.camera, frame.extent, resources.hits.current, resources.motion, output,
                         settings);
    }
    return resources;
}

void SceneViews::declarePrimaryRays(graph::RenderGraph& graph, const scene::SceneBindings& scene,
                                    const SceneFrame& frame, graph::BufferRef hits, graph::ImageRef motion,
                                    bool textureFiltering, const MirrorReplacement& replacement) const {
    std::vector<graph::Access> accesses =
        withScene(scene, {use(hits, Usage::ComputeWrite), use(motion, Usage::ComputeWrite)});
    const bool lobe = replacement.mirrors > 0 && (replacement.flags & VCPT_REPLACE_LOBE) != 0;
    const bool facets = replacement.mirrors > 0 && (replacement.flags & VCPT_REPLACE_FACETS) != 0;
    if (replacement.mirrors > 0) {
        accesses.push_back(use(replacement.records, Usage::ComputeWrite));
    }
    if (lobe) {
        accesses.push_back(use(replacement.lobe, Usage::ComputeWrite));
    }
    if (facets) {
        accesses.push_back(use(replacement.facets, Usage::ComputeWrite));
    }
    const bool glassHits = replacement.mirrors > 0 && replacement.glassHits.index != graph::BufferRef{}.index;
    if (glassHits) {
        accesses.push_back(use(replacement.glassHits, Usage::ComputeWrite)); // glass-replaced pixels only
        accesses.push_back(use(replacement.glassList, Usage::ComputeReadWrite));
        accesses.push_back(use(replacement.glassPixels, Usage::ComputeWrite));
    }
    const bool dispersion = replacement.mirrors > 0 && replacement.dispersion.index != graph::BufferRef{}.index;
    if (dispersion) {
        accesses.push_back(use(replacement.dispersion, Usage::ComputeWrite));
    }
    // The chain through glass only where some material is glass, solid or thin (passes.PrimaryRays' withGlass).
    const rhi::PipelineHandle pipeline =
        (scene.glass || scene.thinGlass) && (replacement.flags & VCPT_REPLACE_GLASS) != 0 ? m_primaryRaysGlass
                                                                                          : m_primaryRays;
    // Set by some pixels only, over the caller's clear.
    const bool nearMirrors = replacement.mirrors > 0 && replacement.nearMirrors.index != graph::BufferRef{}.index;
    if (nearMirrors) {
        accesses.push_back(use(replacement.nearMirrors, Usage::ComputeReadWrite));
    }
    graph.addPass("primary rays", std::move(accesses),
                  [scene = addressesOf(scene), frame, hits, motion, textureFiltering, replacement, lobe, facets,
                   nearMirrors, glassHits, dispersion, pipeline](graph::PassContext& context) -> Result<> {
                      const shared::PrimaryRaysParams params{
                          .tlas = scene.tlas,
                          .geometries = scene.geometries,
                          .instances = scene.instances,
                          .materials = scene.materials,
                          .hits = context.buffer(hits).address,
                          .viewToWorld = frame.camera.viewToWorld,
                          .previousViewProjection = viewProjection(frame.previousCamera, frame.extent),
                          .viewProjection = viewProjection(frame.camera, frame.extent),
                          .size = {frame.extent.width, frame.extent.height},
                          .tanHalfFovY = std::tan(0.5F * frame.camera.verticalFov),
                          .pixelSpread =
                              textureFiltering ? pixelSpreadAngle(frame.camera.verticalFov, frame.extent.height) : 0.0F,
                          .frameIndex = frame.frameIndex,
                          .motion = context.image(motion).storageSlot,
                          .jitter = frame.jitter,
                          .replacements =
                              replacement.mirrors > 0 ? context.buffer(replacement.records).address : uint64_t{0},
                          .replaceMirrors = replacement.mirrors,
                          .replaceMaxAlpha = replacement.maxAlpha,
                          .lightGroups = scene.lightGroups,
                          .replaceFlags = replacement.mirrors > 0 ? replacement.flags : 0U,
                          .lobe = lobe ? context.image(replacement.lobe).storageSlot : 0U,
                          .facets = facets ? context.image(replacement.facets).storageSlot : 0U,
                          .glassEtaMin = replacement.glassEtaMin,
                          .nearMirrors = nearMirrors ? context.buffer(replacement.nearMirrors).address : uint64_t{0},
                          .glassEtaMax = replacement.glassEtaMax,
                          .dispersionJitter = replacement.dispersionJitter,
                          .glassHits = glassHits ? context.buffer(replacement.glassHits).address : uint64_t{0},
                          .glassList = glassHits ? context.buffer(replacement.glassList).address : uint64_t{0},
                          .glassPixels = glassHits ? context.buffer(replacement.glassPixels).address : uint64_t{0},
                          .dispersion = dispersion ? context.buffer(replacement.dispersion).address : uint64_t{0},
                          .pixelLobe = replacement.pixelLobe,
                          .glowMaxSide = replacement.glowMaxSide,
                      };
                      return context.commands().dispatch(pipeline, params, groupCount(frame.extent.width),
                                                         groupCount(frame.extent.height));
                  });
}

void SceneViews::declareDebugView(graph::RenderGraph& graph, const scene::SceneBindings& scene, const Camera& camera,
                                  VkExtent2D extent, graph::BufferRef hits, graph::ImageRef motion,
                                  graph::ImageRef output, const DebugViewSettings& settings) const {
    graph.addPass("debug view",
                  withScene(scene, {use(hits, Usage::ComputeRead), use(motion, Usage::ComputeRead),
                                    use(output, Usage::ComputeWrite)}),
                  [this, scene = addressesOf(scene), camera, extent, hits, motion, output,
                   settings](graph::PassContext& context) -> Result<> {
                      const shared::DebugViewParams params{
                          .geometries = scene.geometries,
                          .instances = scene.instances,
                          .materials = scene.materials,
                          .lightGroups = scene.lightGroups,
                          .hits = context.buffer(hits).address,
                          .viewToWorld = camera.viewToWorld,
                          .size = {extent.width, extent.height},
                          .tanHalfFovY = std::tan(0.5F * camera.verticalFov),
                          .pixelSpread = pixelSpreadAngle(camera.verticalFov, extent.height),
                          .output = context.image(output).storageSlot,
                          .view = static_cast<uint32_t>(settings.view),
                          .depthMin = settings.depthMin,
                          .depthMax = settings.depthMax,
                          .exposure = exposureFromEv100(settings.ev100),
                          .motion = context.image(motion).storageSlot,
                      };
                      return context.commands().dispatch(m_debugView, params, groupCount(extent.width),
                                                         groupCount(extent.height));
                  });
}

void SceneViews::declareMotionHeatmap(graph::RenderGraph& graph, const scene::SceneBindings& scene,
                                      const SceneFrame& frame, const graph::HistoryBuffer& hits, graph::ImageRef motion,
                                      const graph::HistoryImage& source, graph::ImageRef output) const {
    graph.addPass("motion heatmap",
                  withScene(scene, {use(hits.current, Usage::ComputeRead), use(hits.previous, Usage::ComputeRead),
                                    use(motion, Usage::ComputeRead), use(source.current, Usage::ComputeRead),
                                    use(source.previous, Usage::ComputeSampled), use(output, Usage::ComputeWrite)}),
                  [this, scene = addressesOf(scene), frame, hits, motion, source, output,
                   previousValid = hits.previousValid && source.previousValid &&
                                   frame.historyValid](graph::PassContext& context) -> Result<> {
                      const shared::MotionHeatmapParams params{
                          .geometries = scene.geometries,
                          .instances = scene.instances,
                          .hits = context.buffer(hits.current).address,
                          .previousHits = context.buffer(hits.previous).address,
                          .instanceRemap = scene.instanceRemap,
                          .previousViewToWorld = frame.previousCamera.viewToWorld,
                          .size = {frame.extent.width, frame.extent.height},
                          .previousTanHalfFovY = std::tan(0.5F * frame.previousCamera.verticalFov),
                          .previousValid = previousValid ? 1U : 0U,
                          .motion = context.image(motion).storageSlot,
                          .current = context.image(source.current).storageSlot,
                          .previous = context.image(source.previous).sampledSlot,
                          .output = context.image(output).storageSlot,
                          .instanceRemapCount = scene.instanceRemapCount,
                          .pad0 = 0,
                      };
                      return context.commands().dispatch(m_motionHeatmap, params, groupCount(frame.extent.width),
                                                         groupCount(frame.extent.height));
                  });
}

} // namespace vcpt::renderer
