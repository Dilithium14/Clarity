#include "renderer/Reference.h"

#include "rhi/CommandList.h"
#include "shared/BsdfValidation.h"
#include "shared/Reference.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace vcpt::renderer {

namespace {

using graph::Usage;

constexpr uint32_t kGroupSize = 8;

static_assert(static_cast<uint32_t>(ReferenceComponent::Total) == VCPT_COMPONENT_TOTAL);
static_assert(static_cast<uint32_t>(ReferenceComponent::Emission) == VCPT_COMPONENT_EMISSION);
static_assert(static_cast<uint32_t>(ReferenceComponent::Direct) == VCPT_COMPONENT_DIRECT);
static_assert(static_cast<uint32_t>(ReferenceComponent::Indirect) == VCPT_COMPONENT_INDIRECT);
static_assert(kReferenceComponentNames.size() == VCPT_COMPONENT_COUNT);
static_assert(static_cast<uint32_t>(ReferenceStrategy::Mis) == VCPT_STRATEGY_MIS);
static_assert(static_cast<uint32_t>(ReferenceStrategy::LightOnly) == VCPT_STRATEGY_LIGHT_ONLY);
static_assert(static_cast<uint32_t>(ReferenceStrategy::BsdfOnly) == VCPT_STRATEGY_BSDF_ONLY);

uint32_t groupCount(uint32_t size) {
    return (size + kGroupSize - 1) / kGroupSize;
}

} // namespace

Result<Reference> Reference::create(rhi::PipelineLibrary& pipelines) {
    Reference reference;
    auto trace = createLayered(pipelines, {.name = "reference", .shader = {.module = "passes.Reference"}});
    if (!trace) {
        return std::unexpected(trace.error());
    }
    auto display =
        pipelines.createCompute({.name = "reference display", .shader = {.module = "passes.ReferenceDisplay"}});
    if (!display) {
        return std::unexpected(display.error());
    }
    reference.m_trace = *trace;
    reference.m_display = *display;
    return reference;
}

rhi::ImageDesc Reference::accumulationDesc(const char* name, VkExtent2D extent) {
    return {
        .name = name,
        .format = VK_FORMAT_R32G32B32A32_SFLOAT,
        .extent = extent,
        .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, // copied out by tests and EXR output
    };
}

ReferenceImages Reference::declareFrame(graph::RenderGraph& graph, const scene::SceneBindings& scene,
                                        const ReferenceFrame& frame, uint32_t sampleLimit) {
    const Key key{
        .viewToWorld = frame.camera.viewToWorld,
        .verticalFov = frame.camera.verticalFov,
        .width = frame.extent.width,
        .height = frame.extent.height,
        .settings = frame.settings,
        .sceneVersion = frame.sceneVersion,
    };
    if (m_last != key) {
        m_last = key;
        m_samples = 0;
    }
    ReferenceImages images{
        .emission = graph.persistentImage(accumulationDesc("reference emission", frame.extent)),
        .direct = graph.persistentImage(accumulationDesc("reference direct", frame.extent)),
        .indirect = graph.persistentImage(accumulationDesc("reference indirect", frame.extent)),
    };
    // At least one sample, so the display never reads means nothing wrote.
    if (m_samples >= std::clamp(sampleLimit, 1U, kReferenceMaxSamples)) {
        return images;
    }

    std::vector<graph::Access> accesses = scene.reads;
    accesses.push_back(use(frame.tableBuffer, Usage::ComputeRead));
    // The first sample overwrites the means without reading them.
    const Usage usage = m_samples == 0 ? Usage::ComputeWrite : Usage::ComputeReadWrite;
    for (const graph::ImageRef image : {images.emission, images.direct, images.indirect}) {
        accesses.push_back(use(image, usage));
    }
    graph.addPass("reference", std::move(accesses),
                  [pipeline = m_trace.pick(scene.layers), tlas = scene.tlas, geometries = scene.geometries,
                   instances = scene.instances, materials = scene.materials, emitters = scene.emitters,
                   aliasTable = scene.aliasTable, lightNodes = scene.lightNodes, lightTrails = scene.lightTrails,
                   lightGroups = scene.lightGroups, emitterCount = scene.emitterCount, thinGlass = scene.thinGlass,
                   frame, images, sampleIndex = m_samples](graph::PassContext& context) -> Result<> {
                      const shared::ReferenceParams params{
                          .tlas = tlas,
                          .geometries = geometries,
                          .instances = instances,
                          .materials = materials,
                          .emitters = emitters,
                          .aliasTable = aliasTable,
                          .lightNodes = lightNodes,
                          .lightTrails = lightTrails,
                          .lightGroups = lightGroups,
                          .tables = frame.tables,
                          .viewToWorld = frame.camera.viewToWorld,
                          .size = {frame.extent.width, frame.extent.height},
                          .tanHalfFovY = std::tan(0.5F * frame.camera.verticalFov),
                          .emitterCount = emitterCount,
                          .environment = frame.settings.environment,
                          .sampleIndex = sampleIndex,
                          .seed = frame.settings.seed,
                          .strategy = static_cast<uint32_t>(frame.settings.strategy),
                          .maxBounces = frame.settings.maxBounces,
                          .emission = context.image(images.emission).storageSlot,
                          .direct = context.image(images.direct).storageSlot,
                          .indirect = context.image(images.indirect).storageSlot,
                          .validationBsdf = frame.settings.validationBsdf ? VCPT_BSDF_VALIDATION_MITSUBA : 0U,
                          .lightSelection = static_cast<uint32_t>(frame.settings.lightSelection),
                          .triangleSampling = static_cast<uint32_t>(frame.settings.triangleSampling),
                          .causticLightOnly = frame.settings.causticLightOnly ? 1U : 0U,
                          .thinGlass = thinGlass ? 1U : 0U,
                      };
                      return context.commands().dispatch(pipeline, params, groupCount(frame.extent.width),
                                                         groupCount(frame.extent.height));
                  });
    ++m_samples;
    images.sampled = true;
    return images;
}

void Reference::declareDisplay(graph::RenderGraph& graph, const ReferenceImages& images, VkExtent2D extent,
                               const ReferenceView& view, graph::ImageRef output) const {
    graph.addPass("reference display",
                  {use(images.emission, Usage::ComputeRead), use(images.direct, Usage::ComputeRead),
                   use(images.indirect, Usage::ComputeRead), use(output, Usage::ComputeWrite)},
                  [this, images, extent, view, output](graph::PassContext& context) -> Result<> {
                      const shared::ReferenceDisplayParams params{
                          .size = {extent.width, extent.height},
                          .emission = context.image(images.emission).storageSlot,
                          .direct = context.image(images.direct).storageSlot,
                          .indirect = context.image(images.indirect).storageSlot,
                          .output = context.image(output).storageSlot,
                          .component = static_cast<uint32_t>(view.component),
                      };
                      return context.commands().dispatch(m_display, params, groupCount(extent.width),
                                                         groupCount(extent.height));
                  });
}

} // namespace vcpt::renderer
