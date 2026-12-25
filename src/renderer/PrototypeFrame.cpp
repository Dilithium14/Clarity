#include "renderer/PrototypeFrame.h"

#include "rhi/CommandList.h"
#include "shared/Prototype.h"

#include <cmath>
#include <vector>

namespace vcpt::renderer {

namespace {

using graph::Usage;

constexpr uint32_t kGroupSize = 8;

uint32_t groupCount(uint32_t size) {
    return (size + kGroupSize - 1) / kGroupSize;
}

} // namespace

Result<PrototypeFrame> PrototypeFrame::create(rhi::PipelineLibrary& pipelines) {
    PrototypeFrame prototype;
    auto direct = pipelines.createCompute({.name = "prototype direct", .shader = {.module = "passes.PrototypeDirect"}});
    if (!direct) {
        return std::unexpected(direct.error());
    }
    auto indirect =
        pipelines.createCompute({.name = "prototype indirect", .shader = {.module = "passes.PrototypeIndirect"}});
    if (!indirect) {
        return std::unexpected(indirect.error());
    }
    auto resolve =
        pipelines.createCompute({.name = "prototype resolve", .shader = {.module = "passes.PrototypeResolve"}});
    if (!resolve) {
        return std::unexpected(resolve.error());
    }
    prototype.m_direct = *direct;
    prototype.m_indirect = *indirect;
    prototype.m_resolve = *resolve;
    return prototype;
}

void PrototypeFrame::declareFrame(graph::RenderGraph& graph, const SceneViews& views, const scene::SceneBindings& scene,
                                  const SceneFrame& frame, bool fullResolutionIndirect, graph::ImageRef output) const {
    // The real primary ray pass, into a transient hit buffer. Its motion vectors aren't read: marked as an output.
    const graph::BufferRef hits = graph.createBuffer(SceneViews::hitBufferDesc(frame.extent));
    const graph::ImageRef motion = graph.createImage(SceneViews::motionImageDesc(frame.extent));
    graph.markOutput(motion);
    views.declarePrimaryRays(graph, scene, frame, hits, motion);

    // The direct pass's dummy result, read by the indirect pass: one RGBA16F image, about what a resolved signal costs.
    const graph::ImageRef direct = graph.createImage({
        .name = "prototype direct",
        .format = VK_FORMAT_R16G16B16A16_SFLOAT,
        .extent = frame.extent,
        .usage = VK_IMAGE_USAGE_STORAGE_BIT,
    });
    // Scalars only, so copying the record functions can't throw.
    const uint32_t scale = fullResolutionIndirect ? 1U : 2U;
    const VkExtent2D indirectExtent{.width = (frame.extent.width + scale - 1) / scale,
                                    .height = (frame.extent.height + scale - 1) / scale};
    const graph::ImageRef indirect = graph.createImage({
        .name = "prototype indirect",
        .format = VK_FORMAT_R16G16B16A16_SFLOAT,
        .extent = indirectExtent,
        .usage = VK_IMAGE_USAGE_STORAGE_BIT,
    });
    const auto params =
        [tlas = scene.tlas, geometries = scene.geometries, instances = scene.instances, materials = scene.materials,
         emitters = scene.emitters, aliasTable = scene.aliasTable, lightGroups = scene.lightGroups,
         emitterCount = scene.emitterCount, viewToWorld = frame.camera.viewToWorld,
         tanHalfFovY = std::tan(0.5F * frame.camera.verticalFov), extent = frame.extent, frameIndex = frame.frameIndex,
         hits, direct, output, indirect, scale](graph::PassContext& context) {
            return shared::PrototypeParams{
                .tlas = tlas,
                .geometries = geometries,
                .instances = instances,
                .materials = materials,
                .emitters = emitters,
                .aliasTable = aliasTable,
                .lightGroups = lightGroups,
                .hits = context.buffer(hits).address,
                .viewToWorld = viewToWorld,
                .size = {extent.width, extent.height},
                .tanHalfFovY = tanHalfFovY,
                .emitterCount = emitterCount,
                .frameIndex = frameIndex,
                .direct = context.image(direct).storageSlot,
                .output = context.image(output).storageSlot,
                .indirect = context.image(indirect).storageSlot,
                .indirectScale = scale,
                .pad0 = 0,
            };
        };

    std::vector<graph::Access> directAccesses = scene.reads;
    directAccesses.push_back(use(hits, Usage::ComputeRead));
    directAccesses.push_back(use(direct, Usage::ComputeWrite));
    graph.addPass("prototype direct", std::move(directAccesses),
                  [this, params, extent = frame.extent](graph::PassContext& context) -> Result<> {
                      return context.commands().dispatch(m_direct, params(context), groupCount(extent.width),
                                                         groupCount(extent.height));
                  });

    std::vector<graph::Access> indirectAccesses = scene.reads;
    indirectAccesses.push_back(use(hits, Usage::ComputeRead));
    indirectAccesses.push_back(use(indirect, Usage::ComputeWrite));
    graph.addPass("prototype indirect", std::move(indirectAccesses),
                  [this, params, indirectExtent](graph::PassContext& context) -> Result<> {
                      return context.commands().dispatch(m_indirect, params(context), groupCount(indirectExtent.width),
                                                         groupCount(indirectExtent.height));
                  });

    // The resolve: direct plus the upsampled indirect, standing in for the denoiser and post.
    graph.addPass(
        "prototype resolve",
        {use(direct, Usage::ComputeRead), use(indirect, Usage::ComputeRead), use(output, Usage::ComputeWrite)},
        [this, params, extent = frame.extent](graph::PassContext& context) -> Result<> {
            return context.commands().dispatch(m_resolve, params(context), groupCount(extent.width),
                                               groupCount(extent.height));
        });
}

} // namespace vcpt::renderer
