#include "renderer/LayeredPipeline.h"

namespace vcpt::renderer {

Result<LayeredPipeline> createLayered(rhi::PipelineLibrary& pipelines, const rhi::ComputePipelineDesc& desc,
                                      std::string_view listedEntryPoint) {
    rhi::ComputePipelineDesc plain = desc;
    plain.shader.constants.push_back({.name = "kSceneLayers", .value = false});
    rhi::ComputePipelineDesc layered = desc;
    layered.name += " (layers)";
    layered.need = rhi::PipelineNeed::Rare;
    const auto plainPipeline = pipelines.createCompute(plain);
    if (!plainPipeline) {
        return std::unexpected(plainPipeline.error());
    }
    const auto layeredPipeline = pipelines.createCompute(layered);
    if (!layeredPipeline) {
        return std::unexpected(layeredPipeline.error());
    }
    LayeredPipeline result{.plain = *plainPipeline, .layered = *layeredPipeline};
    if (!listedEntryPoint.empty()) {
        rhi::ComputePipelineDesc listed = desc;
        listed.name += " (listed layers)";
        listed.shader.entryPoint = listedEntryPoint;
        listed.need = rhi::PipelineNeed::Rare;
        const auto listedPipeline = pipelines.createCompute(listed);
        if (!listedPipeline) {
            return std::unexpected(listedPipeline.error());
        }
        result.listed = *listedPipeline;
    }
    return result;
}

} // namespace vcpt::renderer
