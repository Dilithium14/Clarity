#pragma once

#include "rhi/PipelineLibrary.h"

#include <string_view>

namespace vcpt::renderer {

// A pass that shades materials, as two pipelines (decision 0198's per-scene variants): `plain` without the material
// layers' code (kSceneLayers in bsdf.StandardBsdf), and `layered` with it, for scenes where some material has a layer
// (scene::SceneBindings::layers). The code alone cost scenes without a layer 4.2 ms a frame in the Backrooms and 6.2 at
// lit Sponza (decision 0236). Both are built at startup, so a level with layered materials streams in without a stall.
//
// `listed`, where a pass has it, runs the layers' code over a list of the threads that need it, after `plain` ran
// everywhere and listed them (decision 0250).
struct LayeredPipeline {
    rhi::PipelineHandle plain;
    rhi::PipelineHandle layered;
    rhi::PipelineHandle listed;

    [[nodiscard]] rhi::PipelineHandle pick(bool layers) const { return layers ? layered : plain; }
};

// The pipelines of `desc`, the layered one named with "(layers)"; with `listedEntryPoint`, the listed one too, named
// with "(listed layers)".
[[nodiscard]] Result<LayeredPipeline> createLayered(rhi::PipelineLibrary& pipelines,
                                                    const rhi::ComputePipelineDesc& desc,
                                                    std::string_view listedEntryPoint = {});

} // namespace vcpt::renderer
