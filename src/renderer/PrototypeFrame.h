#pragma once

// The timing prototype (the design notes, "Timing prototype"; plan: Performance › What the RTX
// 4060 Ti changes): the real frame's ray count at the real resolution, with dummy shading, timed by the graph's GPU
// timestamps. The real primary ray pass writes the hit records; passes.PrototypeDirect traces ReSTIR DI's three rays
// per pixel and passes.PrototypeIndirect the indirect path's four, at half resolution by default (decision 0021), and
// passes.PrototypeResolve upsamples it beside the direct result into the display. Eight rays per pixel at full
// resolution, the go/no-go for 60 fps at 1440p before ReSTIR and the denoiser are built on top.

#include "core/Error.h"
#include "graph/RenderGraph.h"
#include "renderer/SceneViews.h"
#include "rhi/PipelineLibrary.h"
#include "scene/GpuScene.h"

#include <cstdint>

namespace vcpt::renderer {

// Rays the prototype frame traces per pixel at most: primary, ReSTIR's BSDF candidate and two shadow rays, and a
// continuation and a light ray for each of two bounces. Misses and lights behind a surface trace fewer.
inline constexpr uint32_t kPrototypeRaysPerPixel = 8;

class PrototypeFrame {
public:
    static Result<PrototypeFrame> create(rhi::PipelineLibrary& pipelines);

    // Declares the frame's passes: the primary rays (through `views`), the direct and indirect passes, and the dummy
    // resolve into `output`, a storage image of the frame's extent.
    // `fullResolutionIndirect` traces one indirect path per pixel instead of one per 2 x 2 block.
    void declareFrame(graph::RenderGraph& graph, const SceneViews& views, const scene::SceneBindings& scene,
                      const SceneFrame& frame, bool fullResolutionIndirect, graph::ImageRef output) const;

private:
    rhi::PipelineHandle m_direct;
    rhi::PipelineHandle m_indirect;
    rhi::PipelineHandle m_resolve;
};

} // namespace vcpt::renderer
