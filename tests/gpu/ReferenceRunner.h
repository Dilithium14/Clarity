#pragma once

// Renders reference frames of a cooked scene on one graph, as the renderer does, and reads the running means back.
// Shared by the reference's estimator tests and the rendered furnace.

#include "GpuContext.h"
#include "graph/RenderGraph.h"
#include "renderer/BsdfTables.h"
#include "renderer/FiniteCheck.h"
#include "renderer/Reference.h"
#include "rhi/ResourceManager.h"
#include "scene/GpuScene.h"
#include "scene/Package.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vcpt::test {

// A scene the build cooked into VCPT_COOKED_DIR.
scene::Package loadCooked(const std::string& name);

// The package's first camera, placed by its node.
renderer::Camera packageCamera(const scene::Package& package);

// A scene of one package, added with `desc` (its emitter pieces, say).
std::unique_ptr<scene::GpuScene> createScene(GpuContext& gpu, const scene::Package& package,
                                             const scene::PackageDesc& desc);

// The means after some frames, read back.
struct Means {
    std::vector<float4> emission;
    std::vector<float4> direct;
    std::vector<float4> indirect;
};

class ReferenceRunner {
public:
    ReferenceRunner(GpuContext& gpu, const scene::Package& package, VkExtent2D extent,
                    const scene::PackageDesc& desc = {.name = "scene"});
    ReferenceRunner(const ReferenceRunner&) = delete;
    ReferenceRunner& operator=(const ReferenceRunner&) = delete;
    ReferenceRunner(ReferenceRunner&&) = delete;
    ReferenceRunner& operator=(ReferenceRunner&&) = delete;
    ~ReferenceRunner();

    uint64_t pixels() const { return uint64_t{m_extent.width} * m_extent.height; }
    renderer::Reference& reference() { return m_reference; }
    scene::GpuScene& scene() { return *m_scene; }
    const renderer::BsdfTables& tables() const { return m_tables; }

    // Every NaN and Inf report so far, the frames still in flight included.
    std::vector<renderer::FiniteReport> finiteReports();

    // `frames` frames of `camera` with `settings`; the means are read back after the last.
    Means render(const renderer::Camera& camera, const renderer::ReferenceSettings& settings, uint32_t frames);

private:
    std::vector<float4> read(rhi::BufferHandle handle);

    GpuContext& m_gpu;
    VkExtent2D m_extent;
    std::unique_ptr<scene::GpuScene> m_scene;
    graph::RenderGraph m_graph;
    renderer::Reference m_reference;
    renderer::BsdfTables m_tables;
    rhi::BufferHandle m_tableBuffer;
    std::array<rhi::BufferHandle, 3> m_readbacks{};
    renderer::FiniteCheck m_finiteCheck;
    std::vector<renderer::FiniteReport> m_finiteReports;
};

} // namespace vcpt::test
