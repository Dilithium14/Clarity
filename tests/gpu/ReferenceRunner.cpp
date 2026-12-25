#include "ReferenceRunner.h"

#include "GpuKernels.h"
#include "rhi/CommandList.h"
#include "rhi/FrameScheduler.h"
#include "scene/SceneGraph.h"

#include <doctest/doctest.h>

#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <utility>

namespace vcpt::test {

using graph::Usage;

scene::Package loadCooked(const std::string& name) {
    return requireOk(scene::readPackageFile(std::filesystem::path(VCPT_COOKED_DIR) / (name + ".vcscene")));
}

renderer::Camera packageCamera(const scene::Package& package) {
    const std::vector<float3x4> world = scene::computeWorldTransforms(package);
    for (uint32_t node = 0; node < package.nodes.size(); ++node) {
        if (package.nodes[node].camera != scene::kNone) {
            return {.viewToWorld = world[node], .verticalFov = package.cameras[package.nodes[node].camera].verticalFov};
        }
    }
    FAIL("the package has no camera");
    return {};
}

std::unique_ptr<scene::GpuScene> createScene(GpuContext& gpu, const scene::Package& package,
                                             const scene::PackageDesc& desc) {
    auto scene = requireOk(scene::GpuScene::create(gpu.device, *gpu.resources, *gpu.frames, *gpu.pipelines));
    requireOk(scene->addPackage(package, desc));
    return scene;
}

ReferenceRunner::ReferenceRunner(GpuContext& gpu, const scene::Package& package, VkExtent2D extent,
                                 const scene::PackageDesc& desc)
    : m_gpu(gpu)
    , m_extent(extent)
    , m_scene(createScene(gpu, package, desc))
    , m_graph(*gpu.resources, *gpu.pipelines, *gpu.bindless)
    , m_reference(requireOk(renderer::Reference::create(*gpu.pipelines)))
    , m_tables(requireOk(renderer::readBsdfTables(std::filesystem::path(VCPT_DATA_DIR) / "luts" / "bsdf_tables.bin")))
    , m_tableBuffer(uploadBuffer(gpu, std::span<const float>(m_tables.gpuValues()), "bsdf tables"))
    , m_finiteCheck(requireOk(renderer::FiniteCheck::create(*gpu.resources, *gpu.pipelines))) {
    m_graph.setSyncMode(graph::SyncMode::Precise);
    for (rhi::BufferHandle& readback : m_readbacks) {
        readback = requireOk(gpu.resources->createBuffer({.name = "reference readback",
                                                          .size = pixels() * sizeof(float4),
                                                          .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                                          .memory = rhi::MemoryUsage::Readback}));
    }
}

ReferenceRunner::~ReferenceRunner() {
    for (const rhi::BufferHandle readback : m_readbacks) {
        m_gpu.resources->destroy(readback);
    }
    m_gpu.resources->destroy(m_tableBuffer);
}

std::vector<renderer::FiniteReport> ReferenceRunner::finiteReports() {
    requireOk(m_gpu.frames->waitIdle());
    std::vector<renderer::FiniteReport> reports = m_finiteReports;
    for (renderer::FiniteReport& report : m_finiteCheck.drain()) {
        reports.push_back(std::move(report));
    }
    return reports;
}

Means ReferenceRunner::render(const renderer::Camera& camera, const renderer::ReferenceSettings& settings,
                              uint32_t frames) {
    for (uint32_t i = 0; i < frames; ++i) {
        const bool last = i + 1 == frames;
        runFrame(m_gpu, [&](const rhi::Frame& frame) {
            if (std::optional<renderer::FiniteReport> report = m_finiteCheck.beginFrame(m_graph, frame)) {
                m_finiteReports.push_back(std::move(*report));
            }
            const scene::SceneBindings bindings = requireOk(m_scene->declareFrame(m_graph, *frame.transient));
            const renderer::ReferenceFrame referenceFrame{
                .camera = camera,
                .extent = m_extent,
                .settings = settings,
                .sceneVersion = m_scene->version(),
                .tables = m_tables.describe(m_gpu.resources->buffer(m_tableBuffer).address),
                .tableBuffer = m_graph.importBuffer(m_tableBuffer),
            };
            const renderer::ReferenceImages images =
                m_reference.declareFrame(m_graph, bindings, referenceFrame, renderer::kReferenceMaxSamples);
            m_finiteCheck.declareCheck(m_graph, images.emission, m_extent, "emission");
            m_finiteCheck.declareCheck(m_graph, images.direct, m_extent, "direct");
            m_finiteCheck.declareCheck(m_graph, images.indirect, m_extent, "indirect");
            m_finiteCheck.endFrame(m_graph);
            if (last) {
                const std::array sources = {images.emission, images.direct, images.indirect};
                for (size_t c = 0; c < sources.size(); ++c) {
                    const graph::BufferRef destination = m_graph.importBuffer(m_readbacks[c]);
                    m_graph.addPass(
                        "copy means", {use(sources[c], Usage::TransferSrc), use(destination, Usage::TransferDst)},
                        [source = sources[c], destination](graph::PassContext& context) {
                            context.commands().copyImageToBuffer(context.image(source), context.buffer(destination));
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
    return Means{.emission = read(m_readbacks[0]), .direct = read(m_readbacks[1]), .indirect = read(m_readbacks[2])};
}

std::vector<float4> ReferenceRunner::read(rhi::BufferHandle handle) {
    return readBuffer<float4>(m_gpu, handle, pixels());
}

} // namespace vcpt::test
