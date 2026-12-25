#pragma once

// Small helpers for GPU tests that run one compute kernel over host-visible buffers: upload, read back, and one frame
// that dispatches and waits.

#include "GpuContext.h"
#include "graph/RenderGraph.h"
#include "rhi/CommandList.h"
#include "rhi/FrameScheduler.h"
#include "rhi/PipelineLibrary.h"
#include "rhi/ResourceManager.h"

#include <cstring>
#include <initializer_list>
#include <span>
#include <string>
#include <vector>

namespace vcpt::test {

constexpr uint32_t kKernelGroupSize = 64;

template <typename T>
rhi::BufferHandle uploadBuffer(GpuContext& gpu, std::span<const T> values, const std::string& name) {
    const rhi::BufferHandle handle = requireOk(
        gpu.resources->createBuffer({.name = name, .size = values.size_bytes(), .memory = rhi::MemoryUsage::Upload}));
    const rhi::Buffer& buffer = gpu.resources->buffer(handle);
    std::memcpy(buffer.mapped, values.data(), values.size_bytes());
    requireOk(gpu.resources->flush(buffer));
    return handle;
}

inline rhi::BufferHandle readbackBuffer(GpuContext& gpu, uint64_t size, const std::string& name) {
    return requireOk(gpu.resources->createBuffer({.name = name, .size = size, .memory = rhi::MemoryUsage::Readback}));
}

template <typename T>
std::vector<T> readBuffer(GpuContext& gpu, rhi::BufferHandle handle, size_t count) {
    const rhi::Buffer& buffer = gpu.resources->buffer(handle);
    requireOk(gpu.resources->invalidate(buffer));
    std::vector<T> values(count);
    std::memcpy(values.data(), buffer.mapped, count * sizeof(T));
    return values;
}

// One frame that runs `pipeline` over `threads` threads, reading `inputs` and writing `outputs`, then waits for it.
template <typename Params>
void runKernel(GpuContext& gpu, rhi::PipelineHandle pipeline, const Params& params, uint32_t threads,
               std::initializer_list<rhi::BufferHandle> inputs, std::initializer_list<rhi::BufferHandle> outputs) {
    graph::RenderGraph graph(*gpu.resources, *gpu.pipelines, *gpu.bindless);
    graph.setSyncMode(graph::SyncMode::Precise);
    runFrame(gpu, [&](const rhi::Frame& frame) {
        std::vector<graph::Access> accesses;
        std::vector<graph::BufferRef> written;
        for (const rhi::BufferHandle input : inputs) {
            accesses.push_back(use(graph.importBuffer(input), graph::Usage::ComputeRead));
        }
        for (const rhi::BufferHandle output : outputs) {
            written.push_back(graph.importBuffer(output));
            accesses.push_back(use(written.back(), graph::Usage::ComputeWrite));
        }
        graph.addPass("bsdf test kernel", std::move(accesses), [&](graph::PassContext& context) -> Result<> {
            return context.commands().dispatch(pipeline, params, (threads + kKernelGroupSize - 1) / kKernelGroupSize);
        });
        for (const graph::BufferRef output : written) {
            graph.addPass("read back", {use(output, graph::Usage::HostRead)},
                          [](graph::PassContext&) -> Result<> { return {}; });
        }
        requireOk(graph.execute(frame));
    });
    requireOk(gpu.frames->waitIdle());
}

inline rhi::PipelineHandle createKernel(GpuContext& gpu, const std::string& module) {
    return requireOk(gpu.pipelines->createCompute({.name = module, .shader = {.module = module}}));
}

} // namespace vcpt::test
