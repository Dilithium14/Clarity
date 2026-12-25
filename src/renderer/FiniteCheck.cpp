#include "renderer/FiniteCheck.h"

#include "rhi/CommandList.h"
#include "shared/FiniteCheck.h"

#include <algorithm>
#include <cstring>
#include <format>
#include <utility>

namespace vcpt::renderer {

namespace {

using graph::Usage;

constexpr uint32_t kGroupSize = 8;

uint32_t groupCount(uint32_t size) {
    return (size + kGroupSize - 1) / kGroupSize;
}

} // namespace

Result<FiniteCheck> FiniteCheck::create(rhi::ResourceManager& resources, rhi::PipelineLibrary& pipelines) {
    FiniteCheck check;
    auto pipeline = pipelines.createCompute({.name = "finite check", .shader = {.module = "passes.FiniteCheck"}});
    if (!pipeline) {
        return std::unexpected(pipeline.error());
    }
    check.m_resources = &resources;
    check.m_pipeline = *pipeline;
    return check;
}

std::optional<FiniteReport> FiniteCheck::beginFrame(graph::RenderGraph& graph, const rhi::Frame& frame) {
    m_current = frame.slot;
    Slot& slot = m_slots[m_current];
    // The frame that last used this slot has completed: the scheduler waited for it before handing out the slot.
    std::optional<FiniteReport> report;
    if (slot.pending) {
        report = read(slot);
        slot.pending = false;
    }
    slot.ref = graph.persistentBuffer({
        .name = std::format("finite report {}", m_current),
        .size = sizeof(shared::GpuFiniteReport),
        .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .memory = rhi::MemoryUsage::Readback,
    });
    slot.buffer = &graph.buffer(slot.ref);
    slot.checks.clear();
    slot.frame = frame.number;
    graph.addPass("finite report clear", {use(slot.ref, Usage::TransferDst)},
                  [ref = slot.ref](graph::PassContext& context) -> Result<> {
                      context.commands().fillBuffer(context.buffer(ref), 0);
                      return {};
                  });
    return report;
}

void FiniteCheck::declareCheck(graph::RenderGraph& graph, graph::ImageRef image, VkExtent2D extent, std::string name) {
    Slot& slot = m_slots[m_current];
    const auto index = static_cast<uint32_t>(slot.checks.size());
    slot.checks.push_back(std::move(name));
    graph.addPass("finite check", {use(image, Usage::ComputeRead), use(slot.ref, Usage::ComputeReadWrite)},
                  [this, image, extent, report = slot.ref, index](graph::PassContext& context) -> Result<> {
                      const shared::FiniteCheckParams params{
                          .report = context.buffer(report).address,
                          .size = {extent.width, extent.height},
                          .image = context.image(image).storageSlot,
                          .check = index,
                      };
                      return context.commands().dispatch(m_pipeline, params, groupCount(extent.width),
                                                         groupCount(extent.height));
                  });
}

void FiniteCheck::endFrame(graph::RenderGraph& graph) {
    Slot& slot = m_slots[m_current];
    graph.addPass("finite report readback", {use(slot.ref, Usage::HostRead)},
                  [](graph::PassContext&) -> Result<> { return {}; });
    slot.pending = true;
}

std::vector<FiniteReport> FiniteCheck::drain() {
    // Oldest frame first.
    std::vector<Slot*> pending;
    for (Slot& slot : m_slots) {
        if (slot.pending) {
            pending.push_back(&slot);
        }
    }
    std::ranges::sort(pending, {}, &Slot::frame);
    std::vector<FiniteReport> reports;
    for (Slot* slot : pending) {
        if (std::optional<FiniteReport> report = read(*slot)) {
            reports.push_back(std::move(*report));
        }
        slot->pending = false;
    }
    return reports;
}

std::optional<FiniteReport> FiniteCheck::read(const Slot& slot) const {
    if (slot.buffer == nullptr) {
        return std::nullopt;
    }
    if (auto invalidated = m_resources->invalidate(*slot.buffer); !invalidated) {
        return FiniteReport{.frame = slot.frame,
                            .check = std::format("unreadable report: {}", invalidated.error().message)};
    }
    shared::GpuFiniteReport gpu{};
    std::memcpy(&gpu, slot.buffer->mapped, sizeof(gpu));
    if (gpu.check == 0) {
        return std::nullopt;
    }
    return FiniteReport{
        .frame = slot.frame,
        .check = gpu.check <= slot.checks.size() ? slot.checks[gpu.check - 1] : std::format("check {}", gpu.check - 1),
        .x = gpu.x,
        .y = gpu.y,
        .value = gpu.value,
        .badPixels = gpu.badPixels,
    };
}

} // namespace vcpt::renderer
