#pragma once

// The NaN and Inf check (plan: Code soundness rules, "No NaN escapes", and Debugging): after a pass writes radiance,
// passes.FiniteCheck scans the image and records the first non-finite pixel with the check that found it. Each frame
// slot has its own report buffer, read when the slot comes around again (its frame has completed by then), so
// reports arrive kFramesInFlight frames late and never stall the GPU.

#include "core/Error.h"
#include "core/Math.h"
#include "graph/RenderGraph.h"
#include "rhi/FrameScheduler.h"
#include "rhi/PipelineLibrary.h"
#include "rhi/ResourceManager.h"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace vcpt::renderer {

// A frame that produced a non-finite pixel.
struct FiniteReport {
    uint64_t frame = 0; // the frame's number (rhi::Frame::number)
    std::string check;  // the first check to find one, as declared ("reference: direct")
    uint32_t x = 0;     // one of its non-finite pixels
    uint32_t y = 0;
    float4 value;           // that pixel's value
    uint32_t badPixels = 0; // over every check of the frame
};

class FiniteCheck {
public:
    static Result<FiniteCheck> create(rhi::ResourceManager& resources, rhi::PipelineLibrary& pipelines);

    // Starts a frame's checks: returns the report of the last frame that used this slot, if it found anything, and
    // declares the clear of this frame's report.
    std::optional<FiniteReport> beginFrame(graph::RenderGraph& graph, const rhi::Frame& frame);

    // Scans `image` (a float storage image of `extent`) once the passes before it have written it.
    void declareCheck(graph::RenderGraph& graph, graph::ImageRef image, VkExtent2D extent, std::string name);

    // Ends the frame's checks: its report becomes readable by the host once the frame completes.
    void endFrame(graph::RenderGraph& graph);

    // The reports of every frame still unread. Call once the GPU is idle (at shutdown, or in tests).
    std::vector<FiniteReport> drain();

private:
    // A frame slot's report: its buffer (persistent in the graph's pool), and what the frame that last used it
    // declared.
    struct Slot {
        const rhi::Buffer* buffer = nullptr;
        graph::BufferRef ref;
        std::vector<std::string> checks;
        uint64_t frame = 0;
        bool pending = false; // written by a frame not read yet
    };

    std::optional<FiniteReport> read(const Slot& slot) const;

    const rhi::ResourceManager* m_resources = nullptr;
    rhi::PipelineHandle m_pipeline;
    std::array<Slot, rhi::kFramesInFlight> m_slots{};
    uint32_t m_current = 0; // the slot of the frame being declared
};

} // namespace vcpt::renderer
