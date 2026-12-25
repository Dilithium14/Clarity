#pragma once

#include "core/Error.h"
#include "rhi/Vulkan.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace vcpt::rhi {

class Device;

// One timed scope of a completed frame: a render graph pass, with what it declared it would touch.
struct PassTiming {
    std::string name;
    double milliseconds = 0.0;
    uint64_t declaredBytes = 0; // every declared read and write, from the graph
    uint64_t pixels = 0;        // the frame's render pixels, for bytes per pixel
};

// GPU timestamps around render graph passes, for one frame slot. The frame scheduler owns one per slot: it collects
// the slot's previous results once that frame has retired (so reading never waits), then resets the queries in the
// new frame's command buffer.
class GpuTimer {
public:
    static constexpr uint32_t kMaxScopes = 128;

    static Result<GpuTimer> create(const Device& device, const std::string& name);

    // Empty: every scope is refused. The state a moved-from timer is left in.
    GpuTimer() = default;
    GpuTimer(GpuTimer&& other) noexcept;
    GpuTimer& operator=(GpuTimer&& other) noexcept;
    GpuTimer(const GpuTimer&) = delete;
    GpuTimer& operator=(const GpuTimer&) = delete;
    ~GpuTimer();

    // Reads the timings of the frame that last used this slot. Only once that frame has completed.
    Result<std::vector<PassTiming>> collect();

    // Resets the queries for a new frame, recorded at the start of its command buffer.
    void reset(VkCommandBuffer commandBuffer);

    // Writes the start timestamp. Returns nullopt when the timer is full or empty, and the scope goes untimed.
    std::optional<uint32_t> begin(VkCommandBuffer commandBuffer, std::string name, uint64_t declaredBytes,
                                  uint64_t pixels);
    void end(VkCommandBuffer commandBuffer, uint32_t scope);

private:
    struct Scope {
        std::string name;
        uint64_t declaredBytes = 0;
        uint64_t pixels = 0;
        bool ended = false;
    };

    void destroy();

    VkDevice m_device = VK_NULL_HANDLE;
    VkQueryPool m_pool = VK_NULL_HANDLE;
    double m_nanosecondsPerTick = 0.0;
    uint64_t m_validMask = ~uint64_t{0}; // the queue family's timestampValidBits
    std::vector<Scope> m_scopes;
};

} // namespace vcpt::rhi
