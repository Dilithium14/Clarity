#pragma once

#include "core/Error.h"
#include "rhi/DeviceRequirements.h"
#include "rhi/Vulkan.h"

#include <cstdint>
#include <string>

// VMA's handle, declared the way vk_mem_alloc.h declares it, so this header doesn't pull in all of VMA.
struct VmaAllocator_T;
using VmaAllocator = VmaAllocator_T*;

namespace vcpt::rhi {

class Instance;
class Surface;

// Device limits the renderer depends on, read once at creation.
struct DeviceLimits {
    // Every acceleration structure build's scratch address must be a multiple of this.
    uint32_t accelerationStructureScratchAlignment = 0;
    uint64_t maxPrimitiveCount = 0; // triangles per BLAS
    uint64_t maxInstanceCount = 0;  // instances per TLAS
};

// The logical device on the one GPU the engine runs on, with its single universal queue and the VMA allocator that
// every GPU allocation goes through.
class Device {
public:
    // Picks the best GPU that meets every requirement in DeviceRequirements (discrete first, then the most
    // device-local memory) and creates the device with those features plus every optional extension present. With a
    // surface, the queue must also present to it. If no GPU qualifies, the error names each GPU and everything it
    // lacks.
    static Result<Device> create(const Instance& instance, const Surface* surface);

    Device(Device&& other) noexcept;
    Device& operator=(Device&& other) noexcept;
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device();

    VkDevice handle() const { return m_device; }
    VkPhysicalDevice physicalDevice() const { return m_physicalDevice; }
    VkQueue queue() const { return m_queue; }
    uint32_t queueFamily() const { return m_queueFamily; }
    VmaAllocator allocator() const { return m_allocator; }
    // The bytes VMA has allocated for resources across every heap (not its blocks' unused space): a long run's
    // growth check reads it beside the driver's own counters.
    uint64_t allocatedBytes() const;
    // The device-local heaps' use by this process and the budget the driver gives it (VK_EXT_memory_budget through
    // VMA), summed over those heaps. Usage past the budget pages to system memory or fails an allocation, depending on
    // the driver. The reading is the current frame's: FrameScheduler::beginFrame has VMA ask the driver again.
    struct VideoMemory {
        uint64_t usage = 0;
        uint64_t budget = 0;
    };
    VideoMemory videoMemory() const;
    const DeviceCapabilities& capabilities() const { return m_capabilities; }
    const DeviceLimits& limits() const { return m_limits; }
    const std::string& name() const { return m_name; }

    Result<> waitIdle() const;

private:
    Device() = default;
    void destroy();

    VkPhysicalDevice m_physicalDevice = VK_NULL_HANDLE;
    VkDevice m_device = VK_NULL_HANDLE;
    VkQueue m_queue = VK_NULL_HANDLE;
    uint32_t m_queueFamily = 0;
    VmaAllocator m_allocator = nullptr;
    DeviceCapabilities m_capabilities;
    DeviceLimits m_limits;
    std::string m_name;
};

} // namespace vcpt::rhi
