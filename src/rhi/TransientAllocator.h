#pragma once

#include "core/Error.h"
#include "rhi/Vulkan.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <type_traits>

struct VmaAllocation_T;
using VmaAllocation = VmaAllocation_T*;
struct VmaAllocator_T;
using VmaAllocator = VmaAllocator_T*;

namespace vcpt::rhi {

class Device;

// One frame slot's linear allocator for small per-frame data (pass parameters, constants), which shaders reach by
// device address. A persistently mapped buffer, in device-local memory when the CPU can write it directly (resizable
// BAR), otherwise in host memory. Allocations bump a pointer and are all released together when the slot's previous
// frame retires. Running out of space is an error, never a silent grow.
class TransientAllocator {
public:
    // Every allocation's offset, and so its address, is a multiple of this: more than scalar layout needs for any
    // field (8 bytes for a uint64 address).
    static constexpr uint64_t kAlignment = 16;

    struct Allocation {
        std::byte* cpu = nullptr;
        VkDeviceAddress address = 0;
        uint64_t size = 0;
    };

    static Result<TransientAllocator> create(const Device& device, uint64_t capacity, const std::string& name);

    // Empty: no buffer, and every allocation fails. The state a moved-from allocator is left in.
    TransientAllocator() = default;

    TransientAllocator(TransientAllocator&& other) noexcept;
    TransientAllocator& operator=(TransientAllocator&& other) noexcept;
    TransientAllocator(const TransientAllocator&) = delete;
    TransientAllocator& operator=(const TransientAllocator&) = delete;
    ~TransientAllocator();

    Result<Allocation> allocate(uint64_t size);

    // Copies `value` into a new allocation and returns its device address.
    template <typename T>
        requires std::is_trivially_copyable_v<T>
    Result<VkDeviceAddress> push(const T& value) {
        auto allocation = allocate(sizeof(T));
        if (!allocation) {
            return std::unexpected(allocation.error());
        }
        std::memcpy(allocation->cpu, &value, sizeof(T));
        return allocation->address;
    }

    // Makes this frame's writes visible to the device; a no-op on host-coherent memory. Call before submitting.
    Result<> flush() const;

    // Releases every allocation. Only once the GPU has finished the frame that used them.
    void reset() { m_used = 0; }

    uint64_t used() const { return m_used; }
    uint64_t capacity() const { return m_capacity; }

private:
    void destroy();

    VmaAllocator m_allocator = nullptr;
    VkBuffer m_buffer = VK_NULL_HANDLE;
    VmaAllocation m_allocation = nullptr;
    std::byte* m_mapped = nullptr;
    VkDeviceAddress m_address = 0;
    uint64_t m_capacity = 0;
    uint64_t m_used = 0;
    std::string m_name;
};

} // namespace vcpt::rhi
