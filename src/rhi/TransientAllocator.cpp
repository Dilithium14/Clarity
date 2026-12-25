#include "rhi/TransientAllocator.h"

#include "core/Log.h"
#include "rhi/DebugUtils.h"
#include "rhi/Device.h"
#include "rhi/Vma.h"

#include <utility>

namespace vcpt::rhi {

Result<TransientAllocator> TransientAllocator::create(const Device& device, uint64_t capacity,
                                                      const std::string& name) {
    TransientAllocator allocator;
    allocator.m_allocator = device.allocator();
    allocator.m_capacity = capacity;
    allocator.m_name = name;

    const VkBufferCreateInfo bufferInfo{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = capacity,
        // Build input too: TLAS instance arrays are written here every frame.
        .usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                 VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    // Device-local and host-visible when the CPU can write video memory directly; VMA falls back to host memory.
    const VmaAllocationCreateInfo createInfo{
        .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
        .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
    };
    VmaAllocationInfo allocated{};
    VCPT_VK_TRY(vmaCreateBuffer(allocator.m_allocator, &bufferInfo, &createInfo, &allocator.m_buffer,
                                &allocator.m_allocation, &allocated));
    allocator.m_mapped = static_cast<std::byte*>(allocated.pMappedData);
    setName(device.handle(), allocator.m_buffer, name);
    vmaSetAllocationName(allocator.m_allocator, allocator.m_allocation, name.c_str());
    if (allocator.m_mapped == nullptr) {
        return makeError("transient allocator '{}' isn't host-visible", name);
    }
    // Without Resizable BAR the device-local, host-visible heap is small (256 MB) and VMA puts this in system memory,
    // which reads slower from shaders: logged so other machines' timings can be read.
    VkMemoryPropertyFlags memoryFlags = 0;
    vmaGetAllocationMemoryProperties(allocator.m_allocator, allocator.m_allocation, &memoryFlags);
    log::info("transient allocator '{}': {} MiB in {} memory", name, capacity / (uint64_t{1024} * 1024),
              (memoryFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0 ? "device-local" : "system");

    const VkBufferDeviceAddressInfo addressInfo{
        .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
        .buffer = allocator.m_buffer,
    };
    allocator.m_address = vkGetBufferDeviceAddress(device.handle(), &addressInfo);
    return allocator;
}

TransientAllocator::TransientAllocator(TransientAllocator&& other) noexcept
    : m_allocator(std::exchange(other.m_allocator, nullptr))
    , m_buffer(std::exchange(other.m_buffer, VK_NULL_HANDLE))
    , m_allocation(std::exchange(other.m_allocation, nullptr))
    , m_mapped(std::exchange(other.m_mapped, nullptr))
    , m_address(std::exchange(other.m_address, 0))
    , m_capacity(std::exchange(other.m_capacity, 0))
    , m_used(std::exchange(other.m_used, 0))
    , m_name(std::move(other.m_name)) {}

TransientAllocator& TransientAllocator::operator=(TransientAllocator&& other) noexcept {
    if (this != &other) {
        destroy();
        m_allocator = std::exchange(other.m_allocator, nullptr);
        m_buffer = std::exchange(other.m_buffer, VK_NULL_HANDLE);
        m_allocation = std::exchange(other.m_allocation, nullptr);
        m_mapped = std::exchange(other.m_mapped, nullptr);
        m_address = std::exchange(other.m_address, 0);
        m_capacity = std::exchange(other.m_capacity, 0);
        m_used = std::exchange(other.m_used, 0);
        m_name = std::move(other.m_name);
    }
    return *this;
}

TransientAllocator::~TransientAllocator() {
    destroy();
}

void TransientAllocator::destroy() {
    if (m_buffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(m_allocator, m_buffer, m_allocation);
        m_buffer = VK_NULL_HANDLE;
        m_allocation = nullptr;
    }
}

Result<TransientAllocator::Allocation> TransientAllocator::allocate(uint64_t size) {
    const uint64_t offset = (m_used + kAlignment - 1) & ~(kAlignment - 1);
    if (size == 0 || offset > m_capacity || size > m_capacity - offset) {
        return makeError("transient allocator '{}' can't fit {} bytes: {} of {} are used", m_name, size, m_used,
                         m_capacity);
    }
    m_used = offset + size;
    return Allocation{.cpu = m_mapped + offset, .address = m_address + offset, .size = size};
}

Result<> TransientAllocator::flush() const {
    if (m_used > 0) {
        VCPT_VK_TRY(vmaFlushAllocation(m_allocator, m_allocation, 0, m_used));
    }
    return {};
}

} // namespace vcpt::rhi
