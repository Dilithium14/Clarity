#pragma once

#include "core/Error.h"
#include "core/Handle.h"
#include "rhi/Vulkan.h"

#include <cstdint>
#include <memory>
#include <string>

struct VmaAllocation_T;
using VmaAllocation = VmaAllocation_T*;
struct VmaAllocator_T;
using VmaAllocator = VmaAllocator_T*;

namespace vcpt::rhi {

class BindlessSet;
class Device;
class FrameScheduler;

struct BufferTag;
struct ImageTag;
struct AccelerationStructureTag;
using BufferHandle = Handle<BufferTag>;
using ImageHandle = Handle<ImageTag>;
using AccelerationStructureHandle = Handle<AccelerationStructureTag>;

enum class MemoryUsage : uint8_t {
    GpuOnly, // device-local; written by the GPU or by copies
    Upload,  // host memory, persistently mapped, written once by the CPU and copied from (staging)
    // Host memory, persistently mapped and cached, written by the CPU in any order and copied from: staging that a
    // decoder writes into (Zstd reads back what it wrote, which write-combined memory makes slow).
    UploadCached,
    Readback, // host memory, persistently mapped and cached, for the CPU to read GPU results
};

struct BufferDesc {
    std::string name;
    uint64_t size = 0;
    // SHADER_DEVICE_ADDRESS is always added: shaders reach every buffer through its address.
    VkBufferUsageFlags usage = 0;
    MemoryUsage memory = MemoryUsage::GpuOnly;
    // Minimum alignment of the buffer's start (and so of its device address); 0 leaves it to the allocator.
    // Acceleration structure scratch needs DeviceLimits::accelerationStructureScratchAlignment.
    uint64_t alignment = 0;
};

// A 2D image with one view over all its mips. Images with storage or color attachment usage are render targets and
// get dedicated allocations. Sampled and storage usage give the image a bindless slot of that kind.
struct ImageDesc {
    std::string name;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkExtent2D extent{};
    uint32_t mipLevels = 1;
    VkImageUsageFlags usage = 0;
};

enum class AccelerationStructureType : uint8_t { Bottom, Top };

struct AccelerationStructureDesc {
    std::string name;
    AccelerationStructureType type = AccelerationStructureType::Bottom;
    uint64_t size = 0; // from a build-size query (AccelerationStructures.h), or a compacted-size query
};

struct Buffer {
    BufferDesc desc;
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation allocation = nullptr;
    VkDeviceAddress address = 0;
    void* mapped = nullptr; // null for GpuOnly
};

struct Image {
    ImageDesc desc;
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VmaAllocation allocation = nullptr;
    uint32_t sampledSlot = 0; // index into the bindless sampled image array; 0 means none
    uint32_t storageSlot = 0; // index into the bindless storage image array; 0 means none
};

// An acceleration structure and the buffer that stores it. The render graph tracks the buffer: builds, updates,
// copies and traces declare their usage on it (importBuffer).
struct AccelerationStructure {
    AccelerationStructureDesc desc;
    VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
    BufferHandle buffer;
    VkDeviceAddress address = 0; // what TLAS instances and ray queries reference
};

// Creates and owns every buffer, image and acceleration structure, behind generational handles. Destruction waits,
// through the frame scheduler's deletion queue, until the GPU has finished every frame that might use the object, and
// only then are the image's bindless slots reused. The scheduler and the bindless set must outlive the manager.
class ResourceManager {
public:
    static Result<std::unique_ptr<ResourceManager>> create(const Device& device, FrameScheduler& frames,
                                                           BindlessSet& bindless);

    ResourceManager(const ResourceManager&) = delete;
    ResourceManager& operator=(const ResourceManager&) = delete;
    ResourceManager(ResourceManager&&) = delete;
    ResourceManager& operator=(ResourceManager&&) = delete;
    ~ResourceManager();

    Result<BufferHandle> createBuffer(const BufferDesc& desc);
    Result<ImageHandle> createImage(const ImageDesc& desc);
    // The structure's storage buffer is created with it and destroyed with it.
    Result<AccelerationStructureHandle> createAccelerationStructure(const AccelerationStructureDesc& desc);

    // Every handle to the object goes stale now; the Vulkan objects are destroyed once their last frame retires.
    // Destroying through a null or stale handle does nothing.
    void destroy(BufferHandle handle);
    void destroy(ImageHandle handle);
    void destroy(AccelerationStructureHandle handle);

    // Lookups of live objects. A null or stale handle is a programming error and asserts. The reference stays valid
    // until the object is destroyed, however many others are created meanwhile.
    const Buffer& buffer(BufferHandle handle) const;
    const Image& image(ImageHandle handle) const;
    const AccelerationStructure& accelerationStructure(AccelerationStructureHandle handle) const;

    // Null for a null or stale handle.
    const Buffer* findBuffer(BufferHandle handle) const { return m_buffers.get(handle); }
    const Image* findImage(ImageHandle handle) const { return m_images.get(handle); }

    // For mapped buffers: make CPU writes visible to the device before submitting work that reads them, and make
    // device writes visible to the CPU after their frame completes (and the graph's HostRead barrier). Both are
    // no-ops on host-coherent memory, which is what NVIDIA exposes, but the memory type isn't guaranteed.
    Result<> flush(const Buffer& buffer) const;
    Result<> invalidate(const Buffer& buffer) const;

    size_t bufferCount() const { return m_buffers.size(); }
    size_t imageCount() const { return m_images.size(); }
    size_t accelerationStructureCount() const { return m_accelerationStructures.size(); }

private:
    ResourceManager(VkDevice device, VmaAllocator allocator, FrameScheduler& frames, BindlessSet& bindless)
        : m_device(device)
        , m_allocator(allocator)
        , m_frames(frames)
        , m_bindless(bindless) {}

    void deferDestroy(const Buffer& buffer);
    void deferDestroy(const Image& image);

    VkDevice m_device = VK_NULL_HANDLE;
    VmaAllocator m_allocator = nullptr;
    FrameScheduler& m_frames;
    BindlessSet& m_bindless;
    HandlePool<Buffer, BufferTag> m_buffers;
    HandlePool<Image, ImageTag> m_images;
    HandlePool<AccelerationStructure, AccelerationStructureTag> m_accelerationStructures;
};

} // namespace vcpt::rhi
