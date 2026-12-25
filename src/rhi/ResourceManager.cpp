#include "rhi/ResourceManager.h"

#include "core/Assert.h"
#include "rhi/BindlessSet.h"
#include "rhi/DebugUtils.h"
#include "rhi/Device.h"
#include "rhi/FrameScheduler.h"
#include "rhi/Vma.h"

#include <format>
#include <utility>

namespace vcpt::rhi {

namespace {

VmaAllocationCreateInfo allocationInfo(MemoryUsage memory) {
    switch (memory) {
    case MemoryUsage::Upload:
        return {
            .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
            .usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
        };
    case MemoryUsage::UploadCached:
    case MemoryUsage::Readback:
        return {
            .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
            .usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
        };
    case MemoryUsage::GpuOnly:
        break;
    }
    return {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
}

// Out of video memory is the failure another user's card is likeliest to hit (the real-time frame takes about 950
// bytes a pixel with glass in the scene, decision 0231), so the message says what to do.
const char* outOfMemoryHint(VkResult result) {
    return result == VK_ERROR_OUT_OF_DEVICE_MEMORY
               ? ". Out of video memory: try a smaller window, a lower render height or the performance preset"
               : "";
}

} // namespace

Result<std::unique_ptr<ResourceManager>> ResourceManager::create(const Device& device, FrameScheduler& frames,
                                                                 BindlessSet& bindless) {
    return std::unique_ptr<ResourceManager>(new ResourceManager(device.handle(), device.allocator(), frames, bindless));
}

ResourceManager::~ResourceManager() {
    // Whatever is still alive is destroyed like an explicit destroy(): once its last frame retires.
    m_buffers.forEach([this](BufferHandle /*handle*/, const Buffer& buffer) { deferDestroy(buffer); });
    m_images.forEach([this](ImageHandle /*handle*/, const Image& image) { deferDestroy(image); });
    m_accelerationStructures.forEach(
        [this](AccelerationStructureHandle /*handle*/, const AccelerationStructure& structure) {
            m_frames.deferDestroy([device = m_device, handle = structure.handle] {
                vkDestroyAccelerationStructureKHR(device, handle, nullptr);
            });
        });
    // Storage buffers were in m_buffers, so they're already queued, after nothing that uses them.
}

Result<BufferHandle> ResourceManager::createBuffer(const BufferDesc& desc) {
    if (desc.size == 0) {
        return makeError("buffer '{}' has size 0", desc.name);
    }
    const VkBufferCreateInfo bufferInfo{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = desc.size,
        .usage = desc.usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    const VmaAllocationCreateInfo createInfo = allocationInfo(desc.memory);
    Buffer buffer{.desc = desc};
    buffer.desc.usage = bufferInfo.usage;
    VmaAllocationInfo allocated{};
    // Out of memory is the likely failure: the error names the buffer and its size.
    const VkResult created =
        desc.alignment != 0
            ? vmaCreateBufferWithAlignment(m_allocator, &bufferInfo, &createInfo, desc.alignment, &buffer.buffer,
                                           &buffer.allocation, &allocated)
            : vmaCreateBuffer(m_allocator, &bufferInfo, &createInfo, &buffer.buffer, &buffer.allocation, &allocated);
    if (created != VK_SUCCESS) {
        return makeError("buffer '{}' ({} bytes): {}{}", desc.name, desc.size, toString(created),
                         outOfMemoryHint(created));
    }
    buffer.mapped = allocated.pMappedData;
    setName(m_device, buffer.buffer, desc.name);
    vmaSetAllocationName(m_allocator, buffer.allocation, desc.name.c_str());

    const VkBufferDeviceAddressInfo addressInfo{
        .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
        .buffer = buffer.buffer,
    };
    buffer.address = vkGetBufferDeviceAddress(m_device, &addressInfo);
    return m_buffers.insert(std::move(buffer));
}

Result<ImageHandle> ResourceManager::createImage(const ImageDesc& desc) {
    if (desc.extent.width == 0 || desc.extent.height == 0 || desc.mipLevels == 0) {
        return makeError("image '{}' has an empty extent ({}x{}, {} mips)", desc.name, desc.extent.width,
                         desc.extent.height, desc.mipLevels);
    }
    const VkImageCreateInfo imageInfo{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = desc.format,
        .extent = {.width = desc.extent.width, .height = desc.extent.height, .depth = 1},
        .mipLevels = desc.mipLevels,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = desc.usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    constexpr VkImageUsageFlags kRenderTarget = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    VmaAllocationCreateInfo createInfo{.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    if ((desc.usage & kRenderTarget) != 0) {
        createInfo.flags |= VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
    }
    Image image{.desc = desc};
    if (const VkResult created =
            vmaCreateImage(m_allocator, &imageInfo, &createInfo, &image.image, &image.allocation, nullptr);
        created != VK_SUCCESS) {
        return makeError("image '{}' ({}x{}, {} mips): {}{}", desc.name, desc.extent.width, desc.extent.height,
                         desc.mipLevels, toString(created), outOfMemoryHint(created));
    }
    setName(m_device, image.image, desc.name);
    vmaSetAllocationName(m_allocator, image.allocation, desc.name.c_str());

    const VkImageViewCreateInfo viewInfo{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = image.image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = desc.format,
        .subresourceRange = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .levelCount = desc.mipLevels, .layerCount = 1},
    };
    if (const VkResult result = vkCreateImageView(m_device, &viewInfo, nullptr, &image.view); result != VK_SUCCESS) {
        vmaDestroyImage(m_allocator, image.image, image.allocation);
        return vulkanError(result, "vkCreateImageView");
    }
    setName(m_device, image.view, std::format("{} view", desc.name));

    if ((desc.usage & VK_IMAGE_USAGE_SAMPLED_BIT) != 0) {
        auto slot = m_bindless.addSampledImage(image.view);
        if (!slot) {
            deferDestroy(image);
            return std::unexpected(slot.error());
        }
        image.sampledSlot = *slot;
    }
    if ((desc.usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0) {
        auto slot = m_bindless.addStorageImage(image.view);
        if (!slot) {
            deferDestroy(image);
            return std::unexpected(slot.error());
        }
        image.storageSlot = *slot;
    }
    return m_images.insert(std::move(image));
}

Result<AccelerationStructureHandle>
ResourceManager::createAccelerationStructure(const AccelerationStructureDesc& desc) {
    if (desc.size == 0) {
        return makeError("acceleration structure '{}' has size 0", desc.name);
    }
    auto storage = createBuffer({
        .name = std::format("{} storage", desc.name),
        .size = desc.size,
        .usage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
    });
    if (!storage) {
        return std::unexpected(storage.error());
    }
    AccelerationStructure structure{.desc = desc, .buffer = *storage};
    const VkAccelerationStructureCreateInfoKHR createInfo{
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
        .buffer = buffer(*storage).buffer,
        .offset = 0,
        .size = desc.size,
        .type = desc.type == AccelerationStructureType::Top ? VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR
                                                            : VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
    };
    if (const VkResult result = vkCreateAccelerationStructureKHR(m_device, &createInfo, nullptr, &structure.handle);
        result != VK_SUCCESS) {
        destroy(*storage);
        return vulkanError(result, "vkCreateAccelerationStructureKHR");
    }
    setName(m_device, structure.handle, desc.name);
    const VkAccelerationStructureDeviceAddressInfoKHR addressInfo{
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
        .accelerationStructure = structure.handle,
    };
    structure.address = vkGetAccelerationStructureDeviceAddressKHR(m_device, &addressInfo);
    return m_accelerationStructures.insert(std::move(structure));
}

void ResourceManager::destroy(AccelerationStructureHandle handle) {
    if (auto removed = m_accelerationStructures.remove(handle); removed.has_value()) {
        // Queued before the storage buffer, so the structure goes first when their frames retire.
        m_frames.deferDestroy([device = m_device, structure = removed->handle] {
            vkDestroyAccelerationStructureKHR(device, structure, nullptr);
        });
        destroy(removed->buffer);
    }
}

const AccelerationStructure& ResourceManager::accelerationStructure(AccelerationStructureHandle handle) const {
    const AccelerationStructure* found = m_accelerationStructures.get(handle);
    VCPT_ASSERT(found != nullptr);
    return *found;
}

void ResourceManager::destroy(BufferHandle handle) {
    if (auto removed = m_buffers.remove(handle); removed.has_value()) {
        deferDestroy(*removed);
    }
}

void ResourceManager::destroy(ImageHandle handle) {
    if (auto removed = m_images.remove(handle); removed.has_value()) {
        deferDestroy(*removed);
    }
}

const Buffer& ResourceManager::buffer(BufferHandle handle) const {
    const Buffer* found = m_buffers.get(handle);
    VCPT_ASSERT(found != nullptr);
    return *found;
}

const Image& ResourceManager::image(ImageHandle handle) const {
    const Image* found = m_images.get(handle);
    VCPT_ASSERT(found != nullptr);
    return *found;
}

Result<> ResourceManager::flush(const Buffer& buffer) const {
    VCPT_VK_TRY(vmaFlushAllocation(m_allocator, buffer.allocation, 0, VK_WHOLE_SIZE));
    return {};
}

Result<> ResourceManager::invalidate(const Buffer& buffer) const {
    VCPT_VK_TRY(vmaInvalidateAllocation(m_allocator, buffer.allocation, 0, VK_WHOLE_SIZE));
    return {};
}

void ResourceManager::deferDestroy(const Buffer& buffer) {
    m_frames.deferDestroy([allocator = m_allocator, vkBuffer = buffer.buffer, allocation = buffer.allocation] {
        vmaDestroyBuffer(allocator, vkBuffer, allocation);
    });
}

void ResourceManager::deferDestroy(const Image& image) {
    m_frames.deferDestroy([device = m_device, allocator = m_allocator, bindless = &m_bindless, view = image.view,
                           vkImage = image.image, allocation = image.allocation, sampledSlot = image.sampledSlot,
                           storageSlot = image.storageSlot] {
        if (sampledSlot != 0) {
            bindless->releaseSampledImage(sampledSlot);
        }
        if (storageSlot != 0) {
            bindless->releaseStorageImage(storageSlot);
        }
        vkDestroyImageView(device, view, nullptr);
        vmaDestroyImage(allocator, vkImage, allocation);
    });
}

} // namespace vcpt::rhi
