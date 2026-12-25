#include "rhi/BindlessSet.h"

#include "core/Assert.h"
#include "core/Log.h"
#include "rhi/DebugUtils.h"
#include "rhi/Device.h"
#include "rhi/FrameScheduler.h"

#include <algorithm>
#include <string_view>

namespace vcpt::rhi {

namespace {

constexpr VkDescriptorBindingFlags kBindingFlags = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
                                                   VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
                                                   VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT;

Result<> checkLimit(std::string_view what, uint32_t wanted, uint32_t limit) {
    if (wanted > limit) {
        return makeError("the bindless set needs {} {}, but the GPU allows {}", wanted, what, limit);
    }
    return {};
}

Result<> checkLimits(VkPhysicalDevice physicalDevice) {
    VkPhysicalDeviceVulkan12Properties vulkan12{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES};
    VkPhysicalDeviceProperties2 properties{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &vulkan12};
    vkGetPhysicalDeviceProperties2(physicalDevice, &properties);
    const VkPhysicalDeviceVulkan12Properties& p = vulkan12;
    for (const Result<>& check : {
             checkLimit("update-after-bind sampled images per set", kMaxSampledImages,
                        p.maxDescriptorSetUpdateAfterBindSampledImages),
             checkLimit("update-after-bind sampled images per stage", kMaxSampledImages,
                        p.maxPerStageDescriptorUpdateAfterBindSampledImages),
             checkLimit("update-after-bind storage images per set", kMaxStorageImages,
                        p.maxDescriptorSetUpdateAfterBindStorageImages),
             checkLimit("update-after-bind storage images per stage", kMaxStorageImages,
                        p.maxPerStageDescriptorUpdateAfterBindStorageImages),
             checkLimit("update-after-bind samplers per set", kMaxSamplers, p.maxDescriptorSetUpdateAfterBindSamplers),
             checkLimit("update-after-bind samplers per stage", kMaxSamplers,
                        p.maxPerStageDescriptorUpdateAfterBindSamplers),
             checkLimit("update-after-bind resources per stage", kMaxSampledImages + kMaxStorageImages + kMaxSamplers,
                        p.maxPerStageUpdateAfterBindResources),
         }) {
        if (!check) {
            return check;
        }
    }
    return {};
}

VkSamplerCreateInfo samplerInfo(VkFilter filter, VkSamplerAddressMode addressMode) {
    const VkSamplerMipmapMode mipmapMode =
        filter == VK_FILTER_NEAREST ? VK_SAMPLER_MIPMAP_MODE_NEAREST : VK_SAMPLER_MIPMAP_MODE_LINEAR;
    return VkSamplerCreateInfo{
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = filter,
        .minFilter = filter,
        .mipmapMode = mipmapMode,
        .addressModeU = addressMode,
        .addressModeV = addressMode,
        .addressModeW = addressMode,
        .maxLod = VK_LOD_CLAMP_NONE,
    };
}

} // namespace

bool BindlessSet::SlotAllocator::allocate(uint32_t& slot) {
    if (!m_free.empty()) {
        slot = m_free.back();
        m_free.pop_back();
        return true;
    }
    if (m_next >= m_capacity) {
        return false;
    }
    slot = m_next++;
    return true;
}

void BindlessSet::SlotAllocator::release(uint32_t slot) {
    VCPT_ASSERT(slot != 0 && slot < m_next);
    m_free.push_back(slot);
}

Result<std::unique_ptr<BindlessSet>> BindlessSet::create(const Device& device, FrameScheduler& frames) {
    if (auto limits = checkLimits(device.physicalDevice()); !limits) {
        return std::unexpected(limits.error());
    }
    std::unique_ptr<BindlessSet> set(new BindlessSet(device.handle(), frames));
    const VkDevice vkDevice = device.handle();

    const std::array<VkDescriptorSetLayoutBinding, 3> bindings = {{
        {
            .binding = kSampledImageBinding,
            .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            .descriptorCount = kMaxSampledImages,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        },
        {
            .binding = kStorageImageBinding,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            .descriptorCount = kMaxStorageImages,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        },
        {
            .binding = kSamplerBinding,
            .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
            .descriptorCount = kMaxSamplers,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        },
    }};
    const std::array<VkDescriptorBindingFlags, 3> bindingFlags = {kBindingFlags, kBindingFlags, kBindingFlags};
    const VkDescriptorSetLayoutBindingFlagsCreateInfo flagsInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
        .bindingCount = static_cast<uint32_t>(bindingFlags.size()),
        .pBindingFlags = bindingFlags.data(),
    };
    const VkDescriptorSetLayoutCreateInfo layoutInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .pNext = &flagsInfo,
        .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
        .bindingCount = static_cast<uint32_t>(bindings.size()),
        .pBindings = bindings.data(),
    };
    VCPT_VK_TRY(vkCreateDescriptorSetLayout(vkDevice, &layoutInfo, nullptr, &set->m_layout));
    setName(vkDevice, set->m_layout, "bindless set layout");

    const std::array<VkDescriptorPoolSize, 3> poolSizes = {{
        {.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .descriptorCount = kMaxSampledImages},
        {.type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = kMaxStorageImages},
        {.type = VK_DESCRIPTOR_TYPE_SAMPLER, .descriptorCount = kMaxSamplers},
    }};
    const VkDescriptorPoolCreateInfo poolInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT,
        .maxSets = 1,
        .poolSizeCount = static_cast<uint32_t>(poolSizes.size()),
        .pPoolSizes = poolSizes.data(),
    };
    VCPT_VK_TRY(vkCreateDescriptorPool(vkDevice, &poolInfo, nullptr, &set->m_pool));
    setName(vkDevice, set->m_pool, "bindless pool");

    const VkDescriptorSetAllocateInfo allocateInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = set->m_pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &set->m_layout,
    };
    VCPT_VK_TRY(vkAllocateDescriptorSets(vkDevice, &allocateInfo, &set->m_set));
    setName(vkDevice, set->m_set, "bindless set");

    // The standard samplers, at the slots SamplerSlot names. The anisotropic one stays within the device's limit.
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(device.physicalDevice(), &properties);
    VkSamplerCreateInfo anisotropic = samplerInfo(VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_REPEAT);
    anisotropic.anisotropyEnable = VK_TRUE;
    anisotropic.maxAnisotropy = std::min(kMaxAnisotropy, properties.limits.maxSamplerAnisotropy);
    const std::array<VkSamplerCreateInfo, kStandardSamplerCount> samplerInfos = {
        samplerInfo(VK_FILTER_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE),
        samplerInfo(VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE),
        samplerInfo(VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_REPEAT),
        anisotropic,
    };
    constexpr std::array<std::string_view, kStandardSamplerCount> kSamplerNames = {
        "point clamp sampler", "linear clamp sampler", "linear repeat sampler", "anisotropic repeat sampler"};
    std::array<VkDescriptorImageInfo, kStandardSamplerCount> samplerWrites{};
    for (uint32_t slot = 0; slot < kStandardSamplerCount; ++slot) {
        VCPT_VK_TRY(vkCreateSampler(vkDevice, &samplerInfos[slot], nullptr, &set->m_samplers[slot]));
        setName(vkDevice, set->m_samplers[slot], kSamplerNames[slot]);
        samplerWrites[slot] = VkDescriptorImageInfo{.sampler = set->m_samplers[slot]};
    }
    const VkWriteDescriptorSet write{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = set->m_set,
        .dstBinding = kSamplerBinding,
        .dstArrayElement = 0,
        .descriptorCount = kStandardSamplerCount,
        .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
        .pImageInfo = samplerWrites.data(),
    };
    vkUpdateDescriptorSets(vkDevice, 1, &write, 0, nullptr);
    return set;
}

BindlessSet::~BindlessSet() {
    if (auto idle = m_frames.waitIdle(); !idle) {
        log::error("{}", idle.error().message);
    }
    for (VkSampler sampler : m_samplers) {
        if (sampler != VK_NULL_HANDLE) {
            vkDestroySampler(m_device, sampler, nullptr);
        }
    }
    if (m_pool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(m_device, m_pool, nullptr);
    }
    if (m_layout != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(m_device, m_layout, nullptr);
    }
}

Result<uint32_t> BindlessSet::addSampledImage(VkImageView view) {
    uint32_t slot = 0;
    if (!m_sampledSlots.allocate(slot)) {
        return makeError("the bindless set's {} sampled image slots are all in use", kMaxSampledImages - 1);
    }
    writeImage(kSampledImageBinding, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, slot, view,
               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    return slot;
}

Result<uint32_t> BindlessSet::addStorageImage(VkImageView view) {
    uint32_t slot = 0;
    if (!m_storageSlots.allocate(slot)) {
        return makeError("the bindless set's {} storage image slots are all in use", kMaxStorageImages - 1);
    }
    writeImage(kStorageImageBinding, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, slot, view, VK_IMAGE_LAYOUT_GENERAL);
    return slot;
}

void BindlessSet::releaseSampledImage(uint32_t slot) {
    m_sampledSlots.release(slot);
}

void BindlessSet::releaseStorageImage(uint32_t slot) {
    m_storageSlots.release(slot);
}

void BindlessSet::writeImage(uint32_t binding, VkDescriptorType type, uint32_t slot, VkImageView view,
                             VkImageLayout layout) {
    const VkDescriptorImageInfo imageInfo{.imageView = view, .imageLayout = layout};
    const VkWriteDescriptorSet write{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = m_set,
        .dstBinding = binding,
        .dstArrayElement = slot,
        .descriptorCount = 1,
        .descriptorType = type,
        .pImageInfo = &imageInfo,
    };
    vkUpdateDescriptorSets(m_device, 1, &write, 0, nullptr);
}

} // namespace vcpt::rhi
