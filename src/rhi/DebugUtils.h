#pragma once

// Object names and command labels through VK_EXT_debug_utils, so validation messages, RenderDoc and Nsight show
// readable names. The plan names every object at creation.

#include "rhi/Vulkan.h"

#include <cstdint>
#include <string_view>

namespace vcpt::rhi {

// Non-dispatchable handles are pointers only on 64-bit targets, which is what setName relies on.
static_assert(sizeof(void*) == sizeof(uint64_t), "Vulkan Clarity targets 64-bit platforms only");

template <typename Handle>
struct ObjectTypeOf;

#define VCPT_OBJECT_TYPE(HandleType, objectType)                                                                       \
    template <>                                                                                                        \
    struct ObjectTypeOf<HandleType> {                                                                                  \
        static constexpr VkObjectType kType = objectType;                                                              \
    }

VCPT_OBJECT_TYPE(VkQueue, VK_OBJECT_TYPE_QUEUE);
VCPT_OBJECT_TYPE(VkSemaphore, VK_OBJECT_TYPE_SEMAPHORE);
VCPT_OBJECT_TYPE(VkFence, VK_OBJECT_TYPE_FENCE);
VCPT_OBJECT_TYPE(VkCommandPool, VK_OBJECT_TYPE_COMMAND_POOL);
VCPT_OBJECT_TYPE(VkCommandBuffer, VK_OBJECT_TYPE_COMMAND_BUFFER);
VCPT_OBJECT_TYPE(VkBuffer, VK_OBJECT_TYPE_BUFFER);
VCPT_OBJECT_TYPE(VkImage, VK_OBJECT_TYPE_IMAGE);
VCPT_OBJECT_TYPE(VkImageView, VK_OBJECT_TYPE_IMAGE_VIEW);
VCPT_OBJECT_TYPE(VkSampler, VK_OBJECT_TYPE_SAMPLER);
VCPT_OBJECT_TYPE(VkSwapchainKHR, VK_OBJECT_TYPE_SWAPCHAIN_KHR);
VCPT_OBJECT_TYPE(VkPipeline, VK_OBJECT_TYPE_PIPELINE);
VCPT_OBJECT_TYPE(VkPipelineLayout, VK_OBJECT_TYPE_PIPELINE_LAYOUT);
VCPT_OBJECT_TYPE(VkPipelineCache, VK_OBJECT_TYPE_PIPELINE_CACHE);
VCPT_OBJECT_TYPE(VkShaderModule, VK_OBJECT_TYPE_SHADER_MODULE);
VCPT_OBJECT_TYPE(VkDescriptorSetLayout, VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT);
VCPT_OBJECT_TYPE(VkDescriptorPool, VK_OBJECT_TYPE_DESCRIPTOR_POOL);
VCPT_OBJECT_TYPE(VkDescriptorSet, VK_OBJECT_TYPE_DESCRIPTOR_SET);
VCPT_OBJECT_TYPE(VkQueryPool, VK_OBJECT_TYPE_QUERY_POOL);
VCPT_OBJECT_TYPE(VkAccelerationStructureKHR, VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR);

#undef VCPT_OBJECT_TYPE

void setObjectName(VkDevice device, VkObjectType type, uint64_t handle, std::string_view name);

template <typename Handle>
void setName(VkDevice device, Handle handle, std::string_view name) {
    setObjectName(device, ObjectTypeOf<Handle>::kType, reinterpret_cast<uint64_t>(handle), name);
}

// Labels the commands recorded during its lifetime, for captures and validation messages.
class ScopedCommandLabel {
public:
    ScopedCommandLabel(VkCommandBuffer commandBuffer, std::string_view name);
    ~ScopedCommandLabel();

    ScopedCommandLabel(const ScopedCommandLabel&) = delete;
    ScopedCommandLabel& operator=(const ScopedCommandLabel&) = delete;
    ScopedCommandLabel(ScopedCommandLabel&&) = delete;
    ScopedCommandLabel& operator=(ScopedCommandLabel&&) = delete;

private:
    VkCommandBuffer m_commandBuffer;
};

} // namespace vcpt::rhi
