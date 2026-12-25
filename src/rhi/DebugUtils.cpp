#include "rhi/DebugUtils.h"

#include "core/Log.h"

#include <string>

namespace vcpt::rhi {

void setObjectName(VkDevice device, VkObjectType type, uint64_t handle, std::string_view name) {
    const std::string terminated(name);
    const VkDebugUtilsObjectNameInfoEXT info{
        .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT,
        .objectType = type,
        .objectHandle = handle,
        .pObjectName = terminated.c_str(),
    };
    if (const VkResult result = vkSetDebugUtilsObjectNameEXT(device, &info); result != VK_SUCCESS) {
        log::warning("could not name Vulkan object '{}': {}", name, toString(result));
    }
}

ScopedCommandLabel::ScopedCommandLabel(VkCommandBuffer commandBuffer, std::string_view name)
    : m_commandBuffer(commandBuffer) {
    const std::string terminated(name);
    const VkDebugUtilsLabelEXT label{
        .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT,
        .pLabelName = terminated.c_str(),
    };
    vkCmdBeginDebugUtilsLabelEXT(m_commandBuffer, &label);
}

ScopedCommandLabel::~ScopedCommandLabel() {
    vkCmdEndDebugUtilsLabelEXT(m_commandBuffer);
}

} // namespace vcpt::rhi
