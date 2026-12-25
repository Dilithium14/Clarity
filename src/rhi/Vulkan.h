#pragma once

// The engine's one way into Vulkan. Every call goes through volk's function pointers, loaded when the instance and
// device are created. Other layers may see Vulkan handle types through rhi headers, but only src/rhi calls Vulkan.

#include "core/Error.h"

#include <volk.h>

#include <string_view>

namespace vcpt::rhi {

std::string_view toString(VkResult result);

// The error for a failed Vulkan call, naming the call and its result.
[[nodiscard]] std::unexpected<Error> vulkanError(VkResult result, std::string_view call);

} // namespace vcpt::rhi

// The lowest-level Vulkan error check. On any result other than VK_SUCCESS it returns an Error naming the call from
// the enclosing function, which must return a Result. Calls with other success codes (VK_SUBOPTIMAL_KHR, for
// example) check their result explicitly instead.
#define VCPT_VK_TRY(call)                                                                                              \
    do {                                                                                                               \
        if (const VkResult vcptVkResult = (call); vcptVkResult != VK_SUCCESS) {                                        \
            return ::vcpt::rhi::vulkanError(vcptVkResult, #call);                                                      \
        }                                                                                                              \
    } while (false)
