#include "rhi/Vulkan.h"

namespace vcpt::rhi {

std::string_view toString(VkResult result) {
#define VCPT_RESULT_CASE(value)                                                                                        \
    case value:                                                                                                        \
        return #value
    switch (result) {
        VCPT_RESULT_CASE(VK_SUCCESS);
        VCPT_RESULT_CASE(VK_NOT_READY);
        VCPT_RESULT_CASE(VK_TIMEOUT);
        VCPT_RESULT_CASE(VK_EVENT_SET);
        VCPT_RESULT_CASE(VK_EVENT_RESET);
        VCPT_RESULT_CASE(VK_INCOMPLETE);
        VCPT_RESULT_CASE(VK_ERROR_OUT_OF_HOST_MEMORY);
        VCPT_RESULT_CASE(VK_ERROR_OUT_OF_DEVICE_MEMORY);
        VCPT_RESULT_CASE(VK_ERROR_INITIALIZATION_FAILED);
        VCPT_RESULT_CASE(VK_ERROR_DEVICE_LOST);
        VCPT_RESULT_CASE(VK_ERROR_MEMORY_MAP_FAILED);
        VCPT_RESULT_CASE(VK_ERROR_LAYER_NOT_PRESENT);
        VCPT_RESULT_CASE(VK_ERROR_EXTENSION_NOT_PRESENT);
        VCPT_RESULT_CASE(VK_ERROR_FEATURE_NOT_PRESENT);
        VCPT_RESULT_CASE(VK_ERROR_INCOMPATIBLE_DRIVER);
        VCPT_RESULT_CASE(VK_ERROR_TOO_MANY_OBJECTS);
        VCPT_RESULT_CASE(VK_ERROR_FORMAT_NOT_SUPPORTED);
        VCPT_RESULT_CASE(VK_ERROR_FRAGMENTED_POOL);
        VCPT_RESULT_CASE(VK_ERROR_UNKNOWN);
        VCPT_RESULT_CASE(VK_ERROR_OUT_OF_POOL_MEMORY);
        VCPT_RESULT_CASE(VK_ERROR_INVALID_EXTERNAL_HANDLE);
        VCPT_RESULT_CASE(VK_ERROR_FRAGMENTATION);
        VCPT_RESULT_CASE(VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS);
        VCPT_RESULT_CASE(VK_PIPELINE_COMPILE_REQUIRED);
        VCPT_RESULT_CASE(VK_ERROR_NOT_PERMITTED);
        VCPT_RESULT_CASE(VK_ERROR_SURFACE_LOST_KHR);
        VCPT_RESULT_CASE(VK_ERROR_NATIVE_WINDOW_IN_USE_KHR);
        VCPT_RESULT_CASE(VK_SUBOPTIMAL_KHR);
        VCPT_RESULT_CASE(VK_ERROR_OUT_OF_DATE_KHR);
        VCPT_RESULT_CASE(VK_ERROR_VALIDATION_FAILED_EXT);
        VCPT_RESULT_CASE(VK_THREAD_IDLE_KHR);
        VCPT_RESULT_CASE(VK_THREAD_DONE_KHR);
        VCPT_RESULT_CASE(VK_OPERATION_DEFERRED_KHR);
        VCPT_RESULT_CASE(VK_OPERATION_NOT_DEFERRED_KHR);
    default:
        return "unrecognized VkResult";
    }
#undef VCPT_RESULT_CASE
}

std::unexpected<Error> vulkanError(VkResult result, std::string_view call) {
    return makeError("{} failed: {} ({})", call, toString(result), static_cast<int>(result));
}

} // namespace vcpt::rhi
