#pragma once

// The plan's GPU requirements (Platform baseline > Vulkan features and extensions) as data. Each table row is used
// both to check a GPU and to enable the feature on the device, so the two can never disagree.

#include "rhi/Vulkan.h"

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace vcpt::rhi {

// Vulkan 1.4 with ray queries (decision 0222).
constexpr uint32_t kMinimumVulkanVersion = VK_API_VERSION_1_4;

// Every device feature struct the engine queries or enables. A struct whose core version or extension the device
// lacks stays out of the chain, so its fields stay false.
struct FeatureChain {
    VkPhysicalDeviceFeatures2 core{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    VkPhysicalDeviceVulkan11Features vulkan11{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceVulkan12Features vulkan12{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features vulkan13{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceVulkan14Features vulkan14{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES};
    VkPhysicalDeviceAccelerationStructureFeaturesKHR accelerationStructure{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
    VkPhysicalDeviceRayQueryFeaturesKHR rayQuery{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
    VkPhysicalDeviceRayTracingPositionFetchFeaturesKHR positionFetch{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_POSITION_FETCH_FEATURES_KHR};
    VkPhysicalDeviceOpacityMicromapFeaturesEXT opacityMicromap{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPACITY_MICROMAP_FEATURES_EXT};
    VkPhysicalDeviceShaderClockFeaturesKHR shaderClock{.sType =
                                                           VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR};
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pipelineExecutableInfo{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};

    // Rebuilds the pNext chain for a device with this API version and these extensions, and returns its head.
    // The chain points into this object, so relink after copying it.
    VkPhysicalDeviceFeatures2* link(uint32_t apiVersion, std::span<const std::string> extensions);
};

// A required feature: the name reported when a GPU lacks it, and where it lives in a FeatureChain.
struct FeatureRequirement {
    std::string_view name;
    VkBool32& (*field)(FeatureChain& chain);
};

// Optional extensions, enabled when the GPU fully supports them and recorded so the renderer can branch on them.
struct DeviceCapabilities {
    bool rayTracingPositionFetch = false;
    bool opacityMicromap = false;
    bool memoryBudget = false;
    bool shaderClock = false;
    bool pipelineExecutableInfo = false;
    bool fullScreenExclusive = false; // Windows; needs the instance's VK_KHR_get_surface_capabilities2 too
};

struct OptionalExtension {
    const char* name;
    bool DeviceCapabilities::* capability;
    VkBool32& (*feature)(FeatureChain& chain); // nullptr when the extension has no feature bit
};

// What one GPU offers, gathered once from Vulkan. The requirement check is a pure function of this, so tests can
// drive it with made-up GPUs.
struct DeviceSupport {
    std::string name;
    uint32_t apiVersion = 0;
    std::vector<std::string> extensions;
    FeatureChain features;
    // A queue family with graphics and compute that can also present, when the app has a window.
    bool hasUniversalQueue = false;
};

std::span<const char* const> requiredExtensions();
std::span<const FeatureRequirement> requiredFeatures();
std::span<const OptionalExtension> optionalExtensions();

// Every requirement the GPU misses, each named so it can be looked up. Empty means the GPU is supported.
std::vector<std::string> findMissingRequirements(const DeviceSupport& support);

// The optional extensions the GPU fully supports: the extension and, where it has one, its feature bit.
DeviceCapabilities findCapabilities(const DeviceSupport& support);

} // namespace vcpt::rhi
