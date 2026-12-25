#include "rhi/DeviceRequirements.h"

#include "core/Strings.h"

#include <array>
#include <format>

namespace vcpt::rhi {

namespace {

// A FeatureRequirement for one field of a FeatureChain member, named "<member>.<field>".
#define VCPT_FEATURE(member, field)                                                                                    \
    FeatureRequirement {                                                                                               \
        #member "." #field, [](FeatureChain& chain) -> VkBool32& {                                                     \
            return chain.member.field;                                                                                 \
        }                                                                                                              \
    }

constexpr std::array kRequiredFeatures = {
    // Vulkan 1.3 core: dynamic rendering, synchronization2, subgroup size control.
    VCPT_FEATURE(vulkan13, dynamicRendering),
    VCPT_FEATURE(vulkan13, synchronization2),
    VCPT_FEATURE(vulkan13, subgroupSizeControl),
    VCPT_FEATURE(vulkan13, computeFullSubgroups),
    // Timeline semaphores, buffer device address, scalar block layout.
    VCPT_FEATURE(vulkan12, timelineSemaphore),
    VCPT_FEATURE(vulkan12, bufferDeviceAddress),
    VCPT_FEATURE(vulkan12, scalarBlockLayout),
    // Descriptor indexing for the bindless set: large, partially bound arrays updated after bind.
    VCPT_FEATURE(vulkan12, descriptorIndexing),
    VCPT_FEATURE(vulkan12, runtimeDescriptorArray),
    VCPT_FEATURE(vulkan12, descriptorBindingPartiallyBound),
    VCPT_FEATURE(vulkan12, descriptorBindingSampledImageUpdateAfterBind),
    VCPT_FEATURE(vulkan12, descriptorBindingStorageImageUpdateAfterBind),
    VCPT_FEATURE(vulkan12, shaderSampledImageArrayNonUniformIndexing),
    VCPT_FEATURE(vulkan12, shaderStorageImageArrayNonUniformIndexing),
    // New bindless slots are written while earlier frames that don't use them are still in flight.
    VCPT_FEATURE(vulkan12, descriptorBindingUpdateUnusedWhilePending),
    // Storage images declared without a format qualifier, so one bindless array serves every float format.
    VCPT_FEATURE(core.features, shaderStorageImageReadWithoutFormat),
    VCPT_FEATURE(core.features, shaderStorageImageWriteWithoutFormat),
    // 64-bit integers in shaders: buffer device addresses travel as uint64.
    VCPT_FEATURE(core.features, shaderInt64),
    // Cooked textures are BC5, BC6H and BC7 (decision 0007).
    VCPT_FEATURE(core.features, textureCompressionBC),
    // Anisotropic texture filtering at primary hits (decision 0062).
    VCPT_FEATURE(core.features, samplerAnisotropy),
    // 16-bit storage.
    VCPT_FEATURE(vulkan11, storageBuffer16BitAccess),
    // Acceleration structures, and ray queries for all tracing.
    VCPT_FEATURE(accelerationStructure, accelerationStructure),
    VCPT_FEATURE(rayQuery, rayQuery),
};

#undef VCPT_FEATURE

// 32-bit integer buffer atomics, also in the plan's table, are core in compute shaders and have no feature bit.
constexpr std::array kRequiredExtensions = {
    VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
    VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
    VK_KHR_RAY_QUERY_EXTENSION_NAME,
    VK_KHR_SWAPCHAIN_EXTENSION_NAME,
};

constexpr std::array kOptionalExtensions = {
    OptionalExtension{
        .name = VK_KHR_RAY_TRACING_POSITION_FETCH_EXTENSION_NAME,
        .capability = &DeviceCapabilities::rayTracingPositionFetch,
        .feature = [](FeatureChain& chain) -> VkBool32& { return chain.positionFetch.rayTracingPositionFetch; },
    },
    OptionalExtension{
        .name = VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME,
        .capability = &DeviceCapabilities::opacityMicromap,
        .feature = [](FeatureChain& chain) -> VkBool32& { return chain.opacityMicromap.micromap; },
    },
    OptionalExtension{
        .name = VK_EXT_MEMORY_BUDGET_EXTENSION_NAME,
        .capability = &DeviceCapabilities::memoryBudget,
        .feature = nullptr,
    },
    OptionalExtension{
        .name = VK_KHR_SHADER_CLOCK_EXTENSION_NAME,
        .capability = &DeviceCapabilities::shaderClock,
        .feature = [](FeatureChain& chain) -> VkBool32& { return chain.shaderClock.shaderSubgroupClock; },
    },
    OptionalExtension{
        .name = VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME,
        .capability = &DeviceCapabilities::pipelineExecutableInfo,
        .feature = [](FeatureChain& chain) -> VkBool32& { return chain.pipelineExecutableInfo.pipelineExecutableInfo; },
    },
    OptionalExtension{
        // Its name macro lives in vulkan_win32.h, which needs windows.h; the rhi includes that in Swapchain.cpp only.
        .name = "VK_EXT_full_screen_exclusive",
        .capability = &DeviceCapabilities::fullScreenExclusive,
        .feature = nullptr,
    },
};

} // namespace

VkPhysicalDeviceFeatures2* FeatureChain::link(uint32_t apiVersion, std::span<const std::string> extensions) {
    void** tail = &core.pNext;
    const auto append = [&tail](auto& features) {
        *tail = &features;
        tail = &features.pNext;
    };
    if (apiVersion >= VK_API_VERSION_1_2) {
        append(vulkan11);
        append(vulkan12);
    }
    if (apiVersion >= VK_API_VERSION_1_3) {
        append(vulkan13);
    }
    if (apiVersion >= VK_API_VERSION_1_4) {
        append(vulkan14);
    }
    if (contains(extensions, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME)) {
        append(accelerationStructure);
    }
    if (contains(extensions, VK_KHR_RAY_QUERY_EXTENSION_NAME)) {
        append(rayQuery);
    }
    if (contains(extensions, VK_KHR_RAY_TRACING_POSITION_FETCH_EXTENSION_NAME)) {
        append(positionFetch);
    }
    if (contains(extensions, VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME)) {
        append(opacityMicromap);
    }
    if (contains(extensions, VK_KHR_SHADER_CLOCK_EXTENSION_NAME)) {
        append(shaderClock);
    }
    if (contains(extensions, VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME)) {
        append(pipelineExecutableInfo);
    }
    *tail = nullptr;
    return &core;
}

std::span<const char* const> requiredExtensions() {
    return kRequiredExtensions;
}

std::span<const FeatureRequirement> requiredFeatures() {
    return kRequiredFeatures;
}

std::span<const OptionalExtension> optionalExtensions() {
    return kOptionalExtensions;
}

std::vector<std::string> findMissingRequirements(const DeviceSupport& support) {
    std::vector<std::string> missing;
    if (support.apiVersion < kMinimumVulkanVersion) {
        missing.push_back(std::format("Vulkan 1.4 (the GPU reports {}.{})", VK_API_VERSION_MAJOR(support.apiVersion),
                                      VK_API_VERSION_MINOR(support.apiVersion)));
    }
    for (const char* extension : kRequiredExtensions) {
        if (!contains(support.extensions, extension)) {
            missing.emplace_back(extension);
        }
    }
    FeatureChain features = support.features;
    for (const FeatureRequirement& requirement : kRequiredFeatures) {
        if (requirement.field(features) != VK_TRUE) {
            missing.emplace_back(requirement.name);
        }
    }
    if (!support.hasUniversalQueue) {
        missing.emplace_back("a queue family with graphics, compute and presentation");
    }
    return missing;
}

DeviceCapabilities findCapabilities(const DeviceSupport& support) {
    DeviceCapabilities capabilities;
    FeatureChain features = support.features;
    for (const OptionalExtension& optional : kOptionalExtensions) {
        const bool hasFeature = optional.feature == nullptr || optional.feature(features) == VK_TRUE;
        capabilities.*optional.capability = contains(support.extensions, optional.name) && hasFeature;
    }
    return capabilities;
}

} // namespace vcpt::rhi
