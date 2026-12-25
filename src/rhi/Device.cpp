#include "rhi/Device.h"

#include "core/Log.h"
#include "core/Strings.h"
#include "rhi/DebugUtils.h"
#include "rhi/Instance.h"
#include "rhi/Surface.h"
#include "rhi/Vma.h"

#include <algorithm>
#include <array>
#include <format>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace vcpt::rhi {

namespace {

// One GPU, described once, with everything selection and device creation need.
struct Candidate {
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    DeviceSupport support;
    VkPhysicalDeviceType type = VK_PHYSICAL_DEVICE_TYPE_OTHER;
    uint32_t queueFamily = 0;
    uint64_t deviceLocalBytes = 0;
    std::string driverInfo;
};

std::string_view toString(VkPhysicalDeviceType type) {
    switch (type) {
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
        return "discrete";
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
        return "integrated";
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
        return "virtual";
    case VK_PHYSICAL_DEVICE_TYPE_CPU:
        return "CPU";
    default:
        return "other";
    }
}

Result<std::vector<std::string>> enumerateDeviceExtensions(VkPhysicalDevice physicalDevice) {
    uint32_t count = 0;
    VCPT_VK_TRY(vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &count, nullptr));
    std::vector<VkExtensionProperties> properties(count);
    VCPT_VK_TRY(vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &count, properties.data()));
    std::vector<std::string> names;
    names.reserve(count);
    for (const VkExtensionProperties& property : properties) {
        names.emplace_back(property.extensionName);
    }
    return names;
}

// The first queue family with graphics and compute that can also present to the surface, if there is one.
Result<std::optional<uint32_t>> findUniversalQueueFamily(VkPhysicalDevice physicalDevice, const Surface* surface) {
    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &count, families.data());

    constexpr VkQueueFlags kUniversal = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
    for (uint32_t index = 0; index < count; ++index) {
        if ((families[index].queueFlags & kUniversal) != kUniversal) {
            continue;
        }
        if (surface != nullptr) {
            VkBool32 canPresent = VK_FALSE;
            VCPT_VK_TRY(vkGetPhysicalDeviceSurfaceSupportKHR(physicalDevice, index, surface->handle(), &canPresent));
            if (canPresent != VK_TRUE) {
                continue;
            }
        }
        return index;
    }
    return std::nullopt;
}

Result<Candidate> describe(VkPhysicalDevice physicalDevice, const Surface* surface) {
    Candidate candidate{.physicalDevice = physicalDevice};

    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(physicalDevice, &properties);
    candidate.support.name = properties.deviceName;
    candidate.support.apiVersion = properties.apiVersion;
    candidate.type = properties.deviceType;

    // The Vulkan 1.2 properties struct may only be chained on a 1.2+ GPU.
    if (properties.apiVersion >= VK_API_VERSION_1_2) {
        VkPhysicalDeviceVulkan12Properties vulkan12{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES};
        VkPhysicalDeviceProperties2 properties2{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                                                .pNext = &vulkan12};
        vkGetPhysicalDeviceProperties2(physicalDevice, &properties2);
        candidate.driverInfo = vulkan12.driverInfo;
    }

    auto extensions = enumerateDeviceExtensions(physicalDevice);
    if (!extensions) {
        return std::unexpected(extensions.error());
    }
    candidate.support.extensions = std::move(*extensions);

    vkGetPhysicalDeviceFeatures2(physicalDevice,
                                 candidate.support.features.link(properties.apiVersion, candidate.support.extensions));

    const auto queueFamily = findUniversalQueueFamily(physicalDevice, surface);
    if (!queueFamily) {
        return std::unexpected(queueFamily.error());
    }
    candidate.support.hasUniversalQueue = queueFamily->has_value();
    candidate.queueFamily = queueFamily->value_or(0);

    VkPhysicalDeviceMemoryProperties memory{};
    vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memory);
    for (const VkMemoryHeap& heap : std::span(memory.memoryHeaps, memory.memoryHeapCount)) {
        if ((heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) {
            candidate.deviceLocalBytes = std::max(candidate.deviceLocalBytes, heap.size);
        }
    }
    return candidate;
}

// Discrete GPUs first, then the most device-local memory.
bool isBetter(const Candidate& a, const Candidate& b) {
    const bool aDiscrete = a.type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
    const bool bDiscrete = b.type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
    if (aDiscrete != bDiscrete) {
        return aDiscrete;
    }
    return a.deviceLocalBytes > b.deviceLocalBytes;
}

std::string_view yesNo(bool value) {
    return value ? "yes" : "no";
}

} // namespace

Result<Device> Device::create(const Instance& instance, const Surface* surface) {
    uint32_t count = 0;
    VCPT_VK_TRY(vkEnumeratePhysicalDevices(instance.handle(), &count, nullptr));
    std::vector<VkPhysicalDevice> physicalDevices(count);
    VCPT_VK_TRY(vkEnumeratePhysicalDevices(instance.handle(), &count, physicalDevices.data()));
    if (physicalDevices.empty()) {
        return makeError("no Vulkan GPU was found. Is the GPU driver installed?");
    }

    std::optional<Candidate> best;
    std::vector<std::string> rejections;
    for (VkPhysicalDevice physicalDevice : physicalDevices) {
        auto candidate = describe(physicalDevice, surface);
        if (!candidate) {
            return std::unexpected(candidate.error());
        }
        const std::vector<std::string> missing = findMissingRequirements(candidate->support);
        if (!missing.empty()) {
            rejections.push_back(std::format("{}: missing {}", candidate->support.name, join(missing, ", ")));
            continue;
        }
        if (!best || isBetter(*candidate, *best)) {
            best = std::move(*candidate);
        }
    }
    if (!best) {
        return makeError("no GPU meets the requirements (Vulkan 1.4 with hardware ray queries).\n  {}",
                         join(rejections, "\n  "));
    }

    DeviceCapabilities capabilities = findCapabilities(best->support);
    // The extension depends on an instance extension, which the loader may lack.
    capabilities.fullScreenExclusive = capabilities.fullScreenExclusive && instance.surfaceCapabilities2();
    std::vector<std::string> extensions(requiredExtensions().begin(), requiredExtensions().end());
    FeatureChain features;
    for (const FeatureRequirement& requirement : requiredFeatures()) {
        requirement.field(features) = VK_TRUE;
    }
    for (const OptionalExtension& optional : optionalExtensions()) {
        if (capabilities.*optional.capability) {
            extensions.emplace_back(optional.name);
            if (optional.feature != nullptr) {
                optional.feature(features) = VK_TRUE;
            }
        }
    }
    std::vector<const char*> extensionNames;
    extensionNames.reserve(extensions.size());
    for (const std::string& extension : extensions) {
        extensionNames.push_back(extension.c_str());
    }

    const float queuePriority = 1.0F;
    const VkDeviceQueueCreateInfo queueInfo{
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = best->queueFamily,
        .queueCount = 1,
        .pQueuePriorities = &queuePriority,
    };
    const VkDeviceCreateInfo createInfo{
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = features.link(best->support.apiVersion, extensions),
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &queueInfo,
        .enabledExtensionCount = static_cast<uint32_t>(extensionNames.size()),
        .ppEnabledExtensionNames = extensionNames.data(),
    };

    Device device;
    VCPT_VK_TRY(vkCreateDevice(best->physicalDevice, &createInfo, nullptr, &device.m_device));
    volkLoadDevice(device.m_device);
    vkGetDeviceQueue(device.m_device, best->queueFamily, 0, &device.m_queue);
    device.m_physicalDevice = best->physicalDevice;
    device.m_queueFamily = best->queueFamily;
    device.m_capabilities = capabilities;
    device.m_name = best->support.name;
    VkPhysicalDeviceAccelerationStructurePropertiesKHR accelerationStructure{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
    VkPhysicalDeviceProperties2 properties{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                                           .pNext = &accelerationStructure};
    vkGetPhysicalDeviceProperties2(best->physicalDevice, &properties);
    device.m_limits = DeviceLimits{
        .accelerationStructureScratchAlignment = accelerationStructure.minAccelerationStructureScratchOffsetAlignment,
        .maxPrimitiveCount = accelerationStructure.maxPrimitiveCount,
        .maxInstanceCount = accelerationStructure.maxInstanceCount,
    };
    setName(device.m_device, device.m_queue, "universal queue");

    VmaAllocatorCreateFlags allocatorFlags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
    if (capabilities.memoryBudget) {
        allocatorFlags |= VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT;
    }
    VmaAllocatorCreateInfo allocatorInfo{
        .flags = allocatorFlags,
        .physicalDevice = device.m_physicalDevice,
        .device = device.m_device,
        .instance = instance.handle(),
        .vulkanApiVersion = kMinimumVulkanVersion,
    };
    VmaVulkanFunctions vulkanFunctions{};
    VCPT_VK_TRY(vmaImportVulkanFunctionsFromVolk(&allocatorInfo, &vulkanFunctions));
    allocatorInfo.pVulkanFunctions = &vulkanFunctions;
    VCPT_VK_TRY(vmaCreateAllocator(&allocatorInfo, &device.m_allocator));

    constexpr uint64_t kBytesPerMiB = 1024ULL * 1024ULL;
    const uint32_t api = best->support.apiVersion;
    log::info("GPU: {} ({}, Vulkan {}.{}.{}, driver {}, {} MiB device-local)", best->support.name, toString(best->type),
              VK_API_VERSION_MAJOR(api), VK_API_VERSION_MINOR(api), VK_API_VERSION_PATCH(api), best->driverInfo,
              best->deviceLocalBytes / kBytesPerMiB);
    log::info("optional extensions: position fetch {}, opacity micromap {}, memory budget {}, shader clock {}, "
              "exclusive fullscreen {}",
              yesNo(capabilities.rayTracingPositionFetch), yesNo(capabilities.opacityMicromap),
              yesNo(capabilities.memoryBudget), yesNo(capabilities.shaderClock),
              yesNo(capabilities.fullScreenExclusive));
    return device;
}

Device::Device(Device&& other) noexcept
    : m_physicalDevice(std::exchange(other.m_physicalDevice, VK_NULL_HANDLE))
    , m_device(std::exchange(other.m_device, VK_NULL_HANDLE))
    , m_queue(std::exchange(other.m_queue, VK_NULL_HANDLE))
    , m_queueFamily(other.m_queueFamily)
    , m_allocator(std::exchange(other.m_allocator, nullptr))
    , m_capabilities(other.m_capabilities)
    , m_limits(other.m_limits)
    , m_name(std::move(other.m_name)) {}

Device& Device::operator=(Device&& other) noexcept {
    if (this != &other) {
        destroy();
        m_physicalDevice = std::exchange(other.m_physicalDevice, VK_NULL_HANDLE);
        m_device = std::exchange(other.m_device, VK_NULL_HANDLE);
        m_queue = std::exchange(other.m_queue, VK_NULL_HANDLE);
        m_queueFamily = other.m_queueFamily;
        m_allocator = std::exchange(other.m_allocator, nullptr);
        m_capabilities = other.m_capabilities;
        m_limits = other.m_limits;
        m_name = std::move(other.m_name);
    }
    return *this;
}

Device::~Device() {
    destroy();
}

uint64_t Device::allocatedBytes() const {
    std::array<VmaBudget, VK_MAX_MEMORY_HEAPS> budgets{};
    vmaGetHeapBudgets(m_allocator, budgets.data());
    uint64_t total = 0;
    for (const VmaBudget& budget : budgets) {
        total += budget.statistics.allocationBytes;
    }
    return total;
}

Device::VideoMemory Device::videoMemory() const {
    std::array<VmaBudget, VK_MAX_MEMORY_HEAPS> budgets{};
    vmaGetHeapBudgets(m_allocator, budgets.data());
    const VkPhysicalDeviceMemoryProperties* properties = nullptr;
    vmaGetMemoryProperties(m_allocator, &properties);
    VideoMemory memory;
    for (uint32_t heap = 0; heap < properties->memoryHeapCount; ++heap) {
        if ((properties->memoryHeaps[heap].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) {
            memory.usage += budgets[heap].usage;
            memory.budget += budgets[heap].budget;
        }
    }
    return memory;
}

Result<> Device::waitIdle() const {
    VCPT_VK_TRY(vkDeviceWaitIdle(m_device));
    return {};
}

void Device::destroy() {
    if (m_device == VK_NULL_HANDLE) {
        return;
    }
    if (const VkResult result = vkDeviceWaitIdle(m_device); result != VK_SUCCESS) {
        log::error("vkDeviceWaitIdle failed while destroying the device: {}", rhi::toString(result));
    }
    if (m_allocator != nullptr) {
        vmaDestroyAllocator(m_allocator);
        m_allocator = nullptr;
    }
    vkDestroyDevice(m_device, nullptr);
    m_device = VK_NULL_HANDLE;
}

} // namespace vcpt::rhi
