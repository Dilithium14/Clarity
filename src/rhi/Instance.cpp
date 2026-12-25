#include "rhi/Instance.h"

#include "core/Assert.h"
#include "core/Log.h"
#include "core/Strings.h"
#include "rhi/DeviceRequirements.h"

#include <algorithm>
#include <array>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vcpt::rhi {

namespace {

constexpr const char* kValidationLayer = "VK_LAYER_KHRONOS_validation";

// Logs every message. Only validation-type messages are counted: general-type ones come from the loader (stale
// layer registrations, for example) and say nothing about the engine's API use, and the layer's notice that it
// adjusted limits or features for GPU-assisted validation is its own setup.
VKAPI_ATTR VkBool32 VKAPI_CALL onDebugMessage(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                              VkDebugUtilsMessageTypeFlagsEXT types,
                                              const VkDebugUtilsMessengerCallbackDataEXT* data, void* userData) {
    const bool isError = (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) != 0;
    const char* id = data->pMessageIdName != nullptr ? data->pMessageIdName : "";
    const bool isSetupNotice = !isError && std::string_view(id) == "WARNING-Setting-Limit-Adjusted";
    const bool isValidation = (types & VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT) != 0 && !isSetupNotice;
    if (isValidation && userData != nullptr) {
        auto* stats = static_cast<ValidationStats*>(userData);
        (isError ? stats->errors : stats->warnings).fetch_add(1, std::memory_order_relaxed);
    }
    const char* message = data->pMessage != nullptr ? data->pMessage : "(no message)";
    if (isError) {
        log::error("vulkan [{}]: {}", id, message);
    } else {
        log::warning("vulkan [{}]: {}", id, message);
    }
    return VK_FALSE; // Never abort the call that raised the message.
}

Result<std::vector<std::string>> enumerateInstanceExtensions(const char* layer) {
    uint32_t count = 0;
    VCPT_VK_TRY(vkEnumerateInstanceExtensionProperties(layer, &count, nullptr));
    std::vector<VkExtensionProperties> properties(count);
    VCPT_VK_TRY(vkEnumerateInstanceExtensionProperties(layer, &count, properties.data()));
    std::vector<std::string> names;
    names.reserve(count);
    for (const VkExtensionProperties& property : properties) {
        names.emplace_back(property.extensionName);
    }
    return names;
}

Result<bool> hasInstanceLayer(std::string_view name) {
    uint32_t count = 0;
    VCPT_VK_TRY(vkEnumerateInstanceLayerProperties(&count, nullptr));
    std::vector<VkLayerProperties> layers(count);
    VCPT_VK_TRY(vkEnumerateInstanceLayerProperties(&count, layers.data()));
    for (const VkLayerProperties& layer : layers) {
        if (name == layer.layerName) {
            return true;
        }
    }
    return false;
}

} // namespace

Result<Instance> Instance::create(const InstanceDesc& desc) {
    VCPT_ASSERT(!desc.enableValidation || desc.validationStats != nullptr);

    if (volkInitialize() != VK_SUCCESS) {
        return makeError("the Vulkan loader (vulkan-1.dll) was not found. Install a current GPU driver.");
    }
    const uint32_t loaderVersion = volkGetInstanceVersion();
    if (loaderVersion < kMinimumVulkanVersion) {
        return makeError("the Vulkan loader is version {}.{}, and 1.4 or newer is required. Update the GPU driver.",
                         VK_API_VERSION_MAJOR(loaderVersion), VK_API_VERSION_MINOR(loaderVersion));
    }

    auto available = enumerateInstanceExtensions(nullptr);
    if (!available) {
        return std::unexpected(available.error());
    }

    std::vector<const char*> layers;
    std::vector<const char*> extensions;
    const auto addExtension = [&extensions](const char* name) {
        if (std::ranges::none_of(extensions, [name](const char* added) { return std::string_view(added) == name; })) {
            extensions.push_back(name);
        }
    };
    for (const char* extension : desc.windowExtensions) {
        addExtension(extension);
    }
    // VK_KHR_surface even when headless: the device always enables VK_KHR_swapchain, which depends on it, so headless
    // and windowed runs create the same device.
    addExtension(VK_KHR_SURFACE_EXTENSION_NAME);
    addExtension(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    // Optional, for exclusive fullscreen (VK_EXT_full_screen_exclusive depends on it); headless too, for the same
    // device.
    const bool surfaceCapabilities2 = contains(*available, VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME);
    if (surfaceCapabilities2) {
        addExtension(VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME);
    }

    bool validation = desc.enableValidation;
    if (validation) {
        const auto hasLayer = hasInstanceLayer(kValidationLayer);
        if (!hasLayer) {
            return std::unexpected(hasLayer.error());
        }
        if (!*hasLayer && desc.validationOptional) {
            log::warning("{} is not installed, so this run has no validation. For bug reports, install the Vulkan "
                         "SDK and run with --validation.",
                         kValidationLayer);
            validation = false;
        } else if (!*hasLayer) {
            return makeError("{} is not installed. Install the Vulkan SDK, or run with --no-validation.",
                             kValidationLayer);
        }
    }
    if (validation) {
        auto layerExtensions = enumerateInstanceExtensions(kValidationLayer);
        if (!layerExtensions) {
            return std::unexpected(layerExtensions.error());
        }
        if (!contains(*layerExtensions, VK_EXT_LAYER_SETTINGS_EXTENSION_NAME)) {
            return makeError("{} lacks {}, which turns on synchronization validation. Update the Vulkan SDK.",
                             kValidationLayer, VK_EXT_LAYER_SETTINGS_EXTENSION_NAME);
        }
        layers.push_back(kValidationLayer);
        addExtension(VK_EXT_LAYER_SETTINGS_EXTENSION_NAME);
        available->insert(available->end(), layerExtensions->begin(), layerExtensions->end());
    }

    std::vector<std::string_view> missing;
    for (const char* extension : extensions) {
        if (!contains(*available, extension)) {
            missing.emplace_back(extension);
        }
    }
    if (!missing.empty()) {
        return makeError("missing Vulkan instance extensions: {}", join(missing, ", "));
    }

    // Synchronization validation is off by default in the layer; the plan runs it on every development launch.
    // GPU-assisted validation (the layer's gpuav_* settings, Vulkan SDK 1.4) checks buffer device address and
    // descriptor accesses and runs the shader sanitizer once it's enabled. Core and synchronization validation go off
    // beside it, as the layer advises: every ordinary run covers them, and GPU-AV is slow enough alone.
    const VkBool32 enabled = VK_TRUE;
    const VkBool32 disabled = VK_FALSE;
    const auto boolSetting = [](const char* name, const VkBool32& value) {
        return VkLayerSettingEXT{
            .pLayerName = kValidationLayer,
            .pSettingName = name,
            .type = VK_LAYER_SETTING_TYPE_BOOL32_EXT,
            .valueCount = 1,
            .pValues = &value,
        };
    };
    const std::array ordinarySettings{boolSetting("validate_sync", enabled)};
    const std::array gpuAssistedSettings{boolSetting("gpuav_enable", enabled), boolSetting("validate_core", disabled),
                                         boolSetting("validate_sync", disabled)};
    const std::span<const VkLayerSettingEXT> settings =
        desc.gpuAssistedValidation ? std::span<const VkLayerSettingEXT>(gpuAssistedSettings) : ordinarySettings;
    const VkLayerSettingsCreateInfoEXT layerSettings{
        .sType = VK_STRUCTURE_TYPE_LAYER_SETTINGS_CREATE_INFO_EXT,
        .settingCount = static_cast<uint32_t>(settings.size()),
        .pSettings = settings.data(),
    };

    // Chained into the instance create info as well, so messages from vkCreateInstance and vkDestroyInstance are
    // reported too.
    VkDebugUtilsMessengerCreateInfoEXT messengerInfo{
        .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,
        .pNext = validation ? &layerSettings : nullptr,
        .messageSeverity =
            VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT,
        .messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                       VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT,
        .pfnUserCallback = onDebugMessage,
        .pUserData = desc.validationStats,
    };

    const std::string applicationName(desc.applicationName);
    const VkApplicationInfo applicationInfo{
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = applicationName.c_str(),
        .applicationVersion = VK_MAKE_API_VERSION(0, 0, 1, 0),
        .pEngineName = "Vulkan Clarity",
        .engineVersion = VK_MAKE_API_VERSION(0, 0, 1, 0),
        .apiVersion = kMinimumVulkanVersion,
    };
    const VkInstanceCreateInfo createInfo{
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pNext = &messengerInfo,
        .pApplicationInfo = &applicationInfo,
        .enabledLayerCount = static_cast<uint32_t>(layers.size()),
        .ppEnabledLayerNames = layers.data(),
        .enabledExtensionCount = static_cast<uint32_t>(extensions.size()),
        .ppEnabledExtensionNames = extensions.data(),
    };

    Instance instance;
    instance.m_surfaceCapabilities2 = surfaceCapabilities2;
    instance.m_validation = validation;
    VCPT_VK_TRY(vkCreateInstance(&createInfo, nullptr, &instance.m_instance));
    volkLoadInstanceOnly(instance.m_instance);

    messengerInfo.pNext = nullptr;
    VCPT_VK_TRY(vkCreateDebugUtilsMessengerEXT(instance.m_instance, &messengerInfo, nullptr, &instance.m_messenger));

    log::info("Vulkan loader {}.{}.{}, validation {}", VK_API_VERSION_MAJOR(loaderVersion),
              VK_API_VERSION_MINOR(loaderVersion), VK_API_VERSION_PATCH(loaderVersion),
              !validation                  ? "off"
              : desc.gpuAssistedValidation ? "GPU-assisted only"
                                           : "on (core + synchronization)");
    return instance;
}

Instance::Instance(Instance&& other) noexcept
    : m_instance(std::exchange(other.m_instance, VK_NULL_HANDLE))
    , m_messenger(std::exchange(other.m_messenger, VK_NULL_HANDLE))
    , m_surfaceCapabilities2(other.m_surfaceCapabilities2)
    , m_validation(other.m_validation) {}

Instance& Instance::operator=(Instance&& other) noexcept {
    if (this != &other) {
        destroy();
        m_instance = std::exchange(other.m_instance, VK_NULL_HANDLE);
        m_messenger = std::exchange(other.m_messenger, VK_NULL_HANDLE);
        m_surfaceCapabilities2 = other.m_surfaceCapabilities2;
        m_validation = other.m_validation;
    }
    return *this;
}

Instance::~Instance() {
    destroy();
}

void Instance::destroy() {
    if (m_instance == VK_NULL_HANDLE) {
        return;
    }
    if (m_messenger != VK_NULL_HANDLE) {
        vkDestroyDebugUtilsMessengerEXT(m_instance, m_messenger, nullptr);
        m_messenger = VK_NULL_HANDLE;
    }
    vkDestroyInstance(m_instance, nullptr);
    m_instance = VK_NULL_HANDLE;
}

} // namespace vcpt::rhi
