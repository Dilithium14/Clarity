#pragma once

#include "core/Error.h"
#include "rhi/Vulkan.h"

#include <atomic>
#include <cstdint>
#include <span>
#include <string_view>

namespace vcpt::rhi {

// Counts validation messages for a whole run. The caller owns it and keeps it alive past the Instance, so messages
// raised while the device and instance are destroyed still count. Any message is a failure.
struct ValidationStats {
    std::atomic<uint32_t> warnings{0};
    std::atomic<uint32_t> errors{0};

    uint32_t total() const { return warnings.load() + errors.load(); }
};

struct InstanceDesc {
    std::string_view applicationName;
    // Instance extensions the window system needs for presentation; empty when headless.
    std::span<const char* const> windowExtensions;
    // Khronos validation plus synchronization validation, on by default in every development build.
    bool enableValidation = true;
    // Without the layer installed (no Vulkan SDK), run without validation and log it instead of failing: a user's
    // build runs as the README says. Tests and an explicit --validation keep it required.
    bool validationOptional = false;
    // The layer's GPU-assisted validation as well: shaders are instrumented to check buffer device address and
    // descriptor accesses out of bounds, and shared memory races. Several times slower; for audits, not every run.
    bool gpuAssistedValidation = false;
    // Receives every validation message. Required when validation is enabled.
    ValidationStats* validationStats = nullptr;
};

// The Vulkan instance, with a debug messenger that logs every warning and error from the loader and the layers.
class Instance {
public:
    static Result<Instance> create(const InstanceDesc& desc);

    Instance(Instance&& other) noexcept;
    Instance& operator=(Instance&& other) noexcept;
    Instance(const Instance&) = delete;
    Instance& operator=(const Instance&) = delete;
    ~Instance();

    VkInstance handle() const { return m_instance; }
    // VK_KHR_get_surface_capabilities2 is enabled: VK_EXT_full_screen_exclusive depends on it.
    bool surfaceCapabilities2() const { return m_surfaceCapabilities2; }
    // Validation is on: asked for, and (when optional) installed.
    bool validation() const { return m_validation; }

private:
    Instance() = default;
    void destroy();

    VkInstance m_instance = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT m_messenger = VK_NULL_HANDLE;
    bool m_surfaceCapabilities2 = false;
    bool m_validation = false;
};

} // namespace vcpt::rhi
