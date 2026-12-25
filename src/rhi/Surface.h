#pragma once

#include "rhi/Vulkan.h"

namespace vcpt::rhi {

class Instance;

// A presentation surface. The window system creates it; the RHI owns and destroys it. The Instance must outlive it.
class Surface {
public:
    // Takes ownership of a surface created for this instance.
    static Surface adopt(const Instance& instance, VkSurfaceKHR surface);

    Surface(Surface&& other) noexcept;
    Surface& operator=(Surface&& other) noexcept;
    Surface(const Surface&) = delete;
    Surface& operator=(const Surface&) = delete;
    ~Surface();

    VkSurfaceKHR handle() const { return m_surface; }

private:
    Surface(VkInstance instance, VkSurfaceKHR surface) : m_instance(instance), m_surface(surface) {}
    void destroy();

    VkInstance m_instance = VK_NULL_HANDLE;
    VkSurfaceKHR m_surface = VK_NULL_HANDLE;
};

} // namespace vcpt::rhi
