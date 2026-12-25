#include "rhi/Surface.h"

#include "rhi/Instance.h"

#include <utility>

namespace vcpt::rhi {

Surface Surface::adopt(const Instance& instance, VkSurfaceKHR surface) {
    return {instance.handle(), surface};
}

Surface::Surface(Surface&& other) noexcept
    : m_instance(std::exchange(other.m_instance, VK_NULL_HANDLE))
    , m_surface(std::exchange(other.m_surface, VK_NULL_HANDLE)) {}

Surface& Surface::operator=(Surface&& other) noexcept {
    if (this != &other) {
        destroy();
        m_instance = std::exchange(other.m_instance, VK_NULL_HANDLE);
        m_surface = std::exchange(other.m_surface, VK_NULL_HANDLE);
    }
    return *this;
}

Surface::~Surface() {
    destroy();
}

void Surface::destroy() {
    if (m_surface != VK_NULL_HANDLE) {
        vkDestroySurfaceKHR(m_instance, m_surface, nullptr);
        m_surface = VK_NULL_HANDLE;
    }
}

} // namespace vcpt::rhi
