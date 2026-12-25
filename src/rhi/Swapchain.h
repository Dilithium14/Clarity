#pragma once

#include "core/Error.h"
#include "rhi/Vulkan.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace vcpt::rhi {

class Device;
class Surface;

// The swapchain for the window's surface. The format is 8-bit UNORM, never _SRGB: the post pass encodes sRGB itself
// (with dithering), and ImGui's colors are already sRGB values. Present mode is FIFO.
//
// Each image has its own present semaphore, signaled by the submit that renders the image and waited on by its
// present. A semaphore is reused only when the same image is acquired again, which guarantees its previous present
// has consumed it.
//
// Exclusive fullscreen (VK_EXT_full_screen_exclusive, Windows): given the window's monitor, the swapchain is created
// application-controlled and acquires exclusive access right away. If Windows refuses (the window isn't focused or
// doesn't cover the monitor), it is rebuilt as an ordinary swapchain, and exclusive() says so. Losing the mode later
// (Alt-Tab) reads as out of date, and the rebuild tries again.
class Swapchain {
public:
    static Result<std::unique_ptr<Swapchain>> create(const Device& device, const Surface& surface, VkExtent2D extent);

    Swapchain(const Swapchain&) = delete;
    Swapchain& operator=(const Swapchain&) = delete;
    Swapchain(Swapchain&&) = delete;
    Swapchain& operator=(Swapchain&&) = delete;
    ~Swapchain();

    // Rebuilds the swapchain for a new size. The caller must make sure the device is idle first.
    Result<> recreate(VkExtent2D extent);

    // Acquires the next image and signals `acquired` when the image is ready. Returns nullopt when the swapchain is
    // out of date and must be recreated before rendering.
    Result<std::optional<uint32_t>> acquire(VkSemaphore acquired);

    // Presents the image after its present semaphore is signaled. Returns true when the swapchain should be recreated
    // (out of date or suboptimal).
    Result<bool> present(VkQueue queue, uint32_t imageIndex);

    // The monitor (a Win32 HMONITOR) to hold exclusively from the next rebuild on; nullptr for an ordinary swapchain.
    void setExclusiveMonitor(void* monitor) { m_exclusiveMonitor = monitor; }
    // The GPU and loader offer exclusive fullscreen.
    bool supportsExclusive() const { return m_supportsExclusive; }
    // The swapchain holds exclusive fullscreen now.
    bool exclusive() const { return m_exclusive; }

    VkFormat format() const { return m_format.format; }
    VkExtent2D extent() const { return m_extent; }
    uint32_t minImageCount() const { return m_minImageCount; }
    uint32_t imageCount() const { return static_cast<uint32_t>(m_images.size()); }
    VkImage image(uint32_t index) const { return m_images[index]; }
    VkImageView view(uint32_t index) const { return m_views[index]; }
    VkSemaphore presentSemaphore(uint32_t index) const { return m_presentSemaphores[index]; }

private:
    Swapchain(VkDevice device, VkPhysicalDevice physicalDevice, VkSurfaceKHR surface)
        : m_device(device)
        , m_physicalDevice(physicalDevice)
        , m_surface(surface) {}
    Result<> build(VkExtent2D extent);
    Result<> buildSwapchain(VkExtent2D extent, bool exclusive);
    bool acquireExclusive();
    void destroyViews();

    VkDevice m_device = VK_NULL_HANDLE;
    VkPhysicalDevice m_physicalDevice = VK_NULL_HANDLE;
    VkSurfaceKHR m_surface = VK_NULL_HANDLE;
    VkSwapchainKHR m_swapchain = VK_NULL_HANDLE;
    VkSurfaceFormatKHR m_format{};
    VkExtent2D m_extent{};
    uint32_t m_minImageCount = 0;
    std::vector<VkImage> m_images;
    std::vector<VkImageView> m_views;
    // Grows to the largest image count seen and is kept across recreation; destroyed with the swapchain.
    std::vector<VkSemaphore> m_presentSemaphores;
    void* m_exclusiveMonitor = nullptr;
    bool m_supportsExclusive = false;
    bool m_exclusive = false;
};

} // namespace vcpt::rhi
