#include "rhi/Swapchain.h"

#include "core/Log.h"
#include "rhi/DebugUtils.h"
#include "rhi/Device.h"
#include "rhi/Surface.h"

#include <tracy/Tracy.hpp>

#include <algorithm>
#include <array>
#include <format>
#include <limits>
#include <span>

// The exclusive fullscreen structs and commands are declared in vulkan_win32.h, which needs windows.h; only this file
// includes them, so windows.h's macros stay out of the rest of the engine.
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
// clang-format off: windows.h first, vulkan_win32.h uses its types
#include <windows.h>
#include <vulkan/vulkan_win32.h>
// clang-format on
#endif

namespace vcpt::rhi {

namespace {

// A UNORM format in the sRGB color space: the post pass writes display-encoded 8-bit color and blits it, so an _SRGB
// swapchain would encode it a second time. 8-bit first, then the 10-bit packed formats some drivers list instead.
VkSurfaceFormatKHR chooseFormat(std::span<const VkSurfaceFormatKHR> formats) {
    constexpr std::array kPreferred = {VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM,
                                       VK_FORMAT_A8B8G8R8_UNORM_PACK32, VK_FORMAT_A2B10G10R10_UNORM_PACK32,
                                       VK_FORMAT_A2R10G10B10_UNORM_PACK32};
    for (const VkFormat preferred : kPreferred) {
        for (const VkSurfaceFormatKHR& format : formats) {
            if (format.format == preferred && format.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
                return format;
            }
        }
    }
    log::warning("the window surface offers no UNORM format in the sRGB color space; using format {}, color space {}: "
                 "colors may show encoded twice",
                 static_cast<int>(formats.front().format), static_cast<int>(formats.front().colorSpace));
    return formats.front();
}

VkCompositeAlphaFlagBitsKHR chooseCompositeAlpha(VkCompositeAlphaFlagsKHR supported) {
    constexpr std::array kPreferred = {
        VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
        VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR,
        VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR,
        VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR,
    };
    for (const VkCompositeAlphaFlagBitsKHR mode : kPreferred) {
        if ((supported & mode) != 0) {
            return mode;
        }
    }
    return VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
}

} // namespace

Result<std::unique_ptr<Swapchain>> Swapchain::create(const Device& device, const Surface& surface, VkExtent2D extent) {
    std::unique_ptr<Swapchain> swapchain(new Swapchain(device.handle(), device.physicalDevice(), surface.handle()));
#ifdef _WIN32
    swapchain->m_supportsExclusive = device.capabilities().fullScreenExclusive;
#endif

    uint32_t formatCount = 0;
    VCPT_VK_TRY(vkGetPhysicalDeviceSurfaceFormatsKHR(device.physicalDevice(), surface.handle(), &formatCount, nullptr));
    std::vector<VkSurfaceFormatKHR> formats(formatCount);
    VCPT_VK_TRY(
        vkGetPhysicalDeviceSurfaceFormatsKHR(device.physicalDevice(), surface.handle(), &formatCount, formats.data()));
    if (formats.empty()) {
        return makeError("the window surface reports no formats");
    }
    swapchain->m_format = chooseFormat(formats);
    log::info("swapchain format {}, color space {}", static_cast<int>(swapchain->m_format.format),
              static_cast<int>(swapchain->m_format.colorSpace));

    if (auto built = swapchain->build(extent); !built) {
        return std::unexpected(built.error());
    }
    return swapchain;
}

Swapchain::~Swapchain() {
    destroyViews();
    for (const VkSemaphore semaphore : m_presentSemaphores) {
        vkDestroySemaphore(m_device, semaphore, nullptr);
    }
    if (m_swapchain != VK_NULL_HANDLE) {
        vkDestroySwapchainKHR(m_device, m_swapchain, nullptr);
    }
}

Result<> Swapchain::recreate(VkExtent2D extent) {
    return build(extent);
}

Result<> Swapchain::build(VkExtent2D extent) {
    const bool tryExclusive = m_exclusiveMonitor != nullptr && m_supportsExclusive;
    if (auto built = buildSwapchain(extent, tryExclusive); !built || !tryExclusive) {
        return built;
    }
    m_exclusive = acquireExclusive();
    if (m_exclusive) {
        log::info("exclusive fullscreen acquired");
        return {};
    }
    log::warning("exclusive fullscreen refused; presenting through the compositor");
    return buildSwapchain(extent, false);
}

bool Swapchain::acquireExclusive() {
#ifdef _WIN32
    const auto acquire = reinterpret_cast<PFN_vkAcquireFullScreenExclusiveModeEXT>(
        vkGetDeviceProcAddr(m_device, "vkAcquireFullScreenExclusiveModeEXT"));
    return acquire != nullptr && acquire(m_device, m_swapchain) == VK_SUCCESS;
#else
    return false;
#endif
}

Result<> Swapchain::buildSwapchain(VkExtent2D requestedExtent, bool exclusive) {
    m_exclusive = false;
    VkSurfaceCapabilitiesKHR capabilities{};
    VCPT_VK_TRY(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(m_physicalDevice, m_surface, &capabilities));

    constexpr VkImageUsageFlags kUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if ((capabilities.supportedUsageFlags & kUsage) != kUsage) {
        return makeError("the window surface can't be used as a color attachment and a transfer destination");
    }

    // A current extent of 0xFFFFFFFF means the surface takes whatever size the swapchain picks.
    VkExtent2D extent = capabilities.currentExtent;
    if (extent.width == std::numeric_limits<uint32_t>::max()) {
        extent.width =
            std::clamp(requestedExtent.width, capabilities.minImageExtent.width, capabilities.maxImageExtent.width);
        extent.height =
            std::clamp(requestedExtent.height, capabilities.minImageExtent.height, capabilities.maxImageExtent.height);
    }
    if (extent.width == 0 || extent.height == 0) {
        return makeError("can't create a swapchain for a zero-sized window");
    }

    uint32_t minImageCount = capabilities.minImageCount + 1;
    if (capabilities.maxImageCount > 0) {
        minImageCount = std::min(minImageCount, capabilities.maxImageCount);
    }

    const void* next = nullptr;
#ifdef _WIN32
    VkSurfaceFullScreenExclusiveWin32InfoEXT monitorInfo{
        // non-const: the exclusive info's pNext is void*
        .sType = VK_STRUCTURE_TYPE_SURFACE_FULL_SCREEN_EXCLUSIVE_WIN32_INFO_EXT,
        .hmonitor = static_cast<HMONITOR>(m_exclusiveMonitor),
    };
    const VkSurfaceFullScreenExclusiveInfoEXT exclusiveInfo{
        .sType = VK_STRUCTURE_TYPE_SURFACE_FULL_SCREEN_EXCLUSIVE_INFO_EXT,
        .pNext = &monitorInfo,
        .fullScreenExclusive = VK_FULL_SCREEN_EXCLUSIVE_APPLICATION_CONTROLLED_EXT,
    };
    if (exclusive) {
        next = &exclusiveInfo;
    }
#else
    static_cast<void>(exclusive); // never requested: m_supportsExclusive stays false
#endif

    const VkSwapchainKHR oldSwapchain = m_swapchain;
    const VkSwapchainCreateInfoKHR createInfo{
        .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
        .pNext = next,
        .surface = m_surface,
        .minImageCount = minImageCount,
        .imageFormat = m_format.format,
        .imageColorSpace = m_format.colorSpace,
        .imageExtent = extent,
        .imageArrayLayers = 1,
        .imageUsage = kUsage,
        .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .preTransform = capabilities.currentTransform,
        .compositeAlpha = chooseCompositeAlpha(capabilities.supportedCompositeAlpha),
        .presentMode = VK_PRESENT_MODE_FIFO_KHR,
        .clipped = VK_TRUE,
        .oldSwapchain = oldSwapchain,
    };
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    VCPT_VK_TRY(vkCreateSwapchainKHR(m_device, &createInfo, nullptr, &swapchain));

    destroyViews();
    if (oldSwapchain != VK_NULL_HANDLE) {
        vkDestroySwapchainKHR(m_device, oldSwapchain, nullptr);
    }
    m_swapchain = swapchain;
    m_extent = extent;
    m_minImageCount = minImageCount;
    setName(m_device, m_swapchain, "swapchain");

    uint32_t imageCount = 0;
    VCPT_VK_TRY(vkGetSwapchainImagesKHR(m_device, m_swapchain, &imageCount, nullptr));
    m_images.resize(imageCount);
    VCPT_VK_TRY(vkGetSwapchainImagesKHR(m_device, m_swapchain, &imageCount, m_images.data()));

    for (uint32_t index = 0; index < imageCount; ++index) {
        setName(m_device, m_images[index], std::format("swapchain image {}", index));

        const VkImageViewCreateInfo viewInfo{
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = m_images[index],
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = m_format.format,
            .subresourceRange = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .levelCount = 1, .layerCount = 1},
        };
        VkImageView view = VK_NULL_HANDLE;
        VCPT_VK_TRY(vkCreateImageView(m_device, &viewInfo, nullptr, &view));
        m_views.push_back(view);
        setName(m_device, view, std::format("swapchain view {}", index));
    }

    while (m_presentSemaphores.size() < imageCount) {
        const VkSemaphoreCreateInfo semaphoreInfo{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VkSemaphore semaphore = VK_NULL_HANDLE;
        VCPT_VK_TRY(vkCreateSemaphore(m_device, &semaphoreInfo, nullptr, &semaphore));
        setName(m_device, semaphore, std::format("present semaphore {}", m_presentSemaphores.size()));
        m_presentSemaphores.push_back(semaphore);
    }
    return {};
}

void Swapchain::destroyViews() {
    for (const VkImageView view : m_views) {
        vkDestroyImageView(m_device, view, nullptr);
    }
    m_views.clear();
}

Result<std::optional<uint32_t>> Swapchain::acquire(VkSemaphore acquired) {
    ZoneScopedN("Swapchain::acquire");
    uint32_t index = 0;
    const VkResult result = vkAcquireNextImageKHR(m_device, m_swapchain, std::numeric_limits<uint64_t>::max(), acquired,
                                                  VK_NULL_HANDLE, &index);
    // Exclusive fullscreen lost (Alt-Tab, say): rebuild, which tries to take it again.
    if (result == VK_ERROR_OUT_OF_DATE_KHR || result == VK_ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT) {
        if (result == VK_ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT) {
            m_exclusive = false;
        }
        return std::nullopt;
    }
    // VK_SUBOPTIMAL_KHR still acquires the image and signals the semaphore; present reports it for recreation.
    if (result != VK_SUCCESS && result != VK_SUBOPTIMAL_KHR) {
        return vulkanError(result, "vkAcquireNextImageKHR");
    }
    return index;
}

Result<bool> Swapchain::present(VkQueue queue, uint32_t imageIndex) {
    ZoneScopedN("Swapchain::present");
    const VkPresentInfoKHR presentInfo{
        .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
        .waitSemaphoreCount = 1,
        .pWaitSemaphores = &m_presentSemaphores[imageIndex],
        .swapchainCount = 1,
        .pSwapchains = &m_swapchain,
        .pImageIndices = &imageIndex,
    };
    const VkResult result = vkQueuePresentKHR(queue, &presentInfo);
    if (result == VK_ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT) {
        m_exclusive = false;
        return true;
    }
    if (result == VK_ERROR_OUT_OF_DATE_KHR || result == VK_SUBOPTIMAL_KHR) {
        return true;
    }
    if (result != VK_SUCCESS) {
        return vulkanError(result, "vkQueuePresentKHR");
    }
    return false;
}

} // namespace vcpt::rhi
