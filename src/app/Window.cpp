#include "app/Window.h"

#include "rhi/Instance.h"

#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>

#include <string>
#include <utility>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace vcpt::app {

Result<Window> Window::create(std::string_view title, int width, int height) {
    if (!SDL_InitSubSystem(SDL_INIT_VIDEO)) {
        return makeError("SDL video initialization failed: {}", SDL_GetError());
    }
    const std::string titleString(title);
    SDL_Window* window = SDL_CreateWindow(titleString.c_str(), width, height,
                                          SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY);
    if (window == nullptr) {
        auto error = makeError("SDL_CreateWindow failed: {}", SDL_GetError());
        SDL_QuitSubSystem(SDL_INIT_VIDEO);
        return error;
    }
    return Window(window);
}

Window::Window(Window&& other) noexcept : m_window(std::exchange(other.m_window, nullptr)) {}

Window& Window::operator=(Window&& other) noexcept {
    if (this != &other) {
        destroy();
        m_window = std::exchange(other.m_window, nullptr);
    }
    return *this;
}

Window::~Window() {
    destroy();
}

void Window::destroy() {
    if (m_window != nullptr) {
        SDL_DestroyWindow(m_window);
        SDL_QuitSubSystem(SDL_INIT_VIDEO);
        m_window = nullptr;
    }
}

std::span<const char* const> Window::vulkanInstanceExtensions() const {
    Uint32 count = 0;
    const char* const* names = SDL_Vulkan_GetInstanceExtensions(&count);
    if (names == nullptr) {
        return {};
    }
    return {names, count};
}

Result<rhi::Surface> Window::createSurface(const rhi::Instance& instance) const {
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    if (!SDL_Vulkan_CreateSurface(m_window, instance.handle(), nullptr, &surface)) {
        return makeError("SDL_Vulkan_CreateSurface failed: {}", SDL_GetError());
    }
    return rhi::Surface::adopt(instance, surface);
}

VkExtent2D Window::pixelExtent() const {
    int width = 0;
    int height = 0;
    const bool minimized = (SDL_GetWindowFlags(m_window) & SDL_WINDOW_MINIMIZED) != 0;
    if (minimized || !SDL_GetWindowSizeInPixels(m_window, &width, &height)) {
        return {};
    }
    return {.width = static_cast<uint32_t>(width), .height = static_cast<uint32_t>(height)};
}

void Window::setSize(int width, int height) {
    SDL_SetWindowSize(m_window, width, height);
    SDL_SyncWindow(m_window);
}

void Window::setFullscreen(bool fullscreen) {
    // A null mode is SDL's borderless desktop fullscreen: the display keeps its mode, and exclusivity comes from the
    // swapchain, not a mode change.
    SDL_SetWindowFullscreenMode(m_window, nullptr);
    SDL_SetWindowFullscreen(m_window, fullscreen);
    SDL_SyncWindow(m_window);
}

bool Window::fullscreen() const {
    return (SDL_GetWindowFlags(m_window) & SDL_WINDOW_FULLSCREEN) != 0;
}

void* Window::monitorHandle() const {
#ifdef _WIN32
    auto* hwnd = static_cast<HWND>(
        SDL_GetPointerProperty(SDL_GetWindowProperties(m_window), SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr));
    return hwnd != nullptr ? MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST) : nullptr;
#else
    return nullptr;
#endif
}

bool Window::pumpEvents(const EventObserver& observer) {
    bool keepRunning = true;
    SDL_Event event;
    while (SDL_PollEvent(&event)) {
        if (observer && observer(event)) {
            keepRunning = false;
        }
        if (event.type == SDL_EVENT_QUIT || event.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED) {
            keepRunning = false;
        }
    }
    return keepRunning;
}

} // namespace vcpt::app
