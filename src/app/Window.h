#pragma once

#include "core/Error.h"
#include "rhi/Surface.h"
#include "rhi/Vulkan.h"

#include <functional>
#include <span>
#include <string_view>

struct SDL_Window;
union SDL_Event;

namespace vcpt::rhi {
class Instance;
} // namespace vcpt::rhi

namespace vcpt::app {

// The application window (SDL3). Owns SDL's video subsystem for its lifetime. Nothing below the app layer depends
// on it, so the renderer and tests can run headless.
class Window {
public:
    // Sees each event first; returns true when the event asks the app to quit (the app decides which keys do, and
    // when: Escape quits from the free camera but only frees the mouse while walking).
    using EventObserver = std::function<bool(const SDL_Event&)>;

    static Result<Window> create(std::string_view title, int width, int height);

    Window(Window&& other) noexcept;
    Window& operator=(Window&& other) noexcept;
    Window(const Window&) = delete;
    Window& operator=(const Window&) = delete;
    ~Window();

    // The instance extensions SDL needs to create a surface for this window.
    std::span<const char* const> vulkanInstanceExtensions() const;

    Result<rhi::Surface> createSurface(const rhi::Instance& instance) const;

    // Handles pending events, showing each to `observer` first. Returns false once the user asks to quit: closing the
    // window, or an event the observer answers with true.
    bool pumpEvents(const EventObserver& observer);

    // The drawable size in pixels, which is what the swapchain matches. Zero while minimized.
    VkExtent2D pixelExtent() const;

    void setSize(int width, int height);

    // Borderless fullscreen on the window's display, or back to the window. Exclusive fullscreen also needs the
    // swapchain told (rhi::FrameScheduler::setExclusiveFullscreen with monitorHandle()).
    void setFullscreen(bool fullscreen);
    bool fullscreen() const;
    // The Win32 HMONITOR the window is on; nullptr elsewhere.
    void* monitorHandle() const;

    SDL_Window* handle() const { return m_window; }

private:
    explicit Window(SDL_Window* window) : m_window(window) {}
    void destroy();

    SDL_Window* m_window = nullptr;
};

} // namespace vcpt::app
