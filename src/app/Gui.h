#pragma once

#include "core/Error.h"

#include <memory>

struct ImFont;
union SDL_Event;

namespace vcpt::app {

class Window;

// The Dear ImGui context and its SDL3 platform backend. The Vulkan renderer backend is rhi::UiPass, which must be
// destroyed before this.
class Gui {
public:
    static Result<std::unique_ptr<Gui>> create(const Window& window);

    Gui(const Gui&) = delete;
    Gui& operator=(const Gui&) = delete;
    Gui(Gui&&) = delete;
    Gui& operator=(Gui&&) = delete;
    ~Gui();

    void processEvent(const SDL_Event& event);

    // Call after rhi::UiPass::newFrame(); starts the ImGui frame.
    void newFrame();

    // Plex Mono SemiBold for section titles, or nullptr when the fonts didn't load (the current font then serves).
    static ImFont* sectionFont();

    // The height to leave free at the bottom of a window's content so a scrolling region's scrollbar ends above the
    // window's resize grip (ImGui draws the grip over the bottom-right corner, where a full-height scrollbar ends).
    static float resizeGripReserve();

private:
    Gui() = default;
    bool m_platformInitialized = false;
};

} // namespace vcpt::app
