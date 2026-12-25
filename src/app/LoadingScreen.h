#pragma once

#include "core/Error.h"
#include "graph/RenderGraph.h"

#include <cstddef>
#include <string_view>

namespace vcpt::rhi {
class BindlessSet;
class FrameScheduler;
class PipelineLibrary;
class ResourceManager;
class UiPass;
} // namespace vcpt::rhi

namespace vcpt::app {

class Gui;
class Window;

// What the window shows before the renderer exists: a line of text over a progress bar, drawn by the UI pass alone in
// a render graph of its own, since every compute pipeline is still being built.
class LoadingScreen {
public:
    LoadingScreen(const Window& window, rhi::FrameScheduler& frames, Gui& gui, rhi::UiPass& ui,
                  rhi::ResourceManager& resources, rhi::PipelineLibrary& pipelines, const rhi::BindlessSet& bindless);

    // Draws and presents one frame: `label`, and a bar of `done` of `total` with the count under it (no bar when
    // `total` is 0). A minimized window draws nothing. The last frame drawn stays on screen.
    Result<> draw(std::string_view label, size_t done, size_t total);

private:
    const Window& m_window;
    rhi::FrameScheduler& m_frames;
    Gui& m_gui;
    rhi::UiPass& m_ui;
    graph::RenderGraph m_graph;
};

} // namespace vcpt::app
