#include "app/LoadingScreen.h"

#include "app/Gui.h"
#include "app/Palette.h"
#include "app/Window.h"
#include "rhi/CommandList.h"
#include "rhi/FrameScheduler.h"
#include "rhi/UiPass.h"

#include <imgui.h>

#include <algorithm>
#include <format>
#include <optional>
#include <string>

namespace vcpt::app {

namespace {

constexpr float kBarWidth = 360.0F;
constexpr float kBarHeight = 6.0F;
// The UI's darkest grey (app/Gui.cpp's applyTheme), in the swapchain's sRGB-encoded values.
constexpr VkClearColorValue kBackground{.float32 = {38.0F / 255.0F, 37.0F / 255.0F, 35.0F / 255.0F, 1.0F}};

void centeredText(const std::string& text, float width) {
    ImGui::SetCursorPosX(std::max(0.0F, 0.5F * (width - ImGui::CalcTextSize(text.c_str()).x)));
    ImGui::TextUnformatted(text.c_str());
}

void drawContents(std::string_view label, size_t done, size_t total) {
    const ImGuiIO& io = ImGui::GetIO();
    ImGui::SetNextWindowPos(ImVec2(0.5F * io.DisplaySize.x, 0.5F * io.DisplaySize.y), ImGuiCond_Always,
                            ImVec2(0.5F, 0.5F));
    ImGui::SetNextWindowSize(ImVec2(kBarWidth, 0.0F));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0F, 0.0F));
    ImGui::Begin("loading", nullptr,
                 ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoBackground | ImGuiWindowFlags_NoInputs |
                     ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoDocking);
    centeredText(std::string(label), kBarWidth);
    if (total > 0) {
        ImGui::PushStyleColor(ImGuiCol_PlotHistogram, palette::kPurple);
        ImGui::ProgressBar(static_cast<float>(done) / static_cast<float>(total), ImVec2(kBarWidth, kBarHeight), "");
        ImGui::PopStyleColor();
        ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
        centeredText(std::format("{} of {}", done, total), kBarWidth);
        ImGui::PopStyleColor();
    }
    ImGui::End();
    ImGui::PopStyleVar();
}

} // namespace

LoadingScreen::LoadingScreen(const Window& window, rhi::FrameScheduler& frames, Gui& gui, rhi::UiPass& ui,
                             rhi::ResourceManager& resources, rhi::PipelineLibrary& pipelines,
                             const rhi::BindlessSet& bindless)
    : m_window(window)
    , m_frames(frames)
    , m_gui(gui)
    , m_ui(ui)
    , m_graph(resources, pipelines, bindless) {}

Result<> LoadingScreen::draw(std::string_view label, size_t done, size_t total) {
    auto begun = m_frames.beginFrame(m_window.pixelExtent());
    if (!begun) {
        return std::unexpected(begun.error());
    }
    if (!begun->has_value()) {
        return {};
    }
    const rhi::Frame& frame = **begun;
    m_ui.newFrame();
    m_gui.newFrame();
    drawContents(label, done, total);
    ImGui::Render();

    using graph::Usage;
    const graph::ImageRef target = m_graph.importImage({
        .name = "swapchain",
        .image = frame.targetImage,
        .view = frame.targetView,
        .format = frame.targetFormat,
        .extent = frame.targetExtent,
        .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
        .initial = {.layout = VK_IMAGE_LAYOUT_UNDEFINED, .stages = rhi::kAcquireWaitStage},
        .finalUsage = Usage::Present,
    });
    m_graph.addPass("loading background", {use(target, Usage::TransferDst)},
                    [target](graph::PassContext& context) -> Result<> {
                        context.commands().clearImage(context.image(target), kBackground);
                        return {};
                    });
    m_graph.addPass("loading ui", {use(target, Usage::ColorAttachment)},
                    [this, target](graph::PassContext& context) -> Result<> {
                        m_ui.record(context.commands(), context.image(target));
                        return {};
                    });
    if (auto executed = m_graph.execute(frame); !executed) {
        return executed;
    }
    return m_frames.endFrame(frame);
}

} // namespace vcpt::app
