#include "app/Gui.h"

#include "app/DataPaths.h"
#include "app/Palette.h"
#include "app/Window.h"
#include "core/Log.h"

#include <imgui.h>
#include <imgui_impl_sdl3.h>

#include <algorithm>
#include <filesystem>

namespace vcpt::app {

namespace {

// The UI's text size in pixels, for a 1440p display (read at 1:1).
constexpr float kFontSize = 16.0F;

ImVec4 rgb(int r, int g, int b, float a = 1.0F) {
    return {static_cast<float>(r) / 255.0F, static_cast<float>(g) / 255.0F, static_cast<float>(b) / 255.0F, a};
}

// Warm greys with three accents (Dilithium's choice; app/Palette.h): the greys a hair warm and free of any purple, and
// no color in the UI but purple (what's selected, checked or grabbed), lavender (what's hovered) and red (markers: the
// selected tab's overline, what's being pressed, the keyboard cursor). Tight spacing and light rounding, so the panel
// reads as flat and dense rather than beveled.
void applyTheme(ImGuiStyle& style) {
    ImGui::StyleColorsDark(&style);
    style.WindowRounding = 3.0F;
    style.ChildRounding = 2.0F;
    style.FrameRounding = 2.0F;
    style.PopupRounding = 2.0F;
    style.ScrollbarRounding = 3.0F;
    style.GrabRounding = 2.0F;
    style.TabRounding = 2.0F;
    style.WindowBorderSize = 1.0F;
    style.FrameBorderSize = 0.0F;
    style.PopupBorderSize = 1.0F;
    style.TabBorderSize = 0.0F;
    style.TabBarBorderSize = 1.0F;
    style.WindowPadding = ImVec2(8.0F, 6.0F);
    style.FramePadding = ImVec2(6.0F, 2.0F);
    style.ItemSpacing = ImVec2(6.0F, 4.0F);
    style.ItemInnerSpacing = ImVec2(5.0F, 3.0F);
    style.IndentSpacing = 14.0F;
    style.ScrollbarSize = 10.0F;
    style.GrabMinSize = 8.0F;
    style.SeparatorTextBorderSize = 1.0F;
    style.SeparatorTextPadding = ImVec2(12.0F, 2.0F);

    const ImVec4 purple = palette::kPurple;
    const ImVec4 lavender = palette::kLavender;
    const ImVec4 red = palette::kRed;
    // The greys, darkest to lightest: red a step above green, green a step above blue.
    const ImVec4 grey1 = rgb(38, 37, 35);    // title bars, the scrollbar's track
    const ImVec4 grey2 = rgb(45, 44, 42);    // window background
    const ImVec4 grey3 = rgb(58, 57, 54);    // frames, unselected tabs
    const ImVec4 grey4 = rgb(72, 70, 67);    // a hovered frame, buttons
    const ImVec4 grey5 = rgb(86, 84, 80);    // borders, separators, a frame being edited
    const ImVec4 grey6 = rgb(110, 107, 103); // the scrollbar's grab
    ImVec4* colors = style.Colors;
    colors[ImGuiCol_Text] = rgb(240, 238, 235);
    colors[ImGuiCol_TextDisabled] = rgb(152, 149, 145);
    colors[ImGuiCol_WindowBg] = ImVec4(grey2.x, grey2.y, grey2.z, 0.97F);
    colors[ImGuiCol_ChildBg] = ImVec4(grey2.x, grey2.y, grey2.z, 0.0F);
    colors[ImGuiCol_PopupBg] = ImVec4(grey2.x, grey2.y, grey2.z, 0.98F);
    colors[ImGuiCol_Border] = grey5;
    colors[ImGuiCol_BorderShadow] = rgb(0, 0, 0, 0.0F);
    colors[ImGuiCol_FrameBg] = grey3;
    colors[ImGuiCol_FrameBgHovered] = grey4;
    colors[ImGuiCol_FrameBgActive] = grey5;
    colors[ImGuiCol_TitleBg] = grey1;
    colors[ImGuiCol_TitleBgActive] = purple;
    colors[ImGuiCol_TitleBgCollapsed] = ImVec4(grey1.x, grey1.y, grey1.z, 0.8F);
    colors[ImGuiCol_MenuBarBg] = grey1;
    colors[ImGuiCol_ScrollbarBg] = ImVec4(grey1.x, grey1.y, grey1.z, 0.6F);
    colors[ImGuiCol_ScrollbarGrab] = grey6;
    colors[ImGuiCol_ScrollbarGrabHovered] = lavender;
    colors[ImGuiCol_ScrollbarGrabActive] = red;
    colors[ImGuiCol_CheckMark] = colors[ImGuiCol_Text];
    colors[ImGuiCol_CheckboxSelectedBg] = purple; // a checked box's background (ImGui's default is blue)
    colors[ImGuiCol_SliderGrab] = purple;
    colors[ImGuiCol_SliderGrabActive] = red;
    colors[ImGuiCol_Button] = grey4;
    colors[ImGuiCol_ButtonHovered] = lavender;
    colors[ImGuiCol_ButtonActive] = red;
    colors[ImGuiCol_Header] = ImVec4(purple.x, purple.y, purple.z, 0.55F); // collapsed groups, picked list items
    colors[ImGuiCol_HeaderHovered] = ImVec4(lavender.x, lavender.y, lavender.z, 0.8F);
    colors[ImGuiCol_HeaderActive] = red;
    colors[ImGuiCol_Separator] = grey5; // section titles' rules (red read as a break)
    colors[ImGuiCol_SeparatorHovered] = lavender;
    colors[ImGuiCol_SeparatorActive] = red; // also a window edge being dragged, as the grip
    colors[ImGuiCol_ResizeGrip] = ImVec4(purple.x, purple.y, purple.z, 0.8F);
    colors[ImGuiCol_ResizeGripHovered] = lavender;
    colors[ImGuiCol_ResizeGripActive] = red;
    colors[ImGuiCol_InputTextCursor] = colors[ImGuiCol_Text];
    colors[ImGuiCol_Tab] = grey3;
    colors[ImGuiCol_TabHovered] = lavender;
    colors[ImGuiCol_TabSelected] = purple;
    colors[ImGuiCol_TabSelectedOverline] = red;
    colors[ImGuiCol_TabDimmed] = grey1;
    colors[ImGuiCol_TabDimmedSelected] = ImVec4(purple.x, purple.y, purple.z, 0.6F);
    colors[ImGuiCol_TabDimmedSelectedOverline] = ImVec4(red.x, red.y, red.z, 0.6F);
    colors[ImGuiCol_DockingPreview] = ImVec4(lavender.x, lavender.y, lavender.z, 0.5F);
    colors[ImGuiCol_DockingEmptyBg] = grey1;
    colors[ImGuiCol_PlotLines] = red;
    colors[ImGuiCol_PlotLinesHovered] = lavender;
    colors[ImGuiCol_PlotHistogram] = purple;
    colors[ImGuiCol_PlotHistogramHovered] = lavender;
    colors[ImGuiCol_TableHeaderBg] = grey3;
    colors[ImGuiCol_TableBorderStrong] = grey5;
    colors[ImGuiCol_TableBorderLight] = grey4;
    colors[ImGuiCol_TableRowBgAlt] = rgb(255, 250, 245, 0.03F);
    colors[ImGuiCol_TextLink] = lavender;
    colors[ImGuiCol_TextSelectedBg] = ImVec4(lavender.x, lavender.y, lavender.z, 0.4F);
    colors[ImGuiCol_TreeLines] = grey5;
    colors[ImGuiCol_DragDropTarget] = red;
    colors[ImGuiCol_DragDropTargetBg] = ImVec4(purple.x, purple.y, purple.z, 0.2F);
    colors[ImGuiCol_UnsavedMarker] = red;
    colors[ImGuiCol_NavCursor] = red;
    colors[ImGuiCol_NavWindowingHighlight] = ImVec4(lavender.x, lavender.y, lavender.z, 0.7F);
    colors[ImGuiCol_NavWindowingDimBg] = rgb(20, 19, 18, 0.35F);
    colors[ImGuiCol_ModalWindowDimBg] = rgb(20, 19, 18, 0.45F);
}

// IBM Plex Mono (Dilithium's choice), regular for text and semibold for section titles. ImGui's built-in font stays if
// the files are missing, so the app still runs.
void loadFonts(ImGuiIO& io) {
    const std::filesystem::path directory = locateData().fonts;
    const std::filesystem::path regular = directory / "IBMPlexMono-Regular.ttf";
    const std::filesystem::path semiBold = directory / "IBMPlexMono-SemiBold.ttf";
    if (!std::filesystem::exists(regular) || !std::filesystem::exists(semiBold)) {
        log::warning("IBM Plex Mono not found in {}; the UI uses ImGui's built-in font", directory.string());
        return;
    }
    io.Fonts->AddFontFromFileTTF(regular.string().c_str(), kFontSize);
    io.Fonts->AddFontFromFileTTF(semiBold.string().c_str(), kFontSize);
}

} // namespace

// ImGui sizes the resize grip as max(font size x 1.10, window rounding + 1 + font size x 0.2) (imgui.cpp,
// UpdateWindowManualResize's grip size, 1.92); the window's bottom padding already keeps that much clear.
float Gui::resizeGripReserve() {
    const ImGuiStyle& style = ImGui::GetStyle();
    const float fontSize = ImGui::GetFontSize();
    const float grip = std::max(fontSize * 1.10F, style.WindowRounding + 1.0F + (fontSize * 0.2F));
    return std::max(grip - style.WindowPadding.y, 0.0F);
}

Result<std::unique_ptr<Gui>> Gui::create(const Window& window) {
    std::unique_ptr<Gui> gui(new Gui());
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_DockingEnable;
    // Keyboard navigation would otherwise claim the whole keyboard (WantCaptureKeyboard) whenever a UI window has
    // focus, which it keeps after any click on a widget, and the camera's WASD would stop working until a click on
    // the scene. An active widget (a text field being typed into) still claims it.
    io.ConfigNavCaptureKeyboard = false;
    io.IniFilename = nullptr; // No imgui.ini: windows open at their defaults every run.
    applyTheme(ImGui::GetStyle());
    loadFonts(io);

    if (!ImGui_ImplSDL3_InitForVulkan(window.handle())) {
        return makeError("the ImGui SDL3 backend failed to initialize");
    }
    gui->m_platformInitialized = true;
    return gui;
}

Gui::~Gui() {
    if (m_platformInitialized) {
        ImGui_ImplSDL3_Shutdown();
    }
    ImGui::DestroyContext();
}

void Gui::processEvent(const SDL_Event& event) {
    ImGui_ImplSDL3_ProcessEvent(&event);
}

void Gui::newFrame() {
    ImGui_ImplSDL3_NewFrame();
    ImGui::NewFrame();
}

ImFont* Gui::sectionFont() {
    const ImVector<ImFont*>& fonts = ImGui::GetIO().Fonts->Fonts;
    return fonts.Size > 1 ? fonts[1] : nullptr;
}

} // namespace vcpt::app
