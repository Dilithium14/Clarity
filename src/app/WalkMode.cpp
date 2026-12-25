#include "app/WalkMode.h"

#include "app/CameraController.h"
#include "core/Log.h"

#include <SDL3/SDL.h>
#include <imgui.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>
#include <numbers>
#include <string>

namespace vcpt::app {

namespace {

constexpr float kLookRadiansPerPixel = 0.0025F; // as the free camera's

} // namespace

Result<WalkMode> WalkMode::create(bool headBob) {
    auto world = player::CollisionWorld::create();
    if (!world) {
        return std::unexpected(world.error());
    }
    return WalkMode(std::move(*world), headBob);
}

void WalkMode::addPackage(scene::PackageId id, const scene::Package& package) {
    const auto start = std::chrono::steady_clock::now();
    m_sets.emplace_back(id, m_world->addPackage(package));
    const std::chrono::duration<double, std::milli> took = std::chrono::steady_clock::now() - start;
    const player::CollisionStats stats = m_world->stats();
    log::info("collision: {} bodies, {} meshes, {} triangles in {} packages ({:.0f} ms for the last)", stats.bodies,
              stats.meshes, stats.triangles, stats.sets, took.count());
}

void WalkMode::removePackage(scene::PackageId id) {
    const auto found = std::ranges::find(m_sets, id, &std::pair<scene::PackageId, player::CollisionSetId>::first);
    if (found != m_sets.end()) {
        m_world->removePackage(found->second);
        m_sets.erase(found);
    }
}

void WalkMode::lock(SDL_Window* window, bool locked) {
    m_locked = locked;
    if (window != nullptr) {
        SDL_SetWindowRelativeMouseMode(window, locked);
    }
}

void WalkMode::enter(SDL_Window* window, CameraController& free) {
    // A right-button look in progress would otherwise stay on: its release goes to walking, and back in the free
    // camera the mouse would turn the view with no button held.
    free.stopLooking(window != nullptr ? SDL_GetWindowID(window) : 0);
    m_player.emplace(*m_world, free.position(), free.yaw(), free.pitch());
    m_player->settings() = m_settings;
    m_look = {};
    m_jump = false;
    lock(window, true);
}

void WalkMode::leave(SDL_Window* window, CameraController& free) {
    if (!m_player) {
        return;
    }
    m_settings = m_player->settings();
    free.setPose(m_player->eye(), m_player->yaw(), m_player->pitch());
    m_player.reset();
    lock(window, false);
}

void WalkMode::processEvent(const SDL_Event& event, bool uiWantsMouse, bool uiWantsKeyboard, CameraController& free) {
    switch (event.type) {
    case SDL_EVENT_KEY_DOWN:
        if (event.key.repeat || uiWantsKeyboard) {
            break;
        }
        if (event.key.key == SDLK_V) {
            SDL_Window* window = SDL_GetWindowFromID(event.key.windowID);
            if (active()) {
                leave(window, free);
            } else {
                enter(window, free);
            }
        } else if (event.key.key == SDLK_ESCAPE && m_locked) {
            lock(SDL_GetWindowFromID(event.key.windowID), false);
        } else if (event.key.key == SDLK_SPACE && active()) {
            m_jump = true;
        }
        break;
    case SDL_EVENT_MOUSE_BUTTON_DOWN:
        if (active() && !m_locked && !uiWantsMouse && event.button.button == SDL_BUTTON_LEFT) {
            lock(SDL_GetWindowFromID(event.button.windowID), true);
        }
        break;
    case SDL_EVENT_MOUSE_MOTION:
        if (m_locked) {
            m_look += float2{event.motion.xrel, -event.motion.yrel} * kLookRadiansPerPixel;
        }
        break;
    case SDL_EVENT_WINDOW_FOCUS_LOST:
        if (m_locked) {
            lock(SDL_GetWindowFromID(event.window.windowID), false);
        }
        break;
    default:
        break;
    }
}

void WalkMode::update(float seconds, bool uiWantsKeyboard) {
    if (!m_player) {
        return;
    }
    player::PlayerInput input{.look = m_look, .jump = m_jump};
    m_look = {};
    m_jump = false;
    if (!uiWantsKeyboard) {
        const bool* keys = SDL_GetKeyboardState(nullptr);
        const auto held = [keys](SDL_Scancode key) {
            return keys[key] ? 1.0F : 0.0F;
        };
        input.move = {.x = held(SDL_SCANCODE_D) - held(SDL_SCANCODE_A),
                      .y = held(SDL_SCANCODE_W) - held(SDL_SCANCODE_S)};
        input.sprint = keys[SDL_SCANCODE_LSHIFT] || keys[SDL_SCANCODE_RSHIFT];
        input.crouch = keys[SDL_SCANCODE_LCTRL] || keys[SDL_SCANCODE_RCTRL];
    }
    m_player->update(seconds, input);
}

renderer::Camera WalkMode::camera(float verticalFov) const {
    if (!m_player) {
        return {.verticalFov = verticalFov}; // callers ask only while walking
    }
    return {.viewToWorld = m_player->viewToWorld(),
            .verticalFov = player::verticalFovFromSource(m_player->settings().sourceFov)};
}

void WalkMode::drawControls() {
    if (ImGui::BeginTable("walking", 2, ImGuiTableFlags_SizingFixedFit)) {
        ImGui::TableSetupColumn("label", ImGuiTableColumnFlags_WidthFixed, ImGui::GetFontSize() * 8.0F); // as main's
        ImGui::TableSetupColumn("value", ImGuiTableColumnFlags_WidthStretch);
        const auto row = [](const char* label, const std::string& value) {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TextDisabled("%s", label);
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(value.c_str(), value.c_str() + value.size());
        };
        if (m_player) {
            const float3 feet = m_player->feet();
            const float3 velocity = m_player->velocity();
            row("Mode", "Walking");
            row("Speed", std::format("{:.1f} m/s", std::hypot(velocity.x, velocity.z)));
            row("State", m_player->onGround() ? "Grounded" : "Airborne");
            row("Stance", m_player->crouched() ? "Crouching" : "Standing");
            // Rounded to the tenth shown, + 0 clearing a negative zero's sign.
            const auto tenths = [](float value) {
                return (std::round(value * 10.0F) / 10.0F) + 0.0F;
            };
            row("Feet", std::format("{:.1f}, {:.1f}, {:.1f}", tenths(feet.x), tenths(feet.y), tenths(feet.z)));
        } else {
            row("Mode", "Free camera");
        }
        ImGui::EndTable();
    }
    if (m_player) {
        ImGui::TextDisabled(m_locked ? "V returns to the free camera. Esc releases the mouse."
                                     : "V returns to the free camera. Click the scene to look around.");
    } else {
        ImGui::TextDisabled("V to walk: WASD, Shift sprints, Ctrl crouches, Space jumps.");
    }
    // The settings walking keeps between walks, set here in either mode, so they don't vanish in the free camera.
    player::PlayerSettings& settings = m_player ? m_player->settings() : m_settings;
    ImGui::Checkbox("Head bob", &settings.headBob);
    if (settings.headBob) {
        ImGui::SliderFloat("Bob scale", &settings.headBobScale, 0.0F, 2.0F, "%.2f");
    }
    const float vertical = player::verticalFovFromSource(settings.sourceFov) * (180.0F / std::numbers::pi_v<float>);
    const std::string fovFormat = std::format("%.0f° ({:.1f}° vertical)", vertical);
    ImGui::SliderFloat("Field of view", &settings.sourceFov, 60.0F, 85.0F, fovFormat.c_str());
    ImGui::SetItemTooltip("Horizontal degrees on a 4:3 screen, as Source counts them; the vertical angle holds on "
                          "wider screens.");
    ImGui::SliderFloat("Walk speed (m/s)", &settings.walkSpeed, 0.5F, 5.0F, "%.1f");
    ImGui::SliderFloat("Sprint speed (m/s)", &settings.sprintSpeed, 1.0F, 10.0F, "%.1f");
}

} // namespace vcpt::app
