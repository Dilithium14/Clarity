#include "app/CameraController.h"

#include <SDL3/SDL.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>

namespace vcpt::app {

namespace {

constexpr float kLookRadiansPerPixel = 0.0025F;
constexpr float kMaxPitch = 89.0F * std::numbers::pi_v<float> / 180.0F;
constexpr float kFastFactor = 4.0F;
constexpr float kMinSpeed = 0.01F;
constexpr float kMaxSpeed = 1000.0F;

// The speeds a wheel notch steps between, per decade: round numbers about 1.3 to 1.5 times apart.
constexpr std::array kSpeedSteps = {1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F, 8.0F};

// The next speed on the ladder above `speed` (`up`) or below it: a speed between steps goes to its neighbor first.
float steppedSpeed(float speed, bool up) {
    const float decade = std::pow(10.0F, std::floor(std::log10(speed)));
    // Candidates from the decade below to the one above, in order.
    float best = up ? kMaxSpeed : kMinSpeed;
    for (const float scale : {decade * 0.1F, decade, decade * 10.0F}) {
        for (const float step : kSpeedSteps) {
            const float candidate = step * scale;
            // A tolerance, so a speed already on a step moves off it.
            if (up && candidate > speed * 1.001F) {
                best = std::min(best, candidate);
            } else if (!up && candidate < speed * 0.999F) {
                best = std::max(best, candidate);
            }
        }
    }
    return std::clamp(best, kMinSpeed, kMaxSpeed);
}

// A fine step: a tenth of the speed's decade, the result rounded to it (2.3 to 2.4, 0.15 to 0.16).
float finelySteppedSpeed(float speed, bool up) {
    const float decade = std::pow(10.0F, std::floor(std::log10(speed * 1.0001F)));
    float step = decade * 0.1F;
    if (!up && speed <= decade * 1.0001F) {
        step *= 0.1F; // going down from the decade's start, the decade below's step
    }
    const float stepped = std::round(speed / step) * step + (up ? step : -step);
    return std::clamp(stepped, kMinSpeed, kMaxSpeed);
}

} // namespace

CameraController::CameraController(const float3x4& viewToWorld, float verticalFov, float speed)
    : m_position{viewToWorld[0].w, viewToWorld[1].w, viewToWorld[2].w}
    , m_verticalFov(verticalFov)
    , m_speed(speed) {
    // The camera looks down its -z: forward is minus the third column. With yaw y and pitch p it is
    // (-cos p sin y, sin p, -cos p cos y).
    const float3 look = normalize(float3{-viewToWorld[0].z, -viewToWorld[1].z, -viewToWorld[2].z});
    m_pitch = std::asin(std::clamp(look.y, -1.0F, 1.0F));
    m_yaw = std::atan2(-look.x, -look.z);
}

float CameraController::yawDegrees() const {
    return m_yaw * (180.0F / std::numbers::pi_v<float>);
}

float CameraController::pitchDegrees() const {
    return m_pitch * (180.0F / std::numbers::pi_v<float>);
}

void CameraController::setPose(const float3& position, float yaw, float pitch) {
    m_position = position;
    m_yaw = yaw;
    m_pitch = std::clamp(pitch, -kMaxPitch, kMaxPitch);
}

float3 CameraController::forward() const {
    return float3{-std::cos(m_pitch) * std::sin(m_yaw), std::sin(m_pitch), -std::cos(m_pitch) * std::cos(m_yaw)};
}

void CameraController::processEvent(const SDL_Event& event, bool uiWantsMouse) {
    switch (event.type) {
    case SDL_EVENT_MOUSE_BUTTON_DOWN:
        if (event.button.button == SDL_BUTTON_RIGHT && !uiWantsMouse && !m_looking) {
            // Relative mode hides and holds the cursor and reports the mouse's own motion, so looking doesn't stop
            // at the window's edge.
            m_looking = true;
            m_lookStart = float2{event.button.x, event.button.y};
            SDL_SetWindowRelativeMouseMode(SDL_GetWindowFromID(event.button.windowID), true);
        }
        break;
    case SDL_EVENT_MOUSE_BUTTON_UP:
        if (event.button.button == SDL_BUTTON_RIGHT) {
            endLook(event.button.windowID);
        }
        break;
    case SDL_EVENT_WINDOW_FOCUS_LOST:
        // The button's release may go to another window.
        endLook(event.window.windowID);
        break;
    case SDL_EVENT_MOUSE_MOTION:
        if (m_looking) {
            m_yaw -= event.motion.xrel * kLookRadiansPerPixel;
            m_pitch = std::clamp(m_pitch - (event.motion.yrel * kLookRadiansPerPixel), -kMaxPitch, kMaxPitch);
        }
        break;
    case SDL_EVENT_MOUSE_WHEEL:
        if (!uiWantsMouse) {
            const bool fine = (SDL_GetModState() & SDL_KMOD_CTRL) != 0;
            m_wheel += event.wheel.y;
            while (std::abs(m_wheel) >= 1.0F) {
                const bool up = m_wheel > 0.0F;
                m_speed = fine ? finelySteppedSpeed(m_speed, up) : steppedSpeed(m_speed, up);
                m_wheel -= up ? 1.0F : -1.0F;
            }
        }
        break;
    default:
        break;
    }
}

void CameraController::endLook(uint32_t windowId) {
    if (!m_looking) {
        return;
    }
    m_looking = false;
    // The cursor comes back where the look started.
    SDL_Window* window = SDL_GetWindowFromID(windowId);
    SDL_WarpMouseInWindow(window, m_lookStart.x, m_lookStart.y);
    SDL_SetWindowRelativeMouseMode(window, false);
}

void CameraController::update(float seconds, bool uiWantsKeyboard) {
    if (uiWantsKeyboard) {
        return;
    }
    const bool* keys = SDL_GetKeyboardState(nullptr);
    const auto held = [keys](SDL_Scancode key) {
        return keys[key] ? 1.0F : 0.0F;
    };
    const float3 right{std::cos(m_yaw), 0.0F, -std::sin(m_yaw)};
    const float3 up{0.0F, 1.0F, 0.0F};
    const float3 move = (forward() * (held(SDL_SCANCODE_W) - held(SDL_SCANCODE_S))) +
                        (right * (held(SDL_SCANCODE_D) - held(SDL_SCANCODE_A))) +
                        (up * (held(SDL_SCANCODE_E) - held(SDL_SCANCODE_Q)));
    // Normalized, so keys held together (W and D: forward plus right, √2 long) move at the same speed as one.
    const float moveLength = length(move);
    if (moveLength == 0.0F) {
        return;
    }
    const float boost = keys[SDL_SCANCODE_LSHIFT] || keys[SDL_SCANCODE_RSHIFT] ? kFastFactor : 1.0F;
    m_position += move * (m_speed * boost * seconds / moveLength);
}

renderer::Camera CameraController::camera() const {
    const float3x4 rotation =
        mulAffine(makeRotation({0.0F, 1.0F, 0.0F}, m_yaw), makeRotation({1.0F, 0.0F, 0.0F}, m_pitch));
    return {.viewToWorld = mulAffine(makeTranslation(m_position), rotation), .verticalFov = m_verticalFov};
}

} // namespace vcpt::app
